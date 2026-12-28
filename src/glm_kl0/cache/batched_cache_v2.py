"""P2 Optimized Batched Dual Cache (KDA + DSA) for Shared Megatron KL0.

Key P2 optimizations over ``batched_cache.py`` (v1), preserving strict 100% KL0 bit-exactness:
1. BatchedDsaLayerV2:
   - Pre-allocated contiguous ``[B, max_len, 1, 576]`` KV buffer, ``[B, max_len, D]`` ik/gates,
     and ``[B, max_pools, D]`` pool buffer (zero per-step reallocations or per-slot Python loops).
   - Single-launch Triton indexer score kernel (``fast_dsa.triton_indexer_scores``) + batched
     stable top-k selection.
   - Single-launch batched TileLang ``sparse_mla_fwd`` across all B sequences.
2. BatchedKdaLayerV2:
   - Pre-allocated ``[B, 4, D]`` conv buffers, ``[B, BLOCK, H, Dh]`` pending buffers, and
     ``[B, H, Dh, Dh]`` recurrent state tensor (zero per-slot clones/cats/Python loops).
   - Passes permanently cached ``cu_seqlens_cpu`` alongside ``cu_seqlens`` to ``chunk_kda``.
3. Optional MoE decode dummy-row masking (``MOE_MASK_DUMMY=1``):
   - Runs exact 128-row router gating, then slices rows ``[:B]`` before EP4 All-to-All dispatch
     and pads back after ``combine_postprocess`` so dummy zero rows are never communicated.
"""
from __future__ import annotations

import os
from functools import lru_cache

import torch
from torch.nn import functional as F

from glm_kl0.cache.dsa_cache import attend, project as dsa_project
from glm_kl0.cache.kda_cache import BLOCK, core as kda_core, finish as kda_finish
from glm_kl0.ops.fast_dsa import select_indices_from_scores, triton_indexer_scores


@lru_cache(maxsize=None)
def _uniform_cu(device, batch_size: int, step: int) -> torch.Tensor:
    return torch.arange(0, (batch_size + 1) * step, step, dtype=torch.int32, device=device)


@lru_cache(maxsize=None)
def _uniform_cu_cpu(batch_size: int, step: int) -> torch.Tensor:
    return torch.arange(0, (batch_size + 1) * step, step, dtype=torch.int32, device="cpu")


class BatchedKdaLayerV2:
    def __init__(self, layer, tile: int = 128):
        self.layer = layer
        self.tile = tile
        self.original = layer.forward
        self.mode = "off"
        self.slot_idx = 0
        self.batch_size = 0
        self.lengths: list[int] = []
        self.uniform_len: int | None = None
        self._alloc_done = False
        self.hist_in: dict[str, torch.Tensor] = {}
        self.hist_prev: dict[str, torch.Tensor] = {}
        self.pend_q: torch.Tensor | None = None
        self.pend_k: torch.Tensor | None = None
        self.pend_v: torch.Tensor | None = None
        self.pend_g: torch.Tensor | None = None
        self.pend_b: torch.Tensor | None = None
        self.state: torch.Tensor | None = None
        self.has_state: list[bool] = []
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def reset(self, batch_size: int):
        self.batch_size = batch_size
        self.lengths = [0] * batch_size
        self.uniform_len = None
        self.mode = "off"
        self.slot_idx = 0
        self._alloc_done = False
        self.hist_in.clear()
        self.hist_prev.clear()
        self.pend_q = self.pend_k = self.pend_v = self.pend_g = self.pend_b = None
        self.state = None
        self.has_state = [False] * batch_size
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def _ensure_buffers(self, dev, dtype):
        if self._alloc_done:
            return
        B = self.batch_size
        H = self.layer.heads
        Dh = self.layer.head_dim
        for name in ("q", "k", "v"):
            conv = getattr(self.layer, name + "_conv1d")
            w = conv.kernel_size[0]
            d_proj = getattr(self.layer, name + "_proj").out_features
            self.hist_in[name] = torch.empty((B, w, d_proj), dtype=dtype, device=dev)
            self.hist_prev[name] = torch.empty((B, w - 1, d_proj), dtype=dtype, device=dev)
        self.pend_q = torch.empty((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_k = torch.empty((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_v = torch.empty((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_g = torch.empty((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_b = torch.empty((B, BLOCK, H), dtype=dtype, device=dev)
        self.state = torch.empty((B, H, Dh, Dh), dtype=torch.float32, device=dev)
        self._alloc_done = True

    def _prefill_slot(self, b: int, x_1lh: torch.Tensor, live: int):
        layer = self.layer
        dev, dtype = x_1lh.device, x_1lh.dtype
        self._ensure_buffers(dev, dtype)
        shape = (layer.heads, layer.head_dim)
        qkv = []
        cu = _uniform_cu(dev, 1, live)
        for name in ("q", "k", "v"):
            raw = getattr(layer, name + "_proj")(x_1lh)[:, :live]
            conv = getattr(layer, name + "_conv1d")
            width = conv.kernel_size[0] - 1
            self.hist_prev[name][b].copy_(raw[0, -width:])
            y, _ = conv(raw, cu_seqlens=cu)
            qkv.append(y[:, -live:].unflatten(-1, shape))
        gate = layer.f_b_proj(layer.f_a_proj(x_1lh))[:, :live].unflatten(-1, shape)
        beta = layer.b_proj(x_1lh).sigmoid()[:, :live]
        fields = (*qkv, gate, beta)

        complete = live // BLOCK * BLOCK
        ys = []
        st_b = None
        if complete:
            first = tuple(a[:, :complete].contiguous() for a in fields)
            y, st_b = kda_core(layer, first, None, commit=True)
            self.state[b].copy_(st_b[0])
            self.has_state[b] = True
            ys.append(y)
        rem = live - complete
        if rem > 0:
            self.pend_q[b, :rem].copy_(qkv[0][0, complete:])
            self.pend_k[b, :rem].copy_(qkv[1][0, complete:])
            self.pend_v[b, :rem].copy_(qkv[2][0, complete:])
            self.pend_g[b, :rem].copy_(gate[0, complete:])
            self.pend_b[b, :rem].copy_(beta[0, complete:])
            pend_tup = tuple(a[:, complete:].contiguous() for a in fields)
            y, _ = kda_core(layer, pend_tup, st_b, commit=False)
            ys.append(y)
        self.lengths[b] = live
        self.stats["prefill"] += live
        out = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
        return kda_finish(layer, x_1lh, out)

    def _enter_decode(self):
        if self.lengths and all(l == self.lengths[0] for l in self.lengths):
            self.uniform_len = self.lengths[0]
        else:
            self.uniform_len = None

    def _decode_batch_uniform(self, x_1th: torch.Tensor):
        from slime_plugins.models.glm5_next import attention

        layer = self.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim
        shape = (H, Dh)
        dev = x_1th.device
        L = self.uniform_len
        assert L is not None

        cu_conv = _uniform_cu(dev, B, 4)
        qkv_new = []
        for name in ("q", "k", "v"):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]
            conv = getattr(layer, name + "_conv1d")
            hi = self.hist_in[name]
            hp = self.hist_prev[name]
            hi[:, :3].copy_(hp)
            hi[:, 3].copy_(raw_b)
            hp.copy_(hi[:, 1:])
            y_flat, _ = conv(hi.view(1, B * 4, -1), cu_seqlens=cu_conv)
            qkv_new.append(y_flat.view(B, 4, -1)[:, 3].unflatten(-1, shape))

        gate_b = layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape)
        beta_b = layer.b_proj(x_1th).sigmoid()[0, :B]

        old = L % BLOCK
        seg_len = old + 1
        commit = seg_len == BLOCK

        self.pend_q[:, old].copy_(qkv_new[0])
        self.pend_k[:, old].copy_(qkv_new[1])
        self.pend_v[:, old].copy_(qkv_new[2])
        self.pend_g[:, old].copy_(gate_b)
        self.pend_b[:, old].copy_(beta_b)

        if commit:
            q_cat = self.pend_q.view(1, B * BLOCK, H, Dh)
            k_cat = self.pend_k.view(1, B * BLOCK, H, Dh)
            v_cat = self.pend_v.view(1, B * BLOCK, H, Dh)
            g_cat = self.pend_g.view(1, B * BLOCK, H, Dh)
            b_cat = self.pend_b.view(1, B * BLOCK, H)
        else:
            q_cat = self.pend_q[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            k_cat = self.pend_k[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            v_cat = self.pend_v[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            g_cat = self.pend_g[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            b_cat = self.pend_b[:, :seg_len].contiguous().view(1, B * seg_len, H)

        init_st = self.state if self.has_state[0] else None
        y_cat, final_st = attention.chunk_kda(
            q_cat, k_cat, v_cat,
            g=g_cat, beta=b_cat,
            A_log=layer.A_log, dt_bias=layer.dt_bias, lower_bound=layer.lower_bound,
            use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True, safe_gate=True,
            chunk_size=BLOCK,
            cu_seqlens=_uniform_cu(dev, B, seg_len),
            cu_seqlens_cpu=_uniform_cu_cpu(B, seg_len),
            initial_state=init_st, output_final_state=commit,
        )
        out_b = y_cat.view(B, seg_len, H, Dh)[:, -1]
        if commit:
            self.state.copy_(final_st)
            for b in range(B):
                self.has_state[b] = True
        self.uniform_len = L + 1
        self.stats["decode_steps"] += 1
        self.stats["decode_tokens"] += B
        return kda_finish(layer, x_1th, out_b.unsqueeze(0))

    def _decode_batch_hetero(self, x_1th: torch.Tensor):
        from slime_plugins.models.glm5_next import attention

        layer = self.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim
        shape = (H, Dh)
        dev = x_1th.device

        cu_conv = _uniform_cu(dev, B, 4)
        qkv_new = []
        for name in ("q", "k", "v"):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]
            conv = getattr(layer, name + "_conv1d")
            hi = self.hist_in[name]
            hp = self.hist_prev[name]
            hi[:, :3].copy_(hp)
            hi[:, 3].copy_(raw_b)
            hp.copy_(hi[:, 1:])
            y_flat, _ = conv(hi.view(1, B * 4, -1), cu_seqlens=cu_conv)
            qkv_new.append(y_flat.view(B, 4, -1)[:, 3].unflatten(-1, shape))

        gate_b = layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape)
        beta_b = layer.b_proj(x_1th).sigmoid()[0, :B]

        commit_ids, pend_ids = [], []
        for b in range(B):
            old = self.lengths[b] % BLOCK
            self.pend_q[b, old].copy_(qkv_new[0][b])
            self.pend_k[b, old].copy_(qkv_new[1][b])
            self.pend_v[b, old].copy_(qkv_new[2][b])
            self.pend_g[b, old].copy_(gate_b[b])
            self.pend_b[b, old].copy_(beta_b[b])
            if old + 1 == BLOCK:
                commit_ids.append(b)
            else:
                pend_ids.append(b)

        out_b = torch.empty((B, H, Dh), dtype=qkv_new[0].dtype, device=dev)

        def _run(ids: list[int], commit: bool):
            if not ids:
                return
            lens = [(self.lengths[b] % BLOCK) + 1 for b in ids]
            q_cat = torch.cat([self.pend_q[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            k_cat = torch.cat([self.pend_k[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            v_cat = torch.cat([self.pend_v[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            g_cat = torch.cat([self.pend_g[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            b_cat = torch.cat([self.pend_b[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            cu_list = [0]
            for l in lens:
                cu_list.append(cu_list[-1] + l)
            cu_cpu = torch.tensor(cu_list, dtype=torch.int32, device="cpu")
            cu_g = cu_cpu.to(dev)
            init_st = self.state[ids].contiguous() if self.has_state[ids[0]] else None
            y_cat, final_st = attention.chunk_kda(
                q_cat, k_cat, v_cat, g=g_cat, beta=b_cat,
                A_log=layer.A_log, dt_bias=layer.dt_bias, lower_bound=layer.lower_bound,
                use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True, safe_gate=True,
                chunk_size=BLOCK, cu_seqlens=cu_g, cu_seqlens_cpu=cu_cpu,
                initial_state=init_st, output_final_state=commit,
            )
            for idx, b in enumerate(ids):
                out_b[b] = y_cat[0, cu_list[idx + 1] - 1]
                self.lengths[b] += 1
                if commit:
                    self.state[b].copy_(final_st[idx])
                    self.has_state[b] = True

        _run(commit_ids, True)
        _run(pend_ids, False)
        self.stats["decode_steps"] += 1
        self.stats["decode_tokens"] += B
        return kda_finish(layer, x_1th, out_b.unsqueeze(0))

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states
        if self.mode == "prefill":
            end = int(packed_seq_params.cu_seqlens_q[1])
            out = self._prefill_slot(self.slot_idx, x.transpose(0, 1), end)
            return F.pad(out, (0, 0, 0, 0, 0, len(x) - end)), None
        elif self.mode == "decode":
            assert len(x) == self.tile
            if self.uniform_len is not None:
                out = self._decode_batch_uniform(x.transpose(0, 1))
            else:
                out = self._decode_batch_hetero(x.transpose(0, 1))
            if self.batch_size == self.tile:
                return out, None
            return F.pad(out, (0, 0, 0, 0, 0, self.tile - self.batch_size)), None
        return self.original(hidden_states, packed_seq_params=packed_seq_params, **kw)


class BatchedDsaLayerV2:
    def __init__(self, layer, tile: int = 128, max_seq_len: int = 4096):
        self.layer = layer
        self.tile = tile
        self.max_seq_len = max_seq_len
        self.original = layer.forward
        self.mode = "off"
        self.slot_idx = 0
        self.batch_size = 0
        self.lengths: list[int] = []
        self.uniform_len: int | None = None
        self._alloc_done = False
        self.kv_buf: torch.Tensor | None = None
        self.ik_buf: torch.Tensor | None = None
        self.gates_buf: torch.Tensor | None = None
        self.pool_buf: torch.Tensor | None = None
        self.pos_buf: torch.Tensor | None = None
        self._attn_out: torch.Tensor | None = None
        self._mla_kernel = None
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def reset(self, batch_size: int, max_seq_len: int | None = None):
        if max_seq_len is not None:
            self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.lengths = [0] * batch_size
        self.uniform_len = None
        self.mode = "off"
        self.slot_idx = 0
        self._alloc_done = False
        self.kv_buf = self.ik_buf = self.gates_buf = self.pool_buf = None
        self.pos_buf = self._attn_out = None
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def _ensure_buffers(self, dev, dtype, kv_dim: int, ik_dim: int, gate_dim: int, cap: int):
        from slime_plugins.models.glm5.ops.tilelang_sparse_mla_fwd import sparse_mla_fwd

        idx = self.layer.indexer
        pool_size = idx.pool_size
        max_len = max(self.max_seq_len, cap)
        max_len = (max_len + self.tile - 1) // self.tile * self.tile
        max_pools = max_len // pool_size
        if not self._alloc_done:
            B = self.batch_size
            self.max_seq_len = max_len
            self.kv_buf = torch.empty((B, max_len, 1, kv_dim), dtype=dtype, device=dev)
            self.ik_buf = torch.empty((B, max_len, ik_dim), dtype=dtype, device=dev)
            self.gates_buf = torch.empty((B, max_len, gate_dim), dtype=dtype, device=dev)
            self.pool_buf = torch.empty((B, max_pools, ik_dim), dtype=dtype, device=dev)
            self.pos_buf = torch.empty((B,), dtype=torch.long, device=dev)
            self._attn_out = torch.zeros(
                (self.tile, self.layer.heads, self.layer.kv_rank), dtype=dtype, device=dev
            )
            width = (idx.topk + pool_size - 1 + 63) // 64 * 64
            scale = self.layer.qk_dim ** -0.5
            self._mla_kernel = sparse_mla_fwd(
                self.layer.heads, self.layer.kv_rank, 64, width, 1, scale, True
            )
            self._alloc_done = True
        elif max_len > self.max_seq_len:
            old_len = self.max_seq_len
            old_pools = old_len // pool_size
            B = self.batch_size
            self.max_seq_len = max_len
            for attr, shape in (
                ("kv_buf", (B, max_len, 1, kv_dim)),
                ("ik_buf", (B, max_len, ik_dim)),
                ("gates_buf", (B, max_len, gate_dim)),
            ):
                old_t = getattr(self, attr)
                new_t = old_t.new_empty(shape)
                new_t[:, :old_len].copy_(old_t)
                setattr(self, attr, new_t)
            new_p = self.pool_buf.new_empty((B, max_pools, ik_dim))
            new_p[:, :old_pools].copy_(self.pool_buf)
            self.pool_buf = new_p

    def _enter_decode(self):
        if self.lengths and all(l == self.lengths[0] for l in self.lengths):
            self.uniform_len = self.lengths[0]
        else:
            self.uniform_len = None

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states.squeeze(1)
        idx = self.layer.indexer
        pool_size = idx.pool_size
        topk = idx.topk
        ape_f = idx.index_kpool_compress_ape.float()

        if self.mode == "prefill":
            b = self.slot_idx
            cu = packed_seq_params.cu_seqlens_q
            end = int(cu[1])
            p, wv = dsa_project(self.layer, x)
            p["kv"] = F.pad(p["kv"][:, None], (0, 64))
            out, _ = attend(self.layer, p, wv, cu, 0, len(x), len(x))

            cap = max(len(x), end + 1536)
            self._ensure_buffers(
                x.device, p["kv"].dtype, p["kv"].shape[-1], p["ik"].shape[-1], p["gates"].shape[-1], cap
            )
            self.kv_buf[b, :end].copy_(p["kv"][:end])
            self.ik_buf[b, :end].copy_(p["ik"][:end])
            self.gates_buf[b, :end].copy_(p["gates"][:end])
            count = end // pool_size
            if count:
                keys = p["ik"][: count * pool_size].view(count, pool_size, -1)
                gates = p["gates"][: count * pool_size].float().view(count, pool_size, -1)
                w_p = (gates + ape_f).softmax(1)
                self.pool_buf[b, :count].copy_((keys.float() * w_p).sum(1).to(keys.dtype))
            self.lengths[b] = end
            self.stats["prefill"] += end
            return out.unsqueeze(1), None

        elif self.mode == "decode":
            B = self.batch_size
            assert len(x) == self.tile and B <= self.tile
            p_all, wv = dsa_project(self.layer, x, score_rows=None)
            kv_new = F.pad(p_all["kv"][:B, None], (0, 64))
            q_new = F.pad(p_all["q"][:B], (0, 64)).unsqueeze(1).contiguous()

            if self.uniform_len is not None:
                L = self.uniform_len
                end = L + 1
                if end > self.max_seq_len:
                    self._ensure_buffers(
                        x.device, kv_new.dtype, kv_new.shape[-1],
                        p_all["ik"].shape[-1], p_all["gates"].shape[-1], end + 1024
                    )
                self.kv_buf[:, L, 0].copy_(kv_new[:, 0])
                self.ik_buf[:, L].copy_(p_all["ik"][:B])
                self.gates_buf[:, L].copy_(p_all["gates"][:B])

                count = end // pool_size
                if end % pool_size == 0:
                    g_idx = count - 1
                    span = slice(g_idx * pool_size, end)
                    keys = self.ik_buf[:, span]
                    gates = self.gates_buf[:, span].float()
                    w_p = (gates + ape_f).softmax(1)
                    self.pool_buf[:, g_idx].copy_((keys.float() * w_p).sum(1).to(keys.dtype))

                if count:
                    scores = triton_indexer_scores(
                        p_all["iq"][:B, None], self.pool_buf, p_all["weights"][:B, None], count
                    )[:, 0]
                else:
                    scores = torch.empty((B, 0), dtype=torch.float32, device=x.device)
                self.pos_buf.fill_(end)
                ix = select_indices_from_scores(scores, self.pos_buf, pool_size, topk)
                ob, _ = self._mla_kernel(q_new, self.kv_buf, ix.unsqueeze(1).contiguous())
                self._attn_out[:B].copy_(ob[:, 0])
                self.uniform_len = end
            else:
                max_end = max(self.lengths) + 1
                if max_end > self.max_seq_len:
                    self._ensure_buffers(
                        x.device, kv_new.dtype, kv_new.shape[-1],
                        p_all["ik"].shape[-1], p_all["gates"].shape[-1], max_end + 1024
                    )
                max_count = max_end // pool_size
                for b in range(B):
                    L = self.lengths[b]
                    end = L + 1
                    self.kv_buf[b, L, 0].copy_(kv_new[b, 0])
                    self.ik_buf[b, L].copy_(p_all["ik"][b])
                    self.gates_buf[b, L].copy_(p_all["gates"][b])
                    if end % pool_size == 0:
                        g_idx = end // pool_size - 1
                        span = slice(g_idx * pool_size, end)
                        keys = self.ik_buf[b, span]
                        gates = self.gates_buf[b, span].float()
                        w_p = (gates + ape_f).softmax(0)
                        self.pool_buf[b, g_idx].copy_((keys.float() * w_p).sum(0).to(keys.dtype))
                    self.lengths[b] = end
                self.pos_buf.copy_(torch.tensor(self.lengths, dtype=torch.long, device=x.device))
                if max_count:
                    scores = triton_indexer_scores(
                        p_all["iq"][:B, None], self.pool_buf, p_all["weights"][:B, None], max_count
                    )[:, 0]
                else:
                    scores = torch.empty((B, 0), dtype=torch.float32, device=x.device)
                ix = select_indices_from_scores(scores, self.pos_buf, pool_size, topk)
                ob, _ = self._mla_kernel(q_new, self.kv_buf, ix.unsqueeze(1).contiguous())
                self._attn_out[:B].copy_(ob[:, 0])

            value = torch.bmm(self._attn_out.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1)
            out_b = self.layer.o_proj(value.flatten(1))[:B]
            out = out_b if B == self.tile else F.pad(out_b, (0, 0, 0, self.tile - B))
            self.stats["decode_steps"] += 1
            self.stats["decode_tokens"] += B
            return out.unsqueeze(1), None

        return self.original(hidden_states, packed_seq_params=packed_seq_params, **kw)


class BatchedDualRolloutV2:
    """P2 context manager coordinating zero-alloc KDA + batched DSA + optional MoE dummy masking."""

    def __init__(self, model, batch_size: int, tile: int = 128, max_seq_len: int = 4096, *, mask_dummy: bool | None = None):
        from slime_plugins.models.glm5_next import attention
        from slime_plugins.models.glm5_next.attention import NopeDSAttention

        assert 1 <= batch_size <= tile
        self.model = model
        self.batch_size = batch_size
        self.tile = tile
        self.max_seq_len = max_seq_len
        self.kda_layers = [
            BatchedKdaLayerV2(mod, tile=tile)
            for _, mod in model.named_modules()
            if isinstance(mod, attention.KimiDeltaAttention)
        ]
        self.dsa_layers = [
            BatchedDsaLayerV2(mod, tile=tile, max_seq_len=max_seq_len)
            for _, mod in model.named_modules()
            if isinstance(mod, NopeDSAttention)
        ]
        self.moe_layers = [
            mod for name, mod in model.named_modules()
            if name.endswith(".mlp") and hasattr(mod, "route") and hasattr(mod, "token_dispatcher")
        ]
        self._orig_routes = []
        from glm_kl0.config import parse_bool_env

        self._mask_dummy = parse_bool_env("MOE_MASK_DUMMY", False) if mask_dummy is None else mask_dummy
        self._in_decode = False
        assert len(self.kda_layers) >= 1 and len(self.dsa_layers) >= 1

    def set_prefill(self, slot_idx: int):
        self._in_decode = False
        for c in self.kda_layers:
            c.mode = "prefill"
            c.slot_idx = slot_idx
        for c in self.dsa_layers:
            c.mode = "prefill"
            c.slot_idx = slot_idx

    def set_decode(self):
        self._in_decode = True
        for c in self.kda_layers:
            c.mode = "decode"
            c._enter_decode()
        for c in self.dsa_layers:
            c.mode = "decode"
            c._enter_decode()

    def __enter__(self):
        assert not self.model.training
        for c in self.kda_layers:
            c.reset(self.batch_size)
            c.layer.forward = c.forward
        for c in self.dsa_layers:
            c.reset(self.batch_size, self.max_seq_len)
            c.layer.forward = c.forward
        if self._mask_dummy and self.batch_size < self.tile:
            B = self.batch_size
            tile = self.tile
            for ml in self.moe_layers:
                td = ml.token_dispatcher
                orig_dp = td.dispatch_preprocess
                orig_cp = td.combine_postprocess
                self._orig_routes.append((td, orig_dp, orig_cp))

                def _sliced_dp(hidden_states, routing_map, probs, _orig=orig_dp, _self=self, _B=B):
                    if _self._in_decode and routing_map.shape[0] > _B:
                        return _orig(hidden_states[:_B], routing_map[:_B], probs[:_B])
                    return _orig(hidden_states, routing_map, probs)

                def _padded_cp(hidden_states, _orig=orig_cp, _self=self, _B=B, _tile=tile):
                    out = _orig(hidden_states)
                    if _self._in_decode and out.shape[0] == _B:
                        return F.pad(out, (0, 0, 0, 0, 0, _tile - _B))
                    return out

                td.dispatch_preprocess = _sliced_dp
                td.combine_postprocess = _padded_cp
        return self

    def __exit__(self, *exc):
        self._in_decode = False
        for c in self.kda_layers:
            c.layer.forward = c.original
            c.reset(0)
        for c in self.dsa_layers:
            c.layer.forward = c.original
            c.reset(0)
        for td, orig_dp, orig_cp in self._orig_routes:
            td.dispatch_preprocess = orig_dp
            td.combine_postprocess = orig_cp
        self._orig_routes.clear()
