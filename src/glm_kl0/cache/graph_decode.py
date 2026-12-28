"""Piecewise CUDA-Graphed Decode Engine for Shared Megatron KL0 (GLM-5.3-Flash).

Captures all static-shape segments of the 128-row decode forward into CUDA graphs:
  - Body graphs: embedding, mHC pre/post, RMSNorms, KDA projections + conv1d + finish,
    Dense MLPs, DSA projections + output projection, final_layernorm, and output_layer.
  - Per-offset KDA core graphs (keyed by ``(layer_idx, old=L%64, has_state)``): direct
    ``l2norm_fwd`` + ``chunk_kda_fwd`` with permanently cached ``cu_seqlens``/``cu_seqlens_cpu``/``chunk_indices``.
  - Keeps only dynamic DSA index selection + batched TileLang SparseMLA and
    EP4 MoE All-to-All eager between graph replays.

During capture, FLA's bounded (size=4) ``@tensor_cache`` is temporarily disabled and
permanent ``chunk_indices`` are passed explicitly to ``ShortConvolution`` and ``chunk_kda_fwd``
so no graph can ever dereference an evicted cache tensor.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional as F

from glm_kl0.cache.batched_cache_v2 import BatchedDualRolloutV2, _uniform_cu, _uniform_cu_cpu
from glm_kl0.cache.dsa_cache import project as dsa_project
from glm_kl0.cache.kda_cache import BLOCK, finish as kda_finish
from glm_kl0.ops.fast_dsa import select_indices_from_scores, triton_indexer_scores


def _unwrap_gpt(model):
    cur = model
    while True:
        if hasattr(cur, "module"):
            cur = cur.module
        elif hasattr(cur, "language_model"):
            cur = cur.language_model
        else:
            return cur


@lru_cache(maxsize=None)
def _cached_chunk_indices(device, batch_size: int, seg_len: int) -> torch.Tensor:
    from fla.ops.utils import prepare_chunk_indices

    cu_cpu = _uniform_cu_cpu(batch_size, seg_len)
    cu_gpu = _uniform_cu(device, batch_size, seg_len)
    return prepare_chunk_indices(cu_gpu, BLOCK, cu_seqlens_cpu=cu_cpu)


def _capture_graph(fn, pool, stream):
    """Warmup on ``stream`` and capture ``fn`` into a CUDA graph on the same stream.

    Disables FLA's bounded (size=4) ``@tensor_cache`` during warmup/capture so no
    captured graph can bake a dangling pointer to an evictable FLA cache tensor
    (e.g., ``prepare_chunk_offsets`` or ``prepare_chunk_indices``).
    """
    import fla.utils as fla_utils

    prev_disable = getattr(fla_utils, "FLA_DISABLE_TENSOR_CACHE", False)
    fla_utils.FLA_DISABLE_TENSOR_CACHE = True
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=stream):
            fn()
        torch.cuda.synchronize()
        return g
    finally:
        fla_utils.FLA_DISABLE_TENSOR_CACHE = prev_disable


class PiecewiseGraphDecoder:
    """Persistent piecewise CUDA-graph runner bound to fixed-address rollout cache buffers."""

    def __init__(
        self,
        model,
        batch_size: int,
        tile: int = 128,
        max_seq_len: int = 4096,
        *,
        mask_dummy: bool | None = None,
    ):
        from slime_plugins.models.glm5_next import attention as g5n_attn

        self.model = model
        self.gpt = _unwrap_gpt(model)
        self.batch_size = batch_size
        self.tile = tile
        self.max_seq_len = max_seq_len
        self.dev = next(self.gpt.parameters()).device
        self.dtype = next(self.gpt.parameters()).dtype
        self.body_pool = torch.cuda.graph_pool_handle()
        self.kda_pool = torch.cuda.graph_pool_handle()
        self._cap_stream = torch.cuda.Stream(device=self.dev)

        self.cache = BatchedDualRolloutV2(
            model, batch_size=batch_size, tile=tile, max_seq_len=max_seq_len, mask_dummy=mask_dummy
        )
        self.layers = list(self.gpt.decoder.layers)
        assert len(self.layers) == 4
        kda_map = {c.layer: c for c in self.cache.kda_layers}
        dsa_map = {c.layer: c for c in self.cache.dsa_layers}
        self.layer_caches = [kda_map.get(L.self_attention) or dsa_map.get(L.self_attention) for L in self.layers]
        self.is_kda = [isinstance(L.self_attention, g5n_attn.KimiDeltaAttention) for L in self.layers]
        self.is_dense_mlp = [type(L.mlp).__name__ == "MLP" for L in self.layers]

        H_model = self.gpt.config.hidden_size
        hc_mult = self.layers[0].hf_config.hc_mult
        V = self.gpt.output_layer.weight.shape[0]
        self.dec_tokens = torch.zeros((1, tile), dtype=torch.long, device=self.dev)
        self.logits_buf = torch.zeros((1, tile, V), dtype=self.dtype, device=self.dev)
        self.h_streams = torch.zeros((tile, 1, hc_mult * H_model), dtype=self.dtype, device=self.dev)
        self.post_a = [torch.zeros((tile, 1, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.res_a = [torch.zeros((tile, 1, hc_mult, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.post_f = [torch.zeros((tile, 1, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.res_f = [torch.zeros((tile, 1, hc_mult, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.moe_in = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)
        self.moe_out = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)

        self.kda_x = {}
        self.kda_new = {}
        self.kda_core_out = {}
        for i, L in enumerate(self.layers):
            if self.is_kda[i]:
                sa = L.self_attention
                H, Dh = sa.heads, sa.head_dim
                self.kda_x[i] = torch.zeros((1, tile, H_model), dtype=self.dtype, device=self.dev)
                self.kda_new[i] = (
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H), dtype=self.dtype, device=self.dev),
                )
                self.kda_core_out[i] = torch.zeros((1, batch_size, H, Dh), dtype=self.dtype, device=self.dev)

        self.dsa_bufs = {}
        for i, L in enumerate(self.layers):
            if not self.is_kda[i]:
                sa = L.self_attention
                idx = sa.indexer
                self.dsa_bufs[i] = dict(
                    q_new=torch.zeros((batch_size, 1, sa.heads, sa.kv_rank + 64), dtype=self.dtype, device=self.dev),
                    kv_new=torch.zeros((batch_size, sa.kv_rank + 64), dtype=self.dtype, device=self.dev),
                    iq_new=torch.zeros((batch_size, 1, idx.heads, idx.dim), dtype=self.dtype, device=self.dev),
                    ik_new=torch.zeros((batch_size, idx.dim), dtype=self.dtype, device=self.dev),
                    w_new=torch.zeros((batch_size, 1, idx.heads), dtype=torch.float32, device=self.dev),
                    g_new=torch.zeros((batch_size, idx.index_kpool_compress_gate.shape[0]), dtype=self.dtype, device=self.dev),
                    wv=torch.zeros((sa.heads, sa.v_dim, sa.kv_rank), dtype=self.dtype, device=self.dev),
                )

        self._body_captured = False
        self._body_graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self._kda_graphs: dict[tuple[int, int, bool], torch.cuda.CUDAGraph] = {}

    def prepare_rollout(self):
        """Reset logical counters while keeping fixed-address GPU cache buffers intact."""
        for c in self.cache.kda_layers:
            if c._alloc_done and c.batch_size == self.batch_size:
                c.lengths = [0] * self.batch_size
                c.uniform_len = None
                c.has_state = [False] * self.batch_size
                c.mode = "off"
                c.slot_idx = 0
                c.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)
            else:
                c.reset(self.batch_size)
        for c in self.cache.dsa_layers:
            if c._alloc_done and c.batch_size == self.batch_size and c.max_seq_len >= self.max_seq_len:
                c.lengths = [0] * self.batch_size
                c.uniform_len = None
                c.mode = "off"
                c.slot_idx = 0
                c._attn_out.zero_()
                c.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)
            else:
                c.reset(self.batch_size, self.max_seq_len)

    def _run_mhc_pre(self, L, kind: str, h_in: torch.Tensor, post_buf: torch.Tensor, res_buf: torch.Tensor):
        from slime_plugins.models.glm5_next import glm5_next as g5n

        cfg = L.hf_config
        x, post, res = g5n.mhc_pre(
            h_in,
            getattr(L, f"hc_{kind}_fn"),
            getattr(L, f"hc_{kind}_scale"),
            getattr(L, f"hc_{kind}_base"),
            cfg.hc_mult,
            cfg.rms_norm_eps,
            cfg.hc_eps,
            cfg.hc_sinkhorn_iters,
        )
        post_buf.copy_(post)
        res_buf.copy_(res)
        return x

    def _kda_pre_ops(self, i: int, x: torch.Tensor):
        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        shape = (layer.heads, layer.head_dim)
        x_1th = x.transpose(0, 1)
        self.kda_x[i].copy_(x_1th)
        cu_conv = _uniform_cu(self.dev, B, 4)
        cu_conv_cpu = _uniform_cu_cpu(B, 4)
        ci_conv = _cached_chunk_indices(self.dev, B, 4)
        q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
        targets = (q_new, k_new, v_new)
        for idx_n, name in enumerate(("q", "k", "v")):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]
            conv = getattr(layer, name + "_conv1d")
            hi = c.hist_in[name]
            hp = c.hist_prev[name]
            hi[:, :3].copy_(hp)
            hi[:, 3].copy_(raw_b)
            hp.copy_(hi[:, 1:])
            y_flat, _ = conv(
                hi.view(1, B * 4, -1),
                cu_seqlens=cu_conv,
                cu_seqlens_cpu=cu_conv_cpu,
                chunk_indices=ci_conv,
            )
            targets[idx_n].copy_(y_flat.view(B, 4, -1)[:, 3].unflatten(-1, shape))
        g_new.copy_(layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape))
        b_new.copy_(layer.b_proj(x_1th).sigmoid()[0, :B])

    def _kda_post_and_dense_mlp(self, i: int):
        from slime_plugins.models.glm5_next import glm5_next as g5n

        L = self.layers[i]
        c = self.layer_caches[i]
        B = self.batch_size
        out = kda_finish(c.layer, self.kda_x[i], self.kda_core_out[i])
        if B < self.tile:
            out = F.pad(out, (0, 0, 0, 0, 0, self.tile - B))
        h = g5n.mhc_post(out, self.h_streams, self.post_a[i], self.res_a[i])
        x_f = self._run_mhc_pre(L, "ffn", h, self.post_f[i], self.res_f[i])
        x_f = L.pre_mlp_layernorm(x_f)
        out_f, bias_f = L.mlp(x_f)
        if bias_f is not None:
            out_f = out_f + bias_f
        h = g5n.mhc_post(out_f, h, self.post_f[i], self.res_f[i])
        self.h_streams.copy_(h)

    def _dsa_pre_ops(self, i: int, x: torch.Tensor):
        c = self.layer_caches[i]
        B = self.batch_size
        p_all, wv = dsa_project(c.layer, x.squeeze(1), score_rows=None)
        db = self.dsa_bufs[i]
        db["q_new"].copy_(F.pad(p_all["q"][:B], (0, 64)).unsqueeze(1))
        db["kv_new"].copy_(F.pad(p_all["kv"][:B, None], (0, 64))[:, 0])
        db["iq_new"].copy_(p_all["iq"][:B, None])
        db["ik_new"].copy_(p_all["ik"][:B])
        db["w_new"].copy_(p_all["weights"][:B, None])
        db["g_new"].copy_(p_all["gates"][:B])
        db["wv"].copy_(wv)

    def _capture_body_graphs(self):
        from slime_plugins.models.glm5_next import glm5_next as g5n

        if self._body_captured:
            return
        hist_bak = {
            i: {n: self.layer_caches[i].hist_prev[n].clone() for n in ("q", "k", "v")}
            for i in range(len(self.layers))
            if self.is_kda[i]
        }

        def seg_0():
            L0 = self.layers[0]
            h0 = self.gpt.embedding(input_ids=self.dec_tokens, position_ids=None)
            hc = L0.hf_config.hc_mult
            h_exp = h0.unsqueeze(-2).expand(*h0.shape[:-1], hc, h0.shape[-1]).flatten(-2).contiguous()
            self.h_streams.copy_(h_exp)
            x = self._run_mhc_pre(L0, "attn", self.h_streams, self.post_a[0], self.res_a[0])
            x = L0.input_layernorm(x)
            self._kda_pre_ops(0, x)

        self._body_graphs["seg_0"] = _capture_graph(seg_0, self.body_pool, self._cap_stream)

        for i in (1, 2):
            def seg_mid(_prev=i - 1, _cur=i):
                self._kda_post_and_dense_mlp(_prev)
                Lc = self.layers[_cur]
                x = self._run_mhc_pre(Lc, "attn", self.h_streams, self.post_a[_cur], self.res_a[_cur])
                x = Lc.input_layernorm(x)
                self._kda_pre_ops(_cur, x)

            self._body_graphs[f"seg_{i}"] = _capture_graph(seg_mid, self.body_pool, self._cap_stream)

        def seg_3():
            self._kda_post_and_dense_mlp(2)
            L3 = self.layers[3]
            x = self._run_mhc_pre(L3, "attn", self.h_streams, self.post_a[3], self.res_a[3])
            x = L3.input_layernorm(x)
            self._dsa_pre_ops(3, x)

        self._body_graphs["seg_3"] = _capture_graph(seg_3, self.body_pool, self._cap_stream)

        def seg_4():
            L3 = self.layers[3]
            c3 = self.layer_caches[3]
            db = self.dsa_bufs[3]
            B = self.batch_size
            value = torch.bmm(c3._attn_out.transpose(0, 1), db["wv"].transpose(1, 2)).transpose(0, 1)
            out_b = c3.layer.o_proj(value.flatten(1))[:B]
            out = out_b if B == self.tile else F.pad(out_b, (0, 0, 0, self.tile - B))
            h = g5n.mhc_post(out.unsqueeze(1), self.h_streams, self.post_a[3], self.res_a[3])
            self.h_streams.copy_(h)
            x_f = self._run_mhc_pre(L3, "ffn", self.h_streams, self.post_f[3], self.res_f[3])
            self.moe_in.copy_(L3.pre_mlp_layernorm(x_f))

        self._body_graphs["seg_4"] = _capture_graph(seg_4, self.body_pool, self._cap_stream)

        def seg_5():
            L3 = self.layers[3]
            h = g5n.mhc_post(self.moe_out, self.h_streams, self.post_f[3], self.res_f[3])
            h = h.unflatten(-1, (L3.hf_config.hc_mult, -1)).float().mean(-2).to(h.dtype)
            h = self.gpt.decoder.final_layernorm(h)
            from glm_kl0.determinism.sparse_output import get_raw_forward

            out_fn = get_raw_forward(self.gpt.output_layer)
            logits, _ = out_fn(h)
            self.logits_buf.copy_(logits.transpose(0, 1))

        self._body_graphs["seg_5"] = _capture_graph(seg_5, self.body_pool, self._cap_stream)

        for i, d in hist_bak.items():
            for n, t in d.items():
                self.layer_caches[i].hist_prev[n].copy_(t)

        self._body_captured = True

    def _run_kda_core_graphed(self, i: int):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.chunk import chunk_kda_fwd

        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim
        L = c.uniform_len
        assert L is not None
        old = L % BLOCK
        seg_len = old + 1
        commit = seg_len == BLOCK
        has_state = c.has_state[0]
        key = (i, old, has_state)

        g = self._kda_graphs.get(key)
        if g is None:
            q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
            cu_gpu = _uniform_cu(self.dev, B, seg_len)
            cu_cpu = _uniform_cu_cpu(B, seg_len)
            ci = _cached_chunk_indices(self.dev, B, seg_len)
            scale = Dh ** -0.5

            def kda_step():
                c.pend_q[:, old].copy_(q_new)
                c.pend_k[:, old].copy_(k_new)
                c.pend_v[:, old].copy_(v_new)
                c.pend_g[:, old].copy_(g_new)
                c.pend_b[:, old].copy_(b_new)
                if commit:
                    q_cat = c.pend_q.view(1, B * BLOCK, H, Dh)
                    k_cat = c.pend_k.view(1, B * BLOCK, H, Dh)
                    v_cat = c.pend_v.view(1, B * BLOCK, H, Dh)
                    g_cat = c.pend_g.view(1, B * BLOCK, H, Dh)
                    b_cat = c.pend_b.view(1, B * BLOCK, H)
                else:
                    q_cat = c.pend_q[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    k_cat = c.pend_k[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    v_cat = c.pend_v[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    g_cat = c.pend_g[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    b_cat = c.pend_b[:, :seg_len].contiguous().view(1, B * seg_len, H)
                qn, _ = l2norm_fwd(q_cat)
                kn, _ = l2norm_fwd(k_cat)
                y_cat, final_st, *_ = chunk_kda_fwd(
                    q=qn, k=kn, v=v_cat, g=g_cat, beta=b_cat,
                    scale=scale,
                    initial_state=c.state if has_state else None,
                    output_final_state=commit,
                    cu_seqlens=cu_gpu,
                    cu_seqlens_cpu=cu_cpu,
                    chunk_indices=ci,
                    chunk_size=BLOCK,
                    safe_gate=False,
                    lower_bound=layer.lower_bound,
                    use_gate_in_kernel=True,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                )
                self.kda_core_out[i][0].copy_(y_cat.view(B, seg_len, H, Dh)[:, -1])
                if commit:
                    c.state.copy_(final_st)

            st_bak = c.state.clone() if commit else None
            g = _capture_graph(kda_step, self.kda_pool, self._cap_stream)
            if st_bak is not None:
                c.state.copy_(st_bak)
            self._kda_graphs[key] = g

        g.replay()
        if commit:
            for b in range(B):
                c.has_state[b] = True
        c.uniform_len = L + 1
        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += B

    def _run_dsa_attend_eager(self, i: int):
        c = self.layer_caches[i]
        db = self.dsa_bufs[i]
        idx = c.layer.indexer
        pool_size = idx.pool_size
        topk = idx.topk
        B = self.batch_size
        L = c.uniform_len
        assert L is not None
        end = L + 1
        assert end <= c.max_seq_len, f"end={end} > max_seq_len={c.max_seq_len}"

        c.kv_buf[:, L, 0].copy_(db["kv_new"])
        c.ik_buf[:, L].copy_(db["ik_new"])
        c.gates_buf[:, L].copy_(db["g_new"])

        count = end // pool_size
        if end % pool_size == 0:
            g_idx = count - 1
            span = slice(g_idx * pool_size, end)
            keys = c.ik_buf[:, span]
            gates = c.gates_buf[:, span].float()
            w_p = (gates + idx.index_kpool_compress_ape.float()).softmax(1)
            c.pool_buf[:, g_idx].copy_((keys.float() * w_p).sum(1).to(keys.dtype))

        if count:
            scores = triton_indexer_scores(db["iq_new"], c.pool_buf, db["w_new"], count)[:, 0]
        else:
            scores = torch.empty((B, 0), dtype=torch.float32, device=self.dev)
        c.pos_buf.fill_(end)
        ix = select_indices_from_scores(scores, c.pos_buf, pool_size, topk)
        ob, _ = c._mla_kernel(db["q_new"], c.kv_buf, ix.unsqueeze(1).contiguous())
        c._attn_out[:B].copy_(ob[:, 0])
        c.uniform_len = end
        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += B

    def step(self, cur_toks: torch.Tensor) -> torch.Tensor:
        """Execute one full 4-layer graphed decode step for ``cur_toks: [B]`` -> ``logits [1, tile, V]``."""
        if not self._body_captured:
            self._capture_body_graphs()

        self.dec_tokens[0, : self.batch_size].copy_(cur_toks)
        self._body_graphs["seg_0"].replay()
        self._run_kda_core_graphed(0)
        self._body_graphs["seg_1"].replay()
        self._run_kda_core_graphed(1)
        self._body_graphs["seg_2"].replay()
        self._run_kda_core_graphed(2)
        self._body_graphs["seg_3"].replay()
        self._run_dsa_attend_eager(3)
        self._body_graphs["seg_4"].replay()

        out_m, bias_m = self.layers[3].mlp(self.moe_in)
        if bias_m is not None:
            out_m = out_m + bias_m
        self.moe_out.copy_(out_m)

        self._body_graphs["seg_5"].replay()
        return self.logits_buf

    def rollout_context(self):
        return _GraphRolloutContext(self)


class _GraphRolloutContext:
    """Context manager that attaches prefill/MoE hooks while preserving fixed-address graph buffers."""

    def __init__(self, decoder: PiecewiseGraphDecoder):
        self.decoder = decoder
        self.cache = decoder.cache

    def __enter__(self):
        assert not self.decoder.model.training
        self.decoder.prepare_rollout()
        for c in self.cache.kda_layers:
            c.layer.forward = c.forward
        for c in self.cache.dsa_layers:
            c.layer.forward = c.forward
        if self.cache._mask_dummy and self.cache.batch_size < self.cache.tile:
            B = self.cache.batch_size
            tile = self.cache.tile
            for ml in self.cache.moe_layers:
                td = ml.token_dispatcher
                orig_dp = td.dispatch_preprocess
                orig_cp = td.combine_postprocess
                self.cache._orig_routes.append((td, orig_dp, orig_cp))

                def _sliced_dp(hidden_states, routing_map, probs, _orig=orig_dp, _c=self.cache, _B=B):
                    if _c._in_decode and routing_map.shape[0] > _B:
                        return _orig(hidden_states[:_B], routing_map[:_B], probs[:_B])
                    return _orig(hidden_states, routing_map, probs)

                def _padded_cp(hidden_states, _orig=orig_cp, _c=self.cache, _B=B, _tile=tile):
                    out = _orig(hidden_states)
                    if _c._in_decode and out.shape[0] == _B:
                        return F.pad(out, (0, 0, 0, 0, 0, _tile - _B))
                    return out

                td.dispatch_preprocess = _sliced_dp
                td.combine_postprocess = _padded_cp
        return self.cache

    def __exit__(self, *exc):
        self.cache._in_decode = False
        for c in self.cache.kda_layers:
            c.layer.forward = c.original
            c.mode = "off"
        for c in self.cache.dsa_layers:
            c.layer.forward = c.original
            c.mode = "off"
        for td, orig_dp, orig_cp in self.cache._orig_routes:
            td.dispatch_preprocess = orig_dp
            td.combine_postprocess = orig_cp
        self.cache._orig_routes.clear()


_GRAPH_DECODER_CACHE: dict[tuple[int, int, int, int, bool | None], PiecewiseGraphDecoder] = {}


def clear_graph_decoder_cache(model=None) -> int:
    """Evict cached ``PiecewiseGraphDecoder`` instances for ``model`` (or all models when ``None``)."""
    if model is None:
        count = len(_GRAPH_DECODER_CACHE)
        _GRAPH_DECODER_CACHE.clear()
        return count
    target_id = id(model)
    stale_keys = [k for k, dec in _GRAPH_DECODER_CACHE.items() if k[0] == target_id or dec.model is model]
    for k in stale_keys:
        del _GRAPH_DECODER_CACHE[k]
    return len(stale_keys)


def get_graph_decoder(
    model,
    batch_size: int,
    tile: int = 128,
    max_seq_len: int = 4096,
    *,
    mask_dummy: bool | None = None,
) -> PiecewiseGraphDecoder:
    cap = max(4096, (max_seq_len + 1023) // 1024 * 1024)
    key = (id(model), batch_size, tile, cap, mask_dummy)
    dec = _GRAPH_DECODER_CACHE.get(key)
    if dec is None:
        dec = PiecewiseGraphDecoder(
            model, batch_size=batch_size, tile=tile, max_seq_len=cap, mask_dummy=mask_dummy
        )
        _GRAPH_DECODER_CACHE[key] = dec
    return dec
