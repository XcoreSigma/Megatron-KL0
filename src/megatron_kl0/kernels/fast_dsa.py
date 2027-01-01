"""Deterministic, batch/length-invariant Triton pooled-indexer score kernel for GLM-5.3-Flash DSA.

Every (query, group_block) tile computes the exact same FP32 IEEE ``tl.dot([H, D], [D, BLOCK_G])``
regardless of batch size ``B``, query count ``M``, or total pool count ``G``. This guarantees
100% bit-exact index selection across prefill, batched decode, and training in a single kernel launch.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from megatron_kl0.integrations import glm5


@triton.jit
def _indexer_scores_kernel(
    q_ptr,          # [B, M, H, D] bf16 or fp32
    k_ptr,          # [B, K_stride_b, D] bf16 or fp32
    w_ptr,          # [B, M, H] fp32
    out_ptr,        # [B, M, G] fp32
    M,
    G,
    stride_qb, stride_qm, stride_qh, stride_qd,
    stride_kb, stride_kg, stride_kd,
    stride_wb, stride_wm, stride_wh,
    stride_ob, stride_om, stride_og,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    bm = tl.program_id(0)
    bg = tl.program_id(1)
    b = bm // M
    m = bm % M

    g_offs = bg * BLOCK_G + tl.arange(0, BLOCK_G)
    g_mask = g_offs < G
    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)

    q_ptrs = q_ptr + b * stride_qb + m * stride_qm + h_offs[:, None] * stride_qh + d_offs[None, :] * stride_qd
    q = tl.load(q_ptrs).to(tl.float32)

    k_ptrs = k_ptr + b * stride_kb + g_offs[:, None] * stride_kg + d_offs[None, :] * stride_kd
    k = tl.load(k_ptrs, mask=g_mask[:, None], other=0.0).to(tl.float32)

    w_ptrs = w_ptr + b * stride_wb + m * stride_wm + h_offs * stride_wh
    w = tl.load(w_ptrs).to(tl.float32)

    dot = tl.dot(q, tl.trans(k), input_precision="ieee")
    dot = tl.maximum(dot, 0.0)
    scores = tl.sum(dot * w[:, None], axis=0)

    out_ptrs = out_ptr + b * stride_ob + m * stride_om + g_offs * stride_og
    tl.store(out_ptrs, scores, mask=g_mask)


def triton_indexer_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    groups: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute indexer scores for ``q: [B, M, H, D]``, ``k: [B, >=G, D]``, ``weights: [B, M, H]``.

    Returns ``scores: [B, M, groups]`` in FP32. Bit-exact across any ``(B, M, groups)``.
    """
    assert q.ndim == 4 and k.ndim == 3 and weights.ndim == 3
    B, M, H, D = q.shape
    assert k.shape[0] == B and k.shape[1] >= groups and k.shape[2] == D
    assert weights.shape == (B, M, H)
    assert H == 32 and D == 128

    if out is None:
        out = torch.empty((B, M, groups), dtype=torch.float32, device=q.device)
    else:
        assert out.shape == (B, M, groups) and out.dtype == torch.float32 and out.device == q.device
    if groups == 0 or M == 0 or B == 0:
        return out

    BLOCK_G = 64
    grid = (B * M, triton.cdiv(groups, BLOCK_G))
    _indexer_scores_kernel[grid](
        q, k, weights, out,
        M, groups,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2),
        weights.stride(0), weights.stride(1), weights.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        H=H, D=D, BLOCK_G=BLOCK_G,
    )
    return out


@triton.jit
def _dsa_append_uniform_kernel(
    kv_buf_ptr,
    ik_buf_ptr,
    g_buf_ptr,
    kv_new_ptr,
    ik_new_ptr,
    g_new_ptr,
    pos,
    stride_kvb_b,
    stride_kvb_l,
    stride_ikb_b,
    stride_ikb_l,
    stride_gb_b,
    stride_gb_l,
    stride_kvn_b,
    stride_ikn_b,
    stride_gn_b,
    KV_D: tl.constexpr,
    IK_D: tl.constexpr,
    G_D: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_IK: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    p = pos.to(tl.int64)
    kv_offs = tl.arange(0, BLOCK_KV)
    kv_m = kv_offs < KV_D
    kv_val = tl.load(kv_new_ptr + b * stride_kvn_b + kv_offs, mask=kv_m)
    tl.store(kv_buf_ptr + b * stride_kvb_b + p * stride_kvb_l + kv_offs, kv_val, mask=kv_m)

    ik_offs = tl.arange(0, BLOCK_IK)
    ik_m = ik_offs < IK_D
    ik_val = tl.load(ik_new_ptr + b * stride_ikn_b + ik_offs, mask=ik_m)
    tl.store(ik_buf_ptr + b * stride_ikb_b + p * stride_ikb_l + ik_offs, ik_val, mask=ik_m)

    g_offs = tl.arange(0, BLOCK_G)
    g_m = g_offs < G_D
    g_val = tl.load(g_new_ptr + b * stride_gn_b + g_offs, mask=g_m)
    tl.store(g_buf_ptr + b * stride_gb_b + p * stride_gb_l + g_offs, g_val, mask=g_m)


@triton.jit
def _dsa_append_hetero_kernel(
    kv_buf_ptr,
    ik_buf_ptr,
    g_buf_ptr,
    kv_new_ptr,
    ik_new_ptr,
    g_new_ptr,
    act_idx_ptr,
    act_l_ptr,
    stride_kvb_b,
    stride_kvb_l,
    stride_ikb_b,
    stride_ikb_l,
    stride_gb_b,
    stride_gb_l,
    stride_kvn_b,
    stride_ikn_b,
    stride_gn_b,
    KV_D: tl.constexpr,
    IK_D: tl.constexpr,
    G_D: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_IK: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    idx_i = tl.program_id(0)
    b = tl.load(act_idx_ptr + idx_i).to(tl.int64)
    p = tl.load(act_l_ptr + idx_i).to(tl.int64)
    kv_offs = tl.arange(0, BLOCK_KV)
    kv_m = kv_offs < KV_D
    kv_val = tl.load(kv_new_ptr + b * stride_kvn_b + kv_offs, mask=kv_m)
    tl.store(kv_buf_ptr + b * stride_kvb_b + p * stride_kvb_l + kv_offs, kv_val, mask=kv_m)

    ik_offs = tl.arange(0, BLOCK_IK)
    ik_m = ik_offs < IK_D
    ik_val = tl.load(ik_new_ptr + b * stride_ikn_b + ik_offs, mask=ik_m)
    tl.store(ik_buf_ptr + b * stride_ikb_b + p * stride_ikb_l + ik_offs, ik_val, mask=ik_m)

    g_offs = tl.arange(0, BLOCK_G)
    g_m = g_offs < G_D
    g_val = tl.load(g_new_ptr + b * stride_gn_b + g_offs, mask=g_m)
    tl.store(g_buf_ptr + b * stride_gb_b + p * stride_gb_l + g_offs, g_val, mask=g_m)


def dsa_append_uniform(
    kv_buf: torch.Tensor,
    ik_buf: torch.Tensor,
    gates_buf: torch.Tensor,
    kv_new: torch.Tensor,
    ik_new: torch.Tensor,
    g_new: torch.Tensor,
    pos: int,
) -> None:
    """Append one decode token's ``(kv, ik, gates)`` at uniform ``pos`` in a single launch."""
    if not kv_buf.is_cuda:
        kv_buf[:, pos, 0].copy_(kv_new)
        ik_buf[:, pos].copy_(ik_new)
        gates_buf[:, pos].copy_(g_new)
        return
    B = int(kv_new.shape[0])
    kv_d = int(kv_new.shape[1])
    ik_d = int(ik_new.shape[1])
    g_d = int(g_new.shape[1])
    _dsa_append_uniform_kernel[(B,)](
        kv_buf,
        ik_buf,
        gates_buf,
        kv_new,
        ik_new,
        g_new,
        pos,
        kv_buf.stride(0),
        kv_buf.stride(1),
        ik_buf.stride(0),
        ik_buf.stride(1),
        gates_buf.stride(0),
        gates_buf.stride(1),
        kv_new.stride(0),
        ik_new.stride(0),
        g_new.stride(0),
        KV_D=kv_d,
        IK_D=ik_d,
        G_D=g_d,
        BLOCK_KV=max(16, triton.next_power_of_2(kv_d)),
        BLOCK_IK=max(16, triton.next_power_of_2(ik_d)),
        BLOCK_G=max(16, triton.next_power_of_2(g_d)),
        num_warps=4,
    )


def dsa_append_hetero(
    kv_buf: torch.Tensor,
    ik_buf: torch.Tensor,
    gates_buf: torch.Tensor,
    kv_new: torch.Tensor,
    ik_new: torch.Tensor,
    g_new: torch.Tensor,
    act_idx: torch.Tensor,
    act_l: torch.Tensor,
) -> None:
    """Append one decode token's ``(kv, ik, gates)`` at per-slot ``(act_idx, act_l)`` in one launch."""
    n_act = int(act_idx.shape[0])
    if n_act == 0:
        return
    if not kv_buf.is_cuda:
        kv_buf[act_idx, act_l, 0] = kv_new[act_idx]
        ik_buf[act_idx, act_l] = ik_new[act_idx]
        gates_buf[act_idx, act_l] = g_new[act_idx]
        return
    kv_d = int(kv_new.shape[1])
    ik_d = int(ik_new.shape[1])
    g_d = int(g_new.shape[1])
    _dsa_append_hetero_kernel[(n_act,)](
        kv_buf,
        ik_buf,
        gates_buf,
        kv_new,
        ik_new,
        g_new,
        act_idx,
        act_l,
        kv_buf.stride(0),
        kv_buf.stride(1),
        ik_buf.stride(0),
        ik_buf.stride(1),
        gates_buf.stride(0),
        gates_buf.stride(1),
        kv_new.stride(0),
        ik_new.stride(0),
        g_new.stride(0),
        KV_D=kv_d,
        IK_D=ik_d,
        G_D=g_d,
        BLOCK_KV=max(16, triton.next_power_of_2(kv_d)),
        BLOCK_IK=max(16, triton.next_power_of_2(ik_d)),
        BLOCK_G=max(16, triton.next_power_of_2(g_d)),
        num_warps=4,
    )


@triton.jit
def _mask_scores_causal_kernel(
    scores_ptr,
    pos_ptr,
    G,
    stride_s0,
    stride_s1,
    POOL_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    n = tl.program_id(0)
    bg = tl.program_id(1)
    comp = tl.load(pos_ptr + n).to(tl.int32) // POOL_SIZE
    offs = bg * BLOCK_G + tl.arange(0, BLOCK_G)
    m = (offs < G) & (offs >= comp)
    tl.store(scores_ptr + n * stride_s0 + offs * stride_s1, -float("inf"), mask=m)


@triton.jit
def _expand_indices_kernel(
    out_ptr,
    sel_ptr,
    pos_ptr,
    stride_o0,
    stride_sel0,
    stride_sel1,
    KEEP,
    UNIFORM_END_VAL,
    HAS_SEL: tl.constexpr,
    UNIFORM_END: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    bw = tl.program_id(1)
    cols = bw * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = cols < WIDTH
    pos = UNIFORM_END_VAL if UNIFORM_END else tl.load(pos_ptr + n).to(tl.int32)
    comp = pos // POOL_SIZE
    val = tl.full((BLOCK_W,), -1, dtype=tl.int32)
    if HAS_SEL:
        in_sel = cols < (KEEP * POOL_SIZE)
        sel_k = tl.where(in_sel, cols // POOL_SIZE, 0)
        g = tl.load(sel_ptr + n * stride_sel0 + sel_k * stride_sel1, mask=in_sel, other=comp).to(tl.int32)
        tok = g * POOL_SIZE + (cols % POOL_SIZE)
        val = tl.where(in_sel & (g < comp), tok, val)
    in_tail = (cols >= TOPK) & (cols < TOPK + POOL_SIZE - 1)
    t_tok = comp * POOL_SIZE + (cols - TOPK)
    val = tl.where(in_tail & (t_tok < pos), t_tok, val)
    tl.store(out_ptr + n * stride_o0 + cols, val, mask=mask)


def select_indices_from_scores_into(
    scores: torch.Tensor,          # [N, G] fp32 (mutated in-place for causal mask when hetero)
    positions: torch.Tensor | None,  # [N] int64 (1-based sequence lengths; optional when uniform_end is set)
    pool_size: int,
    topk: int,
    out_buf: torch.Tensor,         # contiguous int32 [N, 1, 1, width] or [N, 1, width]
    *,
    uniform_end: int | None = None,
) -> torch.Tensor:
    """Zero-allocation stable causal top-k pool expansion directly into ``out_buf``."""
    assert topk % pool_size == 0
    N, groups = int(scores.shape[0]), int(scores.shape[1])
    width = (topk + pool_size - 1 + 63) // 64 * 64
    out_2d = out_buf.view(N, width)
    assert out_2d.dtype == torch.int32 and out_2d.is_contiguous()

    if not out_buf.is_cuda:
        pos_t = (
            torch.full((N,), int(uniform_end), dtype=torch.long, device=scores.device)
            if uniform_end is not None
            else positions
        )
        assert pos_t is not None
        res = select_indices_from_scores(scores, pos_t, pool_size, topk)
        out_2d.copy_(res[:, 0])
        return out_buf

    keep = 0
    selected = None
    if groups > 0:
        if uniform_end is not None:
            comp_u = int(uniform_end) // pool_size
            if groups > comp_u:
                scores[:, comp_u:].fill_(-torch.inf)
        else:
            assert positions is not None
            BLOCK_G = 128
            _mask_scores_causal_kernel[(N, triton.cdiv(groups, BLOCK_G))](
                scores,
                positions,
                groups,
                scores.stride(0),
                scores.stride(1),
                POOL_SIZE=pool_size,
                BLOCK_G=BLOCK_G,
                num_warps=4,
            )
        keep = min(topk // pool_size, groups)
        selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :keep]

    BLOCK_W = 256
    has_sel = selected is not None and keep > 0
    dummy_ptr = out_2d
    _expand_indices_kernel[(N, triton.cdiv(width, BLOCK_W))](
        out_2d,
        selected if has_sel else dummy_ptr,
        positions if uniform_end is None else dummy_ptr,
        out_2d.stride(0),
        selected.stride(0) if has_sel else 0,
        selected.stride(1) if has_sel else 0,
        keep,
        int(uniform_end) if uniform_end is not None else 0,
        HAS_SEL=has_sel,
        UNIFORM_END=uniform_end is not None,
        POOL_SIZE=pool_size,
        TOPK=topk,
        WIDTH=width,
        BLOCK_W=BLOCK_W,
        num_warps=4,
    )
    return out_buf


def select_indices_from_scores(
    scores: torch.Tensor,       # [N, G] fp32 (mutated in-place for causal mask)
    positions: torch.Tensor,    # [N] int64 (1-based sequence lengths)
    pool_size: int,
    topk: int,
) -> torch.Tensor:
    """Stable causal top-k pool expansion -> ``[N, 1, width]`` int32."""
    assert topk % pool_size == 0
    N, groups = scores.shape
    dev = scores.device
    width = (topk + pool_size - 1 + 63) // 64 * 64
    out = torch.full((N, 1, width), -1, dtype=torch.int32, device=dev)
    offsets = torch.arange(pool_size, device=dev)
    complete = positions // pool_size
    if groups:
        scores.masked_fill_(torch.arange(groups, device=dev)[None] >= complete[:, None], -torch.inf)
        keep = min(topk // pool_size, groups)
        selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :keep]
        expanded = selected.unsqueeze(-1) * pool_size + offsets
        expanded.masked_fill_((selected >= complete[:, None]).unsqueeze(-1), -1)
        out[:, 0, : keep * pool_size] = expanded.flatten(1).int()
    tail = complete[:, None] * pool_size + offsets[:-1]
    out[:, 0, topk : topk + pool_size - 1] = torch.where(tail < positions[:, None], tail, -1).int()
    return out


@torch.no_grad()
def triton_pooled_indexer_topk(q, k, weights, gates, ape, cu_seqlens, topk, pool_size, *, query_start=0):
    """Drop-in replacement for ``sparse_order.full`` using bit-exact Triton indexer scores."""
    cu = cu_seqlens.tolist()
    outputs = []
    for start, end in zip(cu, cu[1:]):
        lo = max(start - query_start, 0)
        hi = min(end - query_start, len(q))
        if lo >= hi:
            continue
        n = (end - start) // pool_size
        if n:
            keys = k[start : start + n * pool_size].view(n, pool_size, -1)
            logits = gates[start : start + n * pool_size].float().view(n, pool_size, -1)
            pooled = (keys.float() * (logits + ape.float()).softmax(1)).sum(1).to(k.dtype)
        else:
            pooled = k[:0]

        q_seg = q[lo:hi]
        w_seg = weights[lo:hi]
        pos = torch.arange(lo + 1, hi + 1, device=q.device) + query_start - start
        if n:
            scores = triton_indexer_scores(
                q_seg.unsqueeze(0), pooled.unsqueeze(0), w_seg.unsqueeze(0), n
            )[0]
        else:
            scores = torch.empty((hi - lo, 0), dtype=torch.float32, device=q.device)
        ix = select_indices_from_scores(scores, pos, pool_size, topk)
        if start:
            ix = torch.where(ix >= 0, ix + start, -1)
        outputs.append(ix)
    return torch.cat(outputs, dim=0)


def install():
    attention = glm5.get_glm5_attention_module()
    originals = ((attention, "pooled_indexer_topk", attention.pooled_indexer_topk),)
    attention.pooled_indexer_topk = triton_pooled_indexer_topk
    return originals
