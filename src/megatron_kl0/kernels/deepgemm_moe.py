"""Scoped, reversible DeepGEMM BF16 contiguous expert forward adapter for Megatron TEGroupedMLP.

Replaces ONLY the forward ``layout="TN"`` grouped GEMM of the target model's
``TEGroupedMLP.linear_fc1`` and ``TEGroupedMLP.linear_fc2`` modules with
``deep_gemm.m_grouped_bf16_gemm_nt_contiguous``. Backward passes (``grad=True`` or
``layout != "TN"``) and any grouped linear outside the installed model stay on
Transformer Engine's native ``general_grouped_gemm``.

Key invariants:
- **Zero silent fallback**: Every DeepGEMM precondition (BF16, contiguous, 128-row-aligned
  ``m_splits``, ``single_output=True``, ``use_bias=False``) is validated and fails closed.
- **Live weight visibility**: Forward- and reverse-contiguous expert weights (including
  Megatron DDP reverse-contiguous flat buffers) use zero-copy ``as_strided`` views so
  in-place optimizer updates are immediately visible; non-contiguous weights are stacked
  fresh on every call and never cached.
- **Race-free H2D ID staging**: ``ExpertIdBuilder`` uses per-(device, stream) rings of
  independent pinned-CPU + GPU staging slots guarded by CUDA events recorded after
  ``repeat_interleave(128)`` and synchronized before slot reuse or release, eliminating
  single-buffer premature H2D overwrite and cross-stream hazards.
- **Scoped, reversible, multi-model safe**: Ref-counted global shim + ``ContextVar``
  per-module scoping + atomic rollback on partial installation failure.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Sequence
import weakref

import torch
import torch.nn.functional as F

from megatron_kl0.config import configure_deepgemm_jit_cache, parse_bool_env
from megatron_kl0.integrations.megatron import get_te_grouped_mlp_cls

_ACTIVE_SCOPE: ContextVar[tuple["DeepGemmExpertController", str] | None] = ContextVar(
    "megatron_kl0_deepgemm_scope",
    default=None,
)

_LOCK = threading.RLock()
_ACTIVE_CONTROLLERS: set["DeepGemmExpertController"] = set()
_MODEL_CONTROLLERS: "weakref.WeakKeyDictionary[Any, DeepGemmExpertController]" = weakref.WeakKeyDictionary()
_ORIG_GENERAL_GROUPED_GEMM: Callable[..., Any] | None = None
_PATCHED_GL_MODULE: Any = None


def _get_grouped_linear_module():
    import transformer_engine.pytorch.module.grouped_linear as gl

    return gl


def _check_deep_gemm_gpu_support() -> None:
    if not torch.cuda.is_available():
        return
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        raise RuntimeError(
            f"MOE_EXPERT_GEMM=deepgemm requires Hopper or newer GPU architecture (sm_90+), "
            f"got sm_{major}{minor}. Switch to Transformer Engine grouped GEMM with "
            "MOE_EXPERT_GEMM=te (or KL0_PRESET=compat)."
        )


def _get_deep_gemm_fn():
    _check_deep_gemm_gpu_support()
    try:
        import deep_gemm
    except Exception as exc:
        raise RuntimeError(
            "MOE_EXPERT_GEMM=deepgemm requires the deep_gemm package to be installed and importable "
            "in every worker. Install deep_gemm, or switch to Transformer Engine grouped GEMM with "
            "MOE_EXPERT_GEMM=te (or KL0_PRESET=compat)."
        ) from exc

    fn = getattr(deep_gemm, "m_grouped_bf16_gemm_nt_contiguous", None)
    if not callable(fn):
        raise RuntimeError(
            "MOE_EXPERT_GEMM=deepgemm requires deep_gemm.m_grouped_bf16_gemm_nt_contiguous. "
            "Install a compatible deep_gemm build, or switch to MOE_EXPERT_GEMM=te (or KL0_PRESET=compat)."
        )
    return fn


_MASKED_EVAL_ENV = "MEGATRON_KL0_DEEPGEMM_MASKED_EVAL"
_MASKED_MAX_TOKENS_ENV = "MEGATRON_KL0_DEEPGEMM_MASKED_MAX_TOKENS"
_DIRECT_DEEPEP_ENV = "MEGATRON_KL0_DEEPGEMM_DIRECT_DEEPEP"
_DIRECT_DEEPEP_GRAPH_ENV = "MEGATRON_KL0_DIRECT_DEEPEP_GRAPH"
_MASKED_BUCKETS = (64, 128, 256)
_MASKED_EXPECTED_M = {64: 4, 128: 8, 256: 16}

_TRITON_MASKED_OPS: tuple[Callable[..., Any], Callable[..., Any]] | None = None
_TRITON_DIRECT_DEEPEP_OPS: tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any]] | None = None
_TRITON_DIRECT_DEEPEP_GRAPH_OPS: tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any]] | None = None


def _get_deep_gemm_masked_fn():
    try:
        import deep_gemm
    except Exception:
        return None
    fn = getattr(deep_gemm, "m_grouped_bf16_gemm_nt_masked", None)
    return fn if callable(fn) else None


def _get_weighted_swiglu_fn():
    from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

    return weighted_bias_swiglu_impl


def _extract_grouped_linear_weights(lin: Any) -> list[torch.Tensor] | None:
    getter = getattr(lin, "_get_weight_tensors", None)
    if callable(getter):
        ws = getter()
        return list(ws) if ws is not None else None
    num_gemms = getattr(lin, "num_gemms", None)
    if isinstance(num_gemms, int) and num_gemms > 0:
        return [getattr(lin, f"weight{i}") for i in range(num_gemms)]
    return None


def _select_masked_bucket(n_valid: int, max_tokens: int) -> tuple[int, int] | None:
    """Select a pigeonhole-safe ``(max_m, expected_m)`` bucket with zero D2H sync.

    DeepGEMM SM90 ``m_grouped_bf16_gemm_nt_masked`` requires ``max_m >= 64`` and a
    multiple of 64 (smaller values such as 16 or 32 corrupt outputs). Because
    ``sum(counts) == n_valid <= max_m``, every individual expert count is
    mathematically guaranteed to satisfy ``count <= max_m`` without inspecting
    ``tokens_per_expert`` on the host.
    """
    if n_valid <= 0 or n_valid > max_tokens:
        return None
    for bucket in _MASKED_BUCKETS:
        if n_valid <= bucket:
            return bucket, _MASKED_EXPECTED_M[bucket]
    return None


def _get_triton_masked_ops() -> tuple[Callable[..., Any], Callable[..., Any]]:
    global _TRITON_MASKED_OPS
    if _TRITON_MASKED_OPS is not None:
        return _TRITON_MASKED_OPS

    import triton
    import triton.language as tl

    @triton.jit
    def _scatter_2d_to_3d_kernel(
        x_ptr,
        out_ptr,
        counts_ptr,
        offsets_ptr,
        masked_m_ptr,
        stride_x_m,
        stride_o_e,
        stride_o_m,
        LOCAL_E: tl.constexpr,
        REV: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_d = tl.program_id(1)
        cnt = tl.load(counts_ptr + pid_e).to(tl.int32)
        e_slot = (LOCAL_E - 1 - pid_e) if REV else pid_e
        if pid_d == 0:
            tl.store(masked_m_ptr + e_slot, cnt)
        if cnt <= 0:
            return
        off = tl.load(offsets_ptr + pid_e).to(tl.int32)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        base_o = e_slot.to(tl.int64) * stride_o_e
        for m in range(0, cnt):
            row_idx = (off + m).to(tl.int64)
            val = tl.load(x_ptr + row_idx * stride_x_m + offs_d, mask=mask)
            tl.store(
                out_ptr + base_o + m.to(tl.int64) * stride_o_m + offs_d,
                val,
                mask=mask,
            )

    @triton.jit
    def _gather_3d_to_2d_kernel(
        x3d_ptr,
        out_ptr,
        counts_ptr,
        offsets_ptr,
        stride_x_e,
        stride_x_m,
        stride_o_m,
        LOCAL_E: tl.constexpr,
        REV: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_d = tl.program_id(1)
        cnt = tl.load(counts_ptr + pid_e).to(tl.int32)
        if cnt <= 0:
            return
        e_slot = (LOCAL_E - 1 - pid_e) if REV else pid_e
        off = tl.load(offsets_ptr + pid_e).to(tl.int32)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        base_x = e_slot.to(tl.int64) * stride_x_e
        for m in range(0, cnt):
            val = tl.load(
                x3d_ptr + base_x + m.to(tl.int64) * stride_x_m + offs_d,
                mask=mask,
            )
            row_idx = (off + m).to(tl.int64)
            tl.store(out_ptr + row_idx * stride_o_m + offs_d, val, mask=mask)

    def _scatter_cuda(
        x: torch.Tensor,
        counts_gpu: torch.Tensor,
        offsets_gpu: torch.Tensor,
        out_3d: torch.Tensor,
        masked_m: torch.Tensor,
        *,
        rev: bool,
        n_valid: int,
    ) -> None:
        local_e, _, d = out_3d.shape
        block_d = 512
        grid = (local_e, triton.cdiv(d, block_d))
        _scatter_2d_to_3d_kernel[grid](
            x,
            out_3d,
            counts_gpu,
            offsets_gpu,
            masked_m,
            x.stride(0),
            out_3d.stride(0),
            out_3d.stride(1),
            LOCAL_E=local_e,
            REV=rev,
            D=d,
            BLOCK_D=block_d,
            num_warps=8,
        )

    def _gather_cuda(
        x_3d: torch.Tensor,
        counts_gpu: torch.Tensor,
        offsets_gpu: torch.Tensor,
        out_2d: torch.Tensor,
        *,
        rev: bool,
        n_valid: int,
    ) -> None:
        local_e, _, d = x_3d.shape
        block_d = 512
        grid = (local_e, triton.cdiv(d, block_d))
        _gather_3d_to_2d_kernel[grid](
            x_3d,
            out_2d,
            counts_gpu,
            offsets_gpu,
            x_3d.stride(0),
            x_3d.stride(1),
            out_2d.stride(0),
            LOCAL_E=local_e,
            REV=rev,
            D=d,
            BLOCK_D=block_d,
            num_warps=8,
        )

    _TRITON_MASKED_OPS = (_scatter_cuda, _gather_cuda)
    return _TRITON_MASKED_OPS


def _get_triton_direct_deepep_ops() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    global _TRITON_DIRECT_DEEPEP_OPS
    if _TRITON_DIRECT_DEEPEP_OPS is not None:
        return _TRITON_DIRECT_DEEPEP_OPS

    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _direct_meta_kernel(
        indices_ptr,
        probs_ptr,
        tok_slot_ptr,
        probs_3d_ptr,
        masked_m1_ptr,
        masked_m2_ptr,
        n_recv,
        stride_i0,
        stride_p0,
        stride_ts0,
        TOPK: tl.constexpr,
        TOPK_PAD: tl.constexpr,
        LOCAL_E: tl.constexpr,
        MAX_M: tl.constexpr,
        REV1: tl.constexpr,
        REV2: tl.constexpr,
    ):
        e = tl.program_id(0)
        e_slot1 = (LOCAL_E - 1 - e) if REV1 else e
        e_slot2 = (LOCAL_E - 1 - e) if REV2 else e
        k_offs = tl.arange(0, TOPK_PAD)
        k_mask = k_offs < TOPK
        slot = 0
        for r in range(0, n_recv):
            idx_vec = tl.load(indices_ptr + r * stride_i0 + k_offs, mask=k_mask, other=-1)
            match = idx_vec == e
            if tl.sum(match.to(tl.int32), axis=0) > 0:
                k_hit = tl.sum(tl.where(match, k_offs, 0), axis=0)
                p_val = tl.load(probs_ptr + r * stride_p0 + k_hit).to(tl.float32)
                tl.store(tok_slot_ptr + r * stride_ts0 + k_hit, slot)
                tl.store(probs_3d_ptr + e_slot1.to(tl.int64) * MAX_M + slot, p_val)
                slot += 1
        tl.store(masked_m1_ptr + e_slot1, slot)
        if REV2 != REV1:
            tl.store(masked_m2_ptr + e_slot2, slot)

    @triton.jit
    def _direct_scatter_kernel(
        recv_x_ptr,
        indices_ptr,
        tok_slot_ptr,
        x_3d_ptr,
        stride_rx0,
        stride_i0,
        stride_ts0,
        stride_x3_e,
        stride_x3_m,
        TOPK: tl.constexpr,
        LOCAL_E: tl.constexpr,
        REV1: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        bh = tl.program_id(1)
        cols = bh * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        val = tl.load(recv_x_ptr + r.to(tl.int64) * stride_rx0 + cols, mask=mask)
        for k in tl.static_range(0, TOPK):
            e = tl.load(indices_ptr + r * stride_i0 + k).to(tl.int32)
            if e >= 0:
                slot = tl.load(tok_slot_ptr + r * stride_ts0 + k).to(tl.int32)
                e_slot1 = (LOCAL_E - 1 - e) if REV1 else e
                tl.store(
                    x_3d_ptr + e_slot1.to(tl.int64) * stride_x3_e + slot.to(tl.int64) * stride_x3_m + cols,
                    val,
                    mask=mask,
                )

    @triton.jit
    def _swiglu_mul_probs_3d_kernel(
        out1_3d_ptr,
        probs_3d_ptr,
        masked_m1_ptr,
        act_3d_ptr,
        stride_o1_e,
        stride_o1_m,
        stride_a_e,
        stride_a_m,
        clamp_limit,
        LOCAL_E: tl.constexpr,
        MAX_M: tl.constexpr,
        REV1: tl.constexpr,
        REV2: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACT_MODE: tl.constexpr,
    ):
        e = tl.program_id(0)
        bd = tl.program_id(1)
        e_slot1 = (LOCAL_E - 1 - e) if REV1 else e
        e_slot2 = (LOCAL_E - 1 - e) if REV2 else e
        cnt = tl.load(masked_m1_ptr + e_slot1).to(tl.int32)
        if cnt <= 0:
            return
        cols = bd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D
        base_o1 = e_slot1.to(tl.int64) * stride_o1_e
        base_a = e_slot2.to(tl.int64) * stride_a_e
        base_p = e_slot1.to(tl.int64) * MAX_M
        for m in range(0, cnt):
            p = tl.load(probs_3d_ptr + base_p + m).to(tl.float32)
            row_o1 = base_o1 + m.to(tl.int64) * stride_o1_m
            x0 = tl.load(out1_3d_ptr + row_o1 + cols, mask=mask).to(tl.float32)
            x1 = tl.load(out1_3d_ptr + row_o1 + D + cols, mask=mask).to(tl.float32)
            if ACT_MODE == 0:
                # Bit-exact match to Megatron weighted_bias_swiglu_impl (nvFuser FP32 SwiGLU * p -> BF16).
                out = ((x0 / (1.0 + libdevice.exp(-x0))) * x1 * p).to(tl.bfloat16)
            elif ACT_MODE == 1:
                # Bit-exact match to (te.ops.SwiGLU()(fc1) * probs).to(bf16).
                sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-x0))
                act = ((x0 * sig) * x1).to(tl.bfloat16)
                out = (act.to(tl.float32) * p).to(tl.bfloat16)
            else:
                # ACT_MODE == 2: Bit-exact match to (glm5_next.ops.ClampedSwiGLU(limit)(fc1) * probs).to(bf16).
                g = tl.minimum(x0, clamp_limit)
                u = tl.minimum(tl.maximum(x1, -clamp_limit), clamp_limit)
                act = ((g / (1.0 + libdevice.exp(-g))) * u).to(tl.bfloat16)
                out = (act.to(tl.float32) * p).to(tl.bfloat16)
            tl.store(act_3d_ptr + base_a + m.to(tl.int64) * stride_a_m + cols, out, mask=mask)

    @triton.jit
    def _direct_unpermute_kernel(
        out2_3d_ptr,
        indices_ptr,
        tok_slot_ptr,
        out_recv_ptr,
        stride_o2_e,
        stride_o2_m,
        stride_i0,
        stride_ts0,
        stride_or0,
        TOPK: tl.constexpr,
        TOPK_PAD: tl.constexpr,
        LOCAL_E: tl.constexpr,
        REV2: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        bh = tl.program_id(1)
        cols = bh * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        k_offs = tl.arange(0, TOPK_PAD)
        k_mask = k_offs < TOPK
        e_vec = tl.load(indices_ptr + r * stride_i0 + k_offs, mask=k_mask, other=-1).to(tl.int32)
        s_vec = tl.load(tok_slot_ptr + r * stride_ts0 + k_offs, mask=k_mask, other=0).to(tl.int32)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        prev_e = LOCAL_E
        for _ in tl.static_range(0, TOPK):
            cand = tl.where(e_vec < prev_e, e_vec, -1)
            max_e = tl.max(cand, axis=0)
            if max_e >= 0:
                is_max = e_vec == max_e
                slot = tl.sum(tl.where(is_max, s_vec, 0), axis=0)
                e_slot2 = (LOCAL_E - 1 - max_e) if REV2 else max_e
                v = tl.load(
                    out2_3d_ptr + e_slot2.to(tl.int64) * stride_o2_e + slot.to(tl.int64) * stride_o2_m + cols,
                    mask=mask,
                ).to(tl.float32)
                acc += v
                prev_e = max_e
        tl.store(out_recv_ptr + r.to(tl.int64) * stride_or0 + cols, acc.to(tl.bfloat16), mask=mask)

    def _run_meta(
        indices: torch.Tensor,
        probs: torch.Tensor,
        tok_slot: torch.Tensor,
        probs_3d: torch.Tensor,
        masked_m1: torch.Tensor,
        masked_m2: torch.Tensor,
        *,
        local_e: int,
        max_m: int,
        rev1: bool,
        rev2: bool,
    ) -> None:
        n_recv, topk = int(indices.shape[0]), int(indices.shape[1])
        topk_pad = max(2, triton.next_power_of_2(topk))
        _direct_meta_kernel[(local_e,)](
            indices,
            probs,
            tok_slot,
            probs_3d,
            masked_m1,
            masked_m2,
            n_recv,
            indices.stride(0),
            probs.stride(0),
            tok_slot.stride(0),
            TOPK=topk,
            TOPK_PAD=topk_pad,
            LOCAL_E=local_e,
            MAX_M=max_m,
            REV1=rev1,
            REV2=rev2,
            num_warps=4,
        )

    def _run_scatter(
        recv_x: torch.Tensor,
        indices: torch.Tensor,
        tok_slot: torch.Tensor,
        x_3d: torch.Tensor,
        *,
        local_e: int,
        rev1: bool,
    ) -> None:
        n_recv, h = int(recv_x.shape[0]), int(recv_x.shape[1])
        topk = int(indices.shape[1])
        block_h = 512
        _direct_scatter_kernel[(n_recv, triton.cdiv(h, block_h))](
            recv_x,
            indices,
            tok_slot,
            x_3d,
            recv_x.stride(0),
            indices.stride(0),
            tok_slot.stride(0),
            x_3d.stride(0),
            x_3d.stride(1),
            TOPK=topk,
            LOCAL_E=local_e,
            REV1=rev1,
            H=h,
            BLOCK_H=block_h,
            num_warps=8,
        )

    def _run_swiglu_3d(
        out1_3d: torch.Tensor,
        probs_3d: torch.Tensor,
        masked_m1: torch.Tensor,
        act_3d: torch.Tensor,
        *,
        local_e: int,
        max_m: int,
        rev1: bool,
        rev2: bool,
        act_mode: int,
        clamp_limit: float = 0.0,
    ) -> None:
        d = int(act_3d.shape[2])
        block_d = 512
        _swiglu_mul_probs_3d_kernel[(local_e, triton.cdiv(d, block_d))](
            out1_3d,
            probs_3d,
            masked_m1,
            act_3d,
            out1_3d.stride(0),
            out1_3d.stride(1),
            act_3d.stride(0),
            act_3d.stride(1),
            float(clamp_limit),
            LOCAL_E=local_e,
            MAX_M=max_m,
            REV1=rev1,
            REV2=rev2,
            D=d,
            BLOCK_D=block_d,
            ACT_MODE=act_mode,
            num_warps=8,
        )

    def _run_unpermute(
        out2_3d: torch.Tensor,
        indices: torch.Tensor,
        tok_slot: torch.Tensor,
        out_recv: torch.Tensor,
        *,
        local_e: int,
        rev2: bool,
    ) -> None:
        n_recv, h = int(out_recv.shape[0]), int(out_recv.shape[1])
        topk = int(indices.shape[1])
        topk_pad = max(2, triton.next_power_of_2(topk))
        block_h = 512
        _direct_unpermute_kernel[(n_recv, triton.cdiv(h, block_h))](
            out2_3d,
            indices,
            tok_slot,
            out_recv,
            out2_3d.stride(0),
            out2_3d.stride(1),
            indices.stride(0),
            tok_slot.stride(0),
            out_recv.stride(0),
            TOPK=topk,
            TOPK_PAD=topk_pad,
            LOCAL_E=local_e,
            REV2=rev2,
            H=h,
            BLOCK_H=block_h,
            num_warps=8,
        )

    _TRITON_DIRECT_DEEPEP_OPS = (_run_meta, _run_scatter, _run_swiglu_3d, _run_unpermute)
    return _TRITON_DIRECT_DEEPEP_OPS


def _get_triton_direct_deepep_graph_ops() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    """Return CUDA-graph-capturable Triton kernels reading ``n_recv`` from a 1-element GPU tensor."""
    global _TRITON_DIRECT_DEEPEP_GRAPH_OPS
    if _TRITON_DIRECT_DEEPEP_GRAPH_OPS is not None:
        return _TRITON_DIRECT_DEEPEP_GRAPH_OPS

    import triton
    import triton.language as tl

    _, _, run_swiglu_3d, _ = _get_triton_direct_deepep_ops()

    @triton.jit
    def _direct_meta_graph_kernel(
        indices_ptr,
        probs_ptr,
        tok_slot_ptr,
        probs_3d_ptr,
        masked_m1_ptr,
        masked_m2_ptr,
        n_recv_ptr,
        stride_i0,
        stride_p0,
        stride_ts0,
        TOPK: tl.constexpr,
        TOPK_PAD: tl.constexpr,
        LOCAL_E: tl.constexpr,
        MAX_M: tl.constexpr,
        REV1: tl.constexpr,
        REV2: tl.constexpr,
    ):
        e = tl.program_id(0)
        n_recv = tl.load(n_recv_ptr).to(tl.int32)
        e_slot1 = (LOCAL_E - 1 - e) if REV1 else e
        e_slot2 = (LOCAL_E - 1 - e) if REV2 else e
        k_offs = tl.arange(0, TOPK_PAD)
        k_mask = k_offs < TOPK
        slot = 0
        for r in range(0, n_recv):
            idx_vec = tl.load(indices_ptr + r * stride_i0 + k_offs, mask=k_mask, other=-1)
            match = idx_vec == e
            if tl.sum(match.to(tl.int32), axis=0) > 0:
                k_hit = tl.sum(tl.where(match, k_offs, 0), axis=0)
                p_val = tl.load(probs_ptr + r * stride_p0 + k_hit).to(tl.float32)
                tl.store(tok_slot_ptr + r * stride_ts0 + k_hit, slot)
                tl.store(probs_3d_ptr + e_slot1.to(tl.int64) * MAX_M + slot, p_val)
                slot += 1
        tl.store(masked_m1_ptr + e_slot1, slot)
        if REV2 != REV1:
            tl.store(masked_m2_ptr + e_slot2, slot)

    @triton.jit
    def _direct_scatter_graph_kernel(
        recv_x_ptr,
        indices_ptr,
        tok_slot_ptr,
        x_3d_ptr,
        n_recv_ptr,
        stride_rx0,
        stride_i0,
        stride_ts0,
        stride_x3_e,
        stride_x3_m,
        TOPK: tl.constexpr,
        LOCAL_E: tl.constexpr,
        REV1: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        n_recv = tl.load(n_recv_ptr).to(tl.int32)
        if r >= n_recv:
            return
        bh = tl.program_id(1)
        cols = bh * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        val = tl.load(recv_x_ptr + r.to(tl.int64) * stride_rx0 + cols, mask=mask)
        for k in tl.static_range(0, TOPK):
            e = tl.load(indices_ptr + r * stride_i0 + k).to(tl.int32)
            if e >= 0:
                slot = tl.load(tok_slot_ptr + r * stride_ts0 + k).to(tl.int32)
                e_slot1 = (LOCAL_E - 1 - e) if REV1 else e
                tl.store(
                    x_3d_ptr + e_slot1.to(tl.int64) * stride_x3_e + slot.to(tl.int64) * stride_x3_m + cols,
                    val,
                    mask=mask,
                )

    @triton.jit
    def _direct_unpermute_graph_kernel(
        out2_3d_ptr,
        indices_ptr,
        tok_slot_ptr,
        out_recv_ptr,
        n_recv_ptr,
        stride_o2_e,
        stride_o2_m,
        stride_i0,
        stride_ts0,
        stride_or0,
        TOPK: tl.constexpr,
        TOPK_PAD: tl.constexpr,
        LOCAL_E: tl.constexpr,
        REV2: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        n_recv = tl.load(n_recv_ptr).to(tl.int32)
        if r >= n_recv:
            return
        bh = tl.program_id(1)
        cols = bh * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        k_offs = tl.arange(0, TOPK_PAD)
        k_mask = k_offs < TOPK
        e_vec = tl.load(indices_ptr + r * stride_i0 + k_offs, mask=k_mask, other=-1).to(tl.int32)
        s_vec = tl.load(tok_slot_ptr + r * stride_ts0 + k_offs, mask=k_mask, other=0).to(tl.int32)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        prev_e = LOCAL_E
        for _ in tl.static_range(0, TOPK):
            cand = tl.where(e_vec < prev_e, e_vec, -1)
            max_e = tl.max(cand, axis=0)
            if max_e >= 0:
                is_max = e_vec == max_e
                slot = tl.sum(tl.where(is_max, s_vec, 0), axis=0)
                e_slot2 = (LOCAL_E - 1 - max_e) if REV2 else max_e
                v = tl.load(
                    out2_3d_ptr + e_slot2.to(tl.int64) * stride_o2_e + slot.to(tl.int64) * stride_o2_m + cols,
                    mask=mask,
                ).to(tl.float32)
                acc += v
                prev_e = max_e
        tl.store(out_recv_ptr + r.to(tl.int64) * stride_or0 + cols, acc.to(tl.bfloat16), mask=mask)

    def _run_meta_graph(
        indices: torch.Tensor,
        probs: torch.Tensor,
        tok_slot: torch.Tensor,
        probs_3d: torch.Tensor,
        masked_m1: torch.Tensor,
        masked_m2: torch.Tensor,
        n_recv_gpu: torch.Tensor,
        *,
        local_e: int,
        max_m: int,
        rev1: bool,
        rev2: bool,
    ) -> None:
        topk = int(indices.shape[1])
        topk_pad = max(2, triton.next_power_of_2(topk))
        _direct_meta_graph_kernel[(local_e,)](
            indices,
            probs,
            tok_slot,
            probs_3d,
            masked_m1,
            masked_m2,
            n_recv_gpu,
            indices.stride(0),
            probs.stride(0),
            tok_slot.stride(0),
            TOPK=topk,
            TOPK_PAD=topk_pad,
            LOCAL_E=local_e,
            MAX_M=max_m,
            REV1=rev1,
            REV2=rev2,
            num_warps=4,
        )

    def _run_scatter_graph(
        recv_x: torch.Tensor,
        indices: torch.Tensor,
        tok_slot: torch.Tensor,
        x_3d: torch.Tensor,
        n_recv_gpu: torch.Tensor,
        *,
        local_e: int,
        max_m: int,
        rev1: bool,
    ) -> None:
        h = int(recv_x.shape[1])
        topk = int(indices.shape[1])
        block_h = 512
        _direct_scatter_graph_kernel[(max_m, triton.cdiv(h, block_h))](
            recv_x,
            indices,
            tok_slot,
            x_3d,
            n_recv_gpu,
            recv_x.stride(0),
            indices.stride(0),
            tok_slot.stride(0),
            x_3d.stride(0),
            x_3d.stride(1),
            TOPK=topk,
            LOCAL_E=local_e,
            REV1=rev1,
            H=h,
            BLOCK_H=block_h,
            num_warps=8,
        )

    def _run_unpermute_graph(
        out2_3d: torch.Tensor,
        indices: torch.Tensor,
        tok_slot: torch.Tensor,
        out_recv: torch.Tensor,
        n_recv_gpu: torch.Tensor,
        *,
        local_e: int,
        max_m: int,
        rev2: bool,
    ) -> None:
        h = int(out_recv.shape[1])
        topk = int(indices.shape[1])
        topk_pad = max(2, triton.next_power_of_2(topk))
        block_h = 512
        _direct_unpermute_graph_kernel[(max_m, triton.cdiv(h, block_h))](
            out2_3d,
            indices,
            tok_slot,
            out_recv,
            n_recv_gpu,
            out2_3d.stride(0),
            out2_3d.stride(1),
            indices.stride(0),
            tok_slot.stride(0),
            out_recv.stride(0),
            TOPK=topk,
            TOPK_PAD=topk_pad,
            LOCAL_E=local_e,
            REV2=rev2,
            H=h,
            BLOCK_H=block_h,
            num_warps=8,
        )

    _TRITON_DIRECT_DEEPEP_GRAPH_OPS = (
        _run_meta_graph,
        _run_scatter_graph,
        run_swiglu_3d,
        _run_unpermute_graph,
    )
    return _TRITON_DIRECT_DEEPEP_GRAPH_OPS


def _classify_direct_swiglu_mode(experts: Any, cfg: Any) -> tuple[int, float] | None:
    """Return ``(act_mode, clamp_limit)`` or ``None`` if unsupported.

    - ``(0, 0.0)``: unclamped fused weighted SwiGLU (``weighted_bias_swiglu_impl``).
    - ``(1, 0.0)``: unclamped ``transformer_engine.*.SwiGLU``.
    - ``(2, limit)``: ``glm5_next.ops.ClampedSwiGLU`` with finite positive ``limit``
      matching ``cfg.activation_func_clamp_value``.
    """
    if (
        getattr(cfg, "activation_func_fp8_input_store", False)
        or getattr(cfg, "activation_func_tanh_clamp_scale", None) is not None
        or getattr(cfg, "activation_func_tanh_clamp_scale_linear", None) is not None
    ):
        return None
    clamp_val = getattr(cfg, "activation_func_clamp_value", None)
    use_te_act = bool(getattr(cfg, "use_te_activation_func", False))
    if not use_te_act:
        if (
            clamp_val is None
            and bool(getattr(cfg, "bias_activation_fusion", False))
            and bool(getattr(cfg, "gated_linear_unit", False))
            and getattr(experts, "activation_func", None) == F.silu
        ):
            return (0, 0.0)
        return None
    act_fn = getattr(experts, "activation_func", None)
    if act_fn is None:
        return None
    act_cls = type(act_fn)
    mod_name = getattr(act_cls, "__module__", "")
    if clamp_val is None and act_cls.__name__ == "SwiGLU" and "transformer_engine" in mod_name:
        return (1, 0.0)
    if act_cls.__name__ == "ClampedSwiGLU" and "glm5_next" in mod_name:
        limit = getattr(act_fn, "limit", None)
        if (
            isinstance(limit, (int, float))
            and not isinstance(limit, bool)
            and limit > 0.0
            and math.isfinite(float(limit))
            and clamp_val is not None
            and float(clamp_val) == float(limit)
        ):
            return (2, float(limit))
    return None


def _scatter_2d_to_3d(
    x: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    out_3d: torch.Tensor,
    masked_m: torch.Tensor,
    *,
    rev: bool,
    n_valid: int,
) -> None:
    if x.is_cuda:
        scatter_cuda, _ = _get_triton_masked_ops()
        scatter_cuda(x, counts, offsets, out_3d, masked_m, rev=rev, n_valid=n_valid)
        return
    local_e = out_3d.shape[0]
    c_list = [int(v) for v in counts.tolist()]
    off = 0
    for e, cnt in enumerate(c_list):
        e_slot = (local_e - 1 - e) if rev else e
        masked_m[e_slot] = cnt
        if cnt > 0:
            out_3d[e_slot, :cnt].copy_(x[off : off + cnt])
        off += cnt


def _gather_3d_to_2d(
    x_3d: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    out_2d: torch.Tensor,
    *,
    rev: bool,
    n_valid: int,
) -> None:
    if x_3d.is_cuda:
        _, gather_cuda = _get_triton_masked_ops()
        gather_cuda(x_3d, counts, offsets, out_2d, rev=rev, n_valid=n_valid)
        return
    local_e = x_3d.shape[0]
    c_list = [int(v) for v in counts.tolist()]
    off = 0
    for e, cnt in enumerate(c_list):
        e_slot = (local_e - 1 - e) if rev else e
        if cnt > 0:
            out_2d[off : off + cnt].copy_(x_3d[e_slot, :cnt])
        off += cnt


def is_deepgemm_scope_active() -> bool:
    """Return True when the current call stack is inside an installed DeepGEMM expert forward."""
    return _ACTIVE_SCOPE.get() is not None


def get_active_deepgemm_controller(model: Any) -> "DeepGemmExpertController | None":
    """Return the active ``DeepGemmExpertController`` installed on ``model``, if any."""
    with _LOCK:
        ctrl = _MODEL_CONTROLLERS.get(model)
        if ctrl is not None and not ctrl.uninstalled:
            return ctrl
        return None


def _normalize_sizes(m_splits: Any, num_experts: int) -> list[int]:
    if m_splits is None:
        raise ValueError("DeepGEMM grouped GEMM requires explicit m_splits")
    if isinstance(m_splits, torch.Tensor):
        sizes = [int(x) for x in m_splits.tolist()]
    else:
        sizes = [int(x) for x in m_splits]
    if len(sizes) != num_experts:
        raise ValueError(f"m_splits length {len(sizes)} does not match weight count {num_experts}")
    for idx, s in enumerate(sizes):
        if s < 0 or (s % 128) != 0:
            raise ValueError(
                f"DeepGEMM contiguous grouped GEMM requires 128-multiple non-negative m_splits; "
                f"expert {idx} has m={s}"
            )
    return sizes


def prepare_grouped_weights(
    weights: Sequence[torch.Tensor],
    *,
    view_cache: "OrderedDict[tuple[Any, ...], tuple[torch.Tensor, bool, str]] | None" = None,
    max_cache_entries: int = 256,
) -> tuple[torch.Tensor, bool, str]:
    """Pack expert weights into ``(G, N, K)`` using zero-copy views when contiguous.

    Returns ``(packed_weight, reversed_order, kind)`` where ``kind`` is one of
    ``"view_fwd"``, ``"view_rev"``, or ``"copy"``.

    - Forward-contiguous weights (``off_i == off_0 + i * stride_e``) return a zero-copy
      ``as_strided`` view sharing storage with ``weights`` (``reversed_order=False``).
    - Reverse-contiguous weights (``off_i == off_0 - i * stride_e``, Megatron DDP layout)
      return a zero-copy ``as_strided`` view anchored at ``weights[-1]``
      (``reversed_order=True``).
    - Non-contiguous weights are stacked fresh via ``torch.stack`` and are NEVER cached,
      guaranteeing post-update weight mutations are never stale.
    """
    if not weights:
        raise ValueError("DeepGEMM grouped GEMM requires at least one expert weight tensor")
    w0 = weights[0]
    if w0.dtype != torch.bfloat16:
        raise ValueError(f"DeepGEMM BF16 grouped GEMM requires bfloat16 weights, got {w0.dtype}")
    if w0.ndim != 2:
        raise ValueError(f"DeepGEMM grouped GEMM requires 2D weights (N, K), got shape {tuple(w0.shape)}")
    if not w0.is_contiguous():
        raise ValueError("DeepGEMM grouped GEMM requires contiguous 2D expert weights")

    g = len(weights)
    expected_shape = w0.shape
    expected_device = w0.device
    stride_e = w0.numel()

    sig_parts: list[tuple[int, int]] = []
    for idx, w in enumerate(weights):
        if w.dtype != torch.bfloat16:
            raise ValueError(f"Expert weight {idx} has dtype {w.dtype}, expected bfloat16")
        if w.shape != expected_shape:
            raise ValueError(f"Expert weight {idx} has shape {tuple(w.shape)}, expected {tuple(expected_shape)}")
        if w.device != expected_device:
            raise ValueError(f"Expert weight {idx} is on {w.device}, expected {expected_device}")
        if not w.is_contiguous():
            raise ValueError(f"Expert weight {idx} is not contiguous")
        sig_parts.append((w.untyped_storage().data_ptr(), int(w.storage_offset())))

    cache_key = (expected_shape, w0.stride(), str(expected_device), tuple(sig_parts))
    if view_cache is not None:
        cached = view_cache.get(cache_key)
        if cached is not None:
            view_cache.move_to_end(cache_key)
            return cached

    base_ptr, off0 = sig_parts[0]
    is_fwd = all(ptr == base_ptr and off == off0 + i * stride_e for i, (ptr, off) in enumerate(sig_parts))
    if is_fwd:
        view = w0.detach().as_strided((g, *expected_shape), (stride_e, *w0.stride()))
        res = (view, False, "view_fwd")
        if view_cache is not None:
            view_cache[cache_key] = res
            while len(view_cache) > max_cache_entries:
                view_cache.popitem(last=False)
        return res

    is_rev = g >= 2 and all(ptr == base_ptr and off == off0 - i * stride_e for i, (ptr, off) in enumerate(sig_parts))
    if is_rev:
        w_last = weights[-1]
        view = w_last.detach().as_strided((g, *expected_shape), (stride_e, *w_last.stride()))
        res = (view, True, "view_rev")
        if view_cache is not None:
            view_cache[cache_key] = res
            while len(view_cache) > max_cache_entries:
                view_cache.popitem(last=False)
        return res

    # Non-contiguous weights: never cache stacked copy so optimizer updates are always visible.
    stacked = torch.stack([w.detach() for w in weights], dim=0)
    return stacked, False, "copy"


def prepare_grouped_inputs(
    xs: Sequence[torch.Tensor],
    sizes: Sequence[int],
    *,
    expected_k: int,
    expected_device: torch.device,
) -> tuple[torch.Tensor, str]:
    """Assemble ``(total_m, K)`` BF16 contiguous input matrix, using a zero-copy view when possible."""
    if len(xs) != len(sizes):
        raise ValueError(f"Input slice count {len(xs)} does not match m_splits length {len(sizes)}")

    nonempty: list[tuple[torch.Tensor, int]] = []
    for idx, (x, n) in enumerate(zip(xs, sizes, strict=True)):
        if x.dtype != torch.bfloat16:
            raise ValueError(f"Expert input {idx} has dtype {x.dtype}, expected bfloat16")
        if x.device != expected_device:
            raise ValueError(f"Expert input {idx} is on {x.device}, expected {expected_device}")
        if x.ndim != 2 or x.shape[1] != expected_k:
            raise ValueError(
                f"Expert input {idx} has shape {tuple(x.shape)}, expected ({n}, {expected_k})"
            )
        if x.shape[0] != n:
            raise ValueError(f"Expert input {idx} row count {x.shape[0]} != m_split {n}")
        if n > 0:
            nonempty.append((x, n))

    if not nonempty:
        return torch.empty((0, expected_k), dtype=torch.bfloat16, device=expected_device), "x_view"

    x0, n0 = nonempty[0]
    if len(nonempty) == 1 and x0.is_contiguous():
        return x0, "x_view"

    base_ptr = x0.untyped_storage().data_ptr()
    off = int(x0.storage_offset())
    contig = x0.is_contiguous()
    total = 0
    if contig:
        for x, n in nonempty:
            if (
                not x.is_contiguous()
                or x.untyped_storage().data_ptr() != base_ptr
                or int(x.storage_offset()) != off + total * expected_k
            ):
                contig = False
                break
            total += n
    if contig:
        return x0.as_strided((total, expected_k), x0.stride()), "x_view"

    return torch.cat([x for x, _ in nonempty], dim=0).contiguous(), "x_cat"


@dataclass
class _IdStagingSlot:
    cpu_buf: torch.Tensor | None = None
    gpu_buf: torch.Tensor | None = None
    ready_event: Any = None
    in_use: bool = False


class _StreamRing:
    def __init__(self, ring_size: int) -> None:
        self.slots = [_IdStagingSlot() for _ in range(ring_size)]
        self.cursor = 0

    def synchronize_all(self) -> None:
        for slot in self.slots:
            if slot.in_use and slot.ready_event is not None:
                slot.ready_event.synchronize()
            slot.in_use = False
            slot.cpu_buf = None
            slot.gpu_buf = None
            slot.ready_event = None


class ExpertIdBuilder:
    """Race-free, cross-stream-safe builder for 128-row DeepGEMM ``m_indices``.

    Each ``(device_index, cuda_stream_handle)`` owns an independent ring of ``ring_size``
    slots. Each slot holds its own pinned CPU buffer, GPU staging buffer, and CUDA event.
    Before reusing a slot (after ``ring_size`` launches on the same stream), the builder
    waits on the slot's event so neither the pinned CPU buffer (H2D DMA source) nor the
    GPU staging buffer (``repeat_interleave(128)`` input) can ever be overwritten while
    in flight. The returned ``ids`` tensor is a fresh GPU allocation owned exclusively by
    the caller.
    """

    def __init__(self, *, ring_size: int = 16, max_streams: int = 32, min_blocks: int = 1024) -> None:
        if ring_size < 1:
            raise ValueError(f"ring_size must be >= 1, got {ring_size}")
        if max_streams < 1:
            raise ValueError(f"max_streams must be >= 1, got {max_streams}")
        self.ring_size = int(ring_size)
        self.max_streams = int(max_streams)
        self.min_blocks = int(min_blocks)
        self._lock = threading.Lock()
        self._rings: "OrderedDict[tuple[int, int], _StreamRing]" = OrderedDict()

    def build(
        self,
        sizes: Sequence[int],
        total: int,
        num_experts: int,
        rev: bool,
        device: torch.device,
    ) -> torch.Tensor:
        if total < 0 or (total % 128) != 0:
            raise ValueError(f"total must be a non-negative multiple of 128, got {total}")
        if total == 0:
            return torch.empty((0,), dtype=torch.int32, device=device)
        nblk = total // 128
        blk_list = [
            ((num_experts - 1 - i) if rev else i)
            for i, n in enumerate(sizes)
            for _ in range(n // 128)
        ]
        if len(blk_list) != nblk:
            raise ValueError(f"Expanded block count {len(blk_list)} != total // 128 ({nblk})")

        if device.type != "cuda":
            return torch.tensor(blk_list, dtype=torch.int32, device=device).repeat_interleave(128)

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DeepGEMM ExpertIdBuilder cannot stage pinned host IDs during CUDA graph capture; "
                "MoE expert execution must stay outside captured graph segments"
            )

        stream = torch.cuda.current_stream(device)
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (int(dev_idx), int(stream.cuda_stream))

        with self._lock:
            ring = self._rings.get(key)
            if ring is None:
                ring = _StreamRing(self.ring_size)
                self._rings[key] = ring
                while len(self._rings) > self.max_streams:
                    _, evicted = self._rings.popitem(last=False)
                    evicted.synchronize_all()
            else:
                self._rings.move_to_end(key)

            slot = ring.slots[ring.cursor]
            ring.cursor = (ring.cursor + 1) % self.ring_size

            if slot.in_use and slot.ready_event is not None:
                slot.ready_event.synchronize()
                slot.in_use = False

            if slot.cpu_buf is None or slot.cpu_buf.numel() < nblk:
                cap = max(nblk, self.min_blocks)
                slot.cpu_buf = torch.empty(cap, dtype=torch.int32, pin_memory=True)
                slot.gpu_buf = torch.empty(cap, dtype=torch.int32, device=device)
            if slot.ready_event is None:
                slot.ready_event = torch.cuda.Event()

            cview = slot.cpu_buf[:nblk]
            cview.copy_(torch.tensor(blk_list, dtype=torch.int32))
            gview = slot.gpu_buf[:nblk]
            gview.copy_(cview, non_blocking=True)
            try:
                return gview.repeat_interleave(128)
            finally:
                # Even a failed output allocation can leave the H2D copy in flight.
                slot.ready_event.record(stream)
                slot.in_use = True

    def clear(self) -> None:
        """Synchronize all in-flight staging slots and release pinned/GPU buffers."""
        with self._lock:
            for ring in self._rings.values():
                ring.synchronize_all()
            self._rings.clear()


def _dispatch_grouped_gemm(*args, **kwargs):
    scope = _ACTIVE_SCOPE.get()
    if scope is None:
        orig = _ORIG_GENERAL_GROUPED_GEMM
        assert orig is not None
        return orig(*args, **kwargs)
    controller, phase = scope
    return controller._handle_grouped_gemm(phase, args, kwargs)


class DeepGemmExpertController:
    """Scoped controller routing one model's ``TEGroupedMLP`` forwards through DeepGEMM."""

    def __init__(
        self,
        model: Any,
        *,
        grouped_linear_module: Any = None,
        gemm_fn: Callable[..., Any] | None = None,
        masked_gemm_fn: Callable[..., Any] | None = None,
        weighted_swiglu_fn: Callable[..., Any] | None = None,
        masked_eval: bool | None = None,
        masked_max_tokens: int | None = None,
        direct_deepep: bool | None = None,
        direct_deepep_graph: bool | None = None,
        te_grouped_mlp_cls: type | None = None,
        ring_size: int = 16,
        jit_cache_dir: str | Path | None = None,
        jit_cache_mode: str | None = None,
        jit_isolated_root: str | Path | None = None,
        configure_jit_cache: bool | None = None,
    ) -> None:
        self.model = model
        self._gl = grouped_linear_module if grouped_linear_module is not None else _get_grouped_linear_module()
        should_configure_cache = (gemm_fn is None) if configure_jit_cache is None else bool(configure_jit_cache)
        self._jit_cache_info: dict[str, Any] | None = (
            configure_deepgemm_jit_cache(
                cache_dir=jit_cache_dir,
                cache_mode=jit_cache_mode,
                isolated_root=jit_isolated_root,
            )
            if should_configure_cache
            else None
        )
        self._gemm_fn = gemm_fn if gemm_fn is not None else _get_deep_gemm_fn()
        self._masked_gemm_fn = (
            masked_gemm_fn
            if masked_gemm_fn is not None
            else (_get_deep_gemm_masked_fn() if gemm_fn is None else None)
        )
        self._weighted_swiglu_fn = weighted_swiglu_fn
        self._masked_eval_enabled = (
            parse_bool_env(_MASKED_EVAL_ENV, True) if masked_eval is None else bool(masked_eval)
        )
        self._direct_deepep_enabled = (
            parse_bool_env(_DIRECT_DEEPEP_ENV, True) if direct_deepep is None else bool(direct_deepep)
        )
        self._direct_deepep_graph_enabled = (
            parse_bool_env(_DIRECT_DEEPEP_GRAPH_ENV, True)
            if direct_deepep_graph is None
            else bool(direct_deepep_graph)
        )
        raw_max_tok = (
            int(masked_max_tokens)
            if masked_max_tokens is not None
            else int(os.getenv(_MASKED_MAX_TOKENS_ENV, "256"))
        )
        self._masked_max_tokens = max(0, min(raw_max_tok, max(_MASKED_BUCKETS)))
        self._te_grouped_mlp_cls = te_grouped_mlp_cls if te_grouped_mlp_cls is not None else get_te_grouped_mlp_cls()
        self._id_builder = ExpertIdBuilder(ring_size=ring_size)
        self._weight_views: "OrderedDict[tuple[Any, ...], tuple[torch.Tensor, bool, str]]" = OrderedDict()
        self._fast_weight_views: dict[int, tuple[tuple[Any, ...], torch.device, tuple[torch.Tensor, bool, str]]] = {}
        self._masked_buffers: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
        self._direct_deepep_buffers: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._direct_deepep_graph_bufs: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
        self._direct_deepep_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self._direct_graph_pools: dict[str, Any] = {}
        self._direct_cap_streams: dict[str, Any] = {}
        self._wrapped_linears: list[tuple[Any, bool, Any]] = []
        self._attached_mlps: list[Any] = []
        self._target_mlp_ids: set[int] = set()
        self._counts: Counter[str] = Counter()
        self._num_layers = 0
        self._installed = False
        self._uninstalled = False

    @property
    def jit_cache_info(self) -> dict[str, Any] | None:
        return dict(self._jit_cache_info) if self._jit_cache_info is not None else None

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def uninstalled(self) -> bool:
        return self._uninstalled

    @property
    def id_builder(self) -> ExpertIdBuilder:
        return self._id_builder

    def snapshot_counts(self) -> dict[str, int]:
        return dict(self._counts)

    def reset_counts(self) -> None:
        self._counts.clear()

    def _validate_target_mlps(self) -> list[Any]:
        if self.model is None:
            raise ValueError("MOE_EXPERT_GEMM=deepgemm requires a Megatron model instance, got None")
        mlps = [m for m in self.model.modules() if isinstance(m, self._te_grouped_mlp_cls)]
        if not mlps:
            raise RuntimeError(
                f"MOE_EXPERT_GEMM=deepgemm requires at least one {self._te_grouped_mlp_cls.__name__} module, found 0. "
                "Switch to MOE_EXPERT_GEMM=te (or KL0_PRESET=compat) if this model has no TEGroupedMLP MoE layers."
            )
        for idx, mlp in enumerate(mlps):
            if getattr(mlp, "_with_fused_impl", False):
                raise RuntimeError(
                    f"TEGroupedMLP[{idx}] uses fused TE implementation (_with_fused_impl=True), "
                    "which is incompatible with DeepGEMM forward interception. "
                    "Switch to MOE_EXPERT_GEMM=te (or KL0_PRESET=compat)."
                )
            if getattr(mlp, "_use_grouped_tensor", False):
                raise RuntimeError(
                    f"TEGroupedMLP[{idx}] uses grouped tensor path (_use_grouped_tensor=True), "
                    "which is incompatible with DeepGEMM forward interception. "
                    "Switch to MOE_EXPERT_GEMM=te (or KL0_PRESET=compat)."
                )
            for attr in ("linear_fc1", "linear_fc2"):
                lin = getattr(mlp, attr, None)
                if lin is None or not callable(getattr(lin, "forward", None)):
                    raise RuntimeError(f"TEGroupedMLP[{idx}] is missing callable {attr}.forward")
                if getattr(lin, "fp8", False):
                    raise RuntimeError(
                        f"TEGroupedMLP[{idx}].{attr} has FP8 enabled; DeepGEMM adapter supports BF16 only. "
                        "Switch to MOE_EXPERT_GEMM=te (or KL0_PRESET=compat)."
                    )
        return mlps

    def install(self) -> "DeepGemmExpertController":
        global _ORIG_GENERAL_GROUPED_GEMM, _PATCHED_GL_MODULE
        if self._installed:
            raise RuntimeError("DeepGemmExpertController is already installed")
        if self._uninstalled:
            raise RuntimeError("Cannot reuse an uninstalled DeepGemmExpertController; create a new instance")

        if not hasattr(self._gl, "general_grouped_gemm") or not callable(self._gl.general_grouped_gemm):
            raise RuntimeError("transformer_engine grouped_linear.general_grouped_gemm is unavailable")

        mlps = self._validate_target_mlps()

        with _LOCK:
            existing = _MODEL_CONTROLLERS.get(self.model)
            if existing is not None and not existing.uninstalled:
                raise RuntimeError("DeepGEMM experts are already installed on this model")
            if _ACTIVE_CONTROLLERS and _PATCHED_GL_MODULE is not self._gl:
                raise RuntimeError("Conflicting grouped_linear module already patched by another controller")

            shim_installed_by_us = False
            try:
                if not _ACTIVE_CONTROLLERS:
                    _ORIG_GENERAL_GROUPED_GEMM = self._gl.general_grouped_gemm
                    _PATCHED_GL_MODULE = self._gl
                    self._gl.general_grouped_gemm = _dispatch_grouped_gemm
                    shim_installed_by_us = True

                for mlp in mlps:
                    setattr(mlp, "_megatron_kl0_deepgemm_ctrl", self)
                    self._attached_mlps.append(mlp)
                    self._target_mlp_ids.add(id(mlp))
                    for attr in ("linear_fc1", "linear_fc2"):
                        lin = getattr(mlp, attr)
                        has_own = "forward" in lin.__dict__
                        prev_own = lin.__dict__.get("forward")
                        orig_forward = lin.forward
                        self._wrapped_linears.append((lin, has_own, prev_own))

                        def _scoped_forward(*f_args, _orig=orig_forward, _mlp=mlp, _ctrl=self, **f_kwargs):
                            phase = "train" if getattr(_mlp, "training", False) else "eval"
                            token = _ACTIVE_SCOPE.set((_ctrl, phase))
                            try:
                                return _orig(*f_args, **f_kwargs)
                            finally:
                                _ACTIVE_SCOPE.reset(token)

                        lin.forward = _scoped_forward

                _ACTIVE_CONTROLLERS.add(self)
                _MODEL_CONTROLLERS[self.model] = self
                self._num_layers = len(mlps)
                self._installed = True
                return self
            except Exception:
                self._restore_wrapped_linears()
                if shim_installed_by_us and _ORIG_GENERAL_GROUPED_GEMM is not None:
                    self._gl.general_grouped_gemm = _ORIG_GENERAL_GROUPED_GEMM
                    _ORIG_GENERAL_GROUPED_GEMM = None
                    _PATCHED_GL_MODULE = None
                raise

    def _restore_wrapped_linears(self) -> None:
        while self._attached_mlps:
            mlp = self._attached_mlps.pop()
            if getattr(mlp, "_megatron_kl0_deepgemm_ctrl", None) is self:
                delattr(mlp, "_megatron_kl0_deepgemm_ctrl")
        self._target_mlp_ids.clear()
        while self._wrapped_linears:
            lin, has_own, prev_own = self._wrapped_linears.pop()
            if has_own:
                lin.forward = prev_own
            else:
                if "forward" in lin.__dict__:
                    delattr(lin, "forward")

    def uninstall(self) -> None:
        global _ORIG_GENERAL_GROUPED_GEMM, _PATCHED_GL_MODULE
        with _LOCK:
            if not self._installed or self._uninstalled:
                return
            self._restore_wrapped_linears()
            self._weight_views.clear()
            self._fast_weight_views.clear()
            self._masked_buffers.clear()
            self._direct_deepep_buffers.clear()
            self._direct_deepep_graph_bufs.clear()
            self._direct_deepep_graphs.clear()
            self._direct_graph_pools.clear()
            self._direct_cap_streams.clear()
            self._id_builder.clear()
            _ACTIVE_CONTROLLERS.discard(self)
            if _MODEL_CONTROLLERS.get(self.model) is self:
                del _MODEL_CONTROLLERS[self.model]
            if not _ACTIVE_CONTROLLERS and _ORIG_GENERAL_GROUPED_GEMM is not None and _PATCHED_GL_MODULE is not None:
                _PATCHED_GL_MODULE.general_grouped_gemm = _ORIG_GENERAL_GROUPED_GEMM
                _ORIG_GENERAL_GROUPED_GEMM = None
                _PATCHED_GL_MODULE = None
            self._uninstalled = True

    def _prepare_linear_weights_fast(self, lin: Any) -> tuple[torch.Tensor, bool, str] | None:
        ws = _extract_grouped_linear_weights(lin)
        if not ws:
            return None
        w0 = ws[0]
        dev = w0.device
        sig = tuple(w.data_ptr() for w in ws) + (w0.shape, w0.stride(), w0.dtype)
        lin_id = id(lin)
        cached = self._fast_weight_views.get(lin_id)
        if cached is not None and cached[0] == sig and cached[1] == dev:
            return cached[2]
        res = prepare_grouped_weights(ws, view_cache=self._weight_views)
        if res[2] != "copy":
            self._fast_weight_views[lin_id] = (sig, dev, res)
        else:
            self._fast_weight_views.pop(lin_id, None)
        return res

    def _get_direct_deepep_buffers(
        self,
        device: torch.device,
        local_e: int,
        max_m: int,
        n_recv: int,
        topk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
        key = (str(device), stream, local_e, max_m, topk)
        bufs = self._direct_deepep_buffers.get(key)
        if bufs is None or bufs[0].shape[0] < n_recv:
            cap_recv = max(n_recv, 256)
            bufs = (
                torch.empty((cap_recv, topk), dtype=torch.int32, device=device),
                torch.empty((local_e, max_m), dtype=torch.float32, device=device),
            )
            self._direct_deepep_buffers[key] = bufs
        return bufs

    def _get_direct_deepep_graph_buffers(
        self,
        device: torch.device,
        stream_handle: int,
        local_e: int,
        max_m: int,
        h_in: int,
        h_out: int,
        topk: int,
        idx_dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        key = (str(device), stream_handle, local_e, max_m, h_in, h_out, topk, idx_dtype)
        gbuf = self._direct_deepep_graph_bufs.get(key)
        if gbuf is None:
            gbuf = {
                "recv_x": torch.zeros((max_m, h_in), dtype=torch.bfloat16, device=device),
                "indices": torch.full((max_m, topk), -1, dtype=idx_dtype, device=device),
                "probs": torch.zeros((max_m, topk), dtype=torch.float32, device=device),
                "out_recv": torch.zeros((max_m, h_out), dtype=torch.bfloat16, device=device),
                "n_recv": torch.zeros((1,), dtype=torch.int32, device=device),
            }
            self._direct_deepep_graph_bufs[key] = gbuf
        return gbuf

    def _run_direct_deepep_graphed(
        self,
        mlp: Any,
        recv_c: torch.Tensor,
        idx_c: torch.Tensor,
        probs_c: torch.Tensor,
        n_recv: int,
        *,
        dev: torch.device,
        local_e: int,
        max_m: int,
        expected_m: int,
        h_in: int,
        fc1_out: int,
        fc2_in: int,
        h_out: int,
        topk: int,
        w1_packed: torch.Tensor,
        w2_packed: torch.Tensor,
        rev1: bool,
        rev2: bool,
        act_mode: int,
        clamp_limit: float,
        allow_alias_output: bool,
    ) -> torch.Tensor:
        cur_stream = torch.cuda.current_stream(dev)
        stream_handle = int(cur_stream.cuda_stream)
        gbuf = self._get_direct_deepep_graph_buffers(
            dev, stream_handle, local_e, max_m, h_in, h_out, topk, idx_c.dtype
        )
        gbuf["recv_x"][:n_recv].copy_(recv_c)
        gbuf["indices"][:n_recv].copy_(idx_c)
        gbuf["probs"][:n_recv].copy_(probs_c)
        gbuf["n_recv"].fill_(n_recv)

        gkey = (
            id(mlp),
            str(dev),
            stream_handle,
            local_e,
            max_m,
            expected_m,
            topk,
            idx_c.dtype,
            w1_packed.data_ptr(),
            w2_packed.data_ptr(),
            rev1,
            rev2,
            act_mode,
            clamp_limit,
        )
        graph = self._direct_deepep_graphs.get(gkey)
        if graph is None:
            # Evict any superseded weight-pointer graph for this exact (mlp, device, stream, max_m) slot.
            stale = [
                k for k in self._direct_deepep_graphs
                if k[0] == id(mlp) and k[1] == str(dev) and k[2] == stream_handle and k[4] == max_m
            ]
            for k in stale:
                del self._direct_deepep_graphs[k]

            x_3d, out1_3d, act_3d, out2_3d, masked_m1, masked_m2, _ = self._get_masked_buffers(
                dev, local_e, max_m, h_in, fc1_out, fc2_in, h_out
            )
            m2_buf = masked_m1 if rev1 == rev2 else masked_m2
            tok_slot, probs_3d = self._get_direct_deepep_buffers(dev, local_e, max_m, max_m, topk)
            run_meta_g, run_scatter_g, run_swiglu_3d, run_unpermute_g = _get_triton_direct_deepep_graph_ops()
            recv_buf = gbuf["recv_x"]
            idx_buf = gbuf["indices"]
            probs_buf = gbuf["probs"]
            out_buf = gbuf["out_recv"]
            n_recv_buf = gbuf["n_recv"]
            masked_gemm = self._masked_gemm_fn

            def _direct_graph_body():
                run_meta_g(
                    idx_buf,
                    probs_buf,
                    tok_slot,
                    probs_3d,
                    masked_m1,
                    m2_buf,
                    n_recv_buf,
                    local_e=local_e,
                    max_m=max_m,
                    rev1=rev1,
                    rev2=rev2,
                )
                run_scatter_g(
                    recv_buf,
                    idx_buf,
                    tok_slot,
                    x_3d,
                    n_recv_buf,
                    local_e=local_e,
                    max_m=max_m,
                    rev1=rev1,
                )
                masked_gemm(x_3d, w1_packed, out1_3d, masked_m1, expected_m)
                run_swiglu_3d(
                    out1_3d,
                    probs_3d,
                    masked_m1,
                    act_3d,
                    local_e=local_e,
                    max_m=max_m,
                    rev1=rev1,
                    rev2=rev2,
                    act_mode=act_mode,
                    clamp_limit=clamp_limit,
                )
                masked_gemm(act_3d, w2_packed, out2_3d, m2_buf, expected_m)
                run_unpermute_g(
                    out2_3d,
                    idx_buf,
                    tok_slot,
                    out_buf,
                    n_recv_buf,
                    local_e=local_e,
                    max_m=max_m,
                    rev2=rev2,
                )

            dev_key = str(dev)
            pool = self._direct_graph_pools.get(dev_key)
            if pool is None:
                pool = torch.cuda.graph_pool_handle()
                self._direct_graph_pools[dev_key] = pool
            cap_stream = self._direct_cap_streams.get(dev_key)
            if cap_stream is None:
                cap_stream = torch.cuda.Stream(device=dev)
                self._direct_cap_streams[dev_key] = cap_stream

            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                _direct_graph_body()
                _direct_graph_body()
            cur_stream.wait_stream(cap_stream)
            torch.cuda.synchronize(dev)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=cap_stream):
                _direct_graph_body()
            torch.cuda.synchronize(dev)
            self._direct_deepep_graphs[gkey] = graph

        graph.replay()
        self._counts["eval.deepgemm_direct_deepep_graph"] += 1
        out_view = gbuf["out_recv"][:n_recv]
        return out_view if allow_alias_output else out_view.clone()

    def try_run_direct_deepep_masked_eval_direct(
        self,
        mlp: Any,
        recv_x: torch.Tensor,
        indices: Any,
        probs: Any,
        tokens_per_expert: Any,
        *,
        allow_alias_output: bool = False,
    ) -> torch.Tensor | None:
        """Fast entry point accepting DeepEP dispatch outputs directly (avoiding host tensor wrapping)."""
        row_stats_val = os.environ.get("ROW_STATS")
        if (
            not self._direct_deepep_enabled
            or not self._masked_eval_enabled
            or self._uninstalled
            or self._masked_gemm_fn is None
            or getattr(mlp, "training", False)
            or torch.is_grad_enabled()
            or (row_stats_val is not None and parse_bool_env("ROW_STATS", False))
        ):
            return None

        experts = getattr(mlp, "experts", None)
        if (
            experts is None
            or id(experts) not in self._target_mlp_ids
            or getattr(experts, "training", False)
            or getattr(experts, "_with_fused_impl", False)
            or getattr(experts, "_use_grouped_tensor", False)
            or getattr(experts, "offload_expert_fc1", False)
            or getattr(experts, "offload_moe_act", False)
        ):
            return None

        if (
            not isinstance(recv_x, torch.Tensor)
            or recv_x.dtype != torch.bfloat16
            or recv_x.ndim != 2
        ):
            return None

        td = getattr(mlp, "token_dispatcher", None)
        cm = getattr(td, "_comm_manager", None) if td is not None else None
        if cm is None or type(cm).__name__ != "_DeepepManager":
            return None
        if not getattr(cm, "permute_fusion", False):
            return None
        cm_cfg = getattr(cm, "config", None)
        if cm_cfg is not None and getattr(cm_cfg, "moe_router_padding_for_quantization", False):
            return None
        if getattr(cm, "router_dtype", None) == "fp64":
            return None

        if (
            not isinstance(indices, torch.Tensor)
            or not isinstance(probs, torch.Tensor)
            or tokens_per_expert is None
            or indices.ndim != 2
            or probs.shape != indices.shape
            or probs.dtype != torch.float32
            or indices.device != recv_x.device
            or probs.device != recv_x.device
        ):
            return None

        n_recv = int(recv_x.shape[0])
        if int(indices.shape[0]) != n_recv:
            return None
        topk = int(indices.shape[1])
        if topk <= 0 or topk > 16:
            return None

        cfg = getattr(experts, "config", None)
        if cfg is None:
            return None
        if (
            getattr(cfg, "fp8", False)
            or getattr(cfg, "fp4", False)
            or getattr(cfg, "moe_apply_probs_on_input", False)
            or getattr(cfg, "moe_mlp_glu_interleave_size", None) is not None
        ):
            return None

        act_spec = _classify_direct_swiglu_mode(experts, cfg)
        if act_spec is None:
            return None
        act_mode, clamp_limit = act_spec

        lin1 = getattr(experts, "linear_fc1", None)
        lin2 = getattr(experts, "linear_fc2", None)
        if lin1 is None or lin2 is None:
            return None
        for lin in (lin1, lin2):
            if (
                getattr(lin, "apply_bias", False)
                or getattr(lin, "fp8", False)
                or getattr(lin, "sequence_parallel", False)
            ):
                return None

        if isinstance(tokens_per_expert, torch.Tensor):
            if tokens_per_expert.is_cuda:
                # Avoid a surprise D2H sync if a custom/test manager placed counts on CUDA.
                return None
            n_valid = int(tokens_per_expert.sum().item())
        else:
            n_valid = int(sum(tokens_per_expert))

        dev = recv_x.device
        if n_recv == 0 or n_valid == 0:
            w2_res = self._prepare_linear_weights_fast(lin2)
            if w2_res is None:
                return None
            h_out = int(w2_res[0].shape[1])
            self._counts["eval.deepgemm_empty"] += 2
            self._counts["eval.deepgemm_masked_empty"] += 1
            self._counts["eval.deepgemm_direct_deepep"] += 1
            if n_recv == 0:
                return torch.empty((0, h_out), dtype=torch.bfloat16, device=dev)
            return torch.zeros((n_recv, h_out), dtype=torch.bfloat16, device=dev)

        bucket_cfg = _select_masked_bucket(n_valid, self._masked_max_tokens)
        if bucket_cfg is None:
            return None
        max_m, expected_m = bucket_cfg

        w1_res = self._prepare_linear_weights_fast(lin1)
        w2_res = self._prepare_linear_weights_fast(lin2)
        if w1_res is None or w2_res is None:
            return None
        w1_packed, rev1, w1_kind = w1_res
        w2_packed, rev2, w2_kind = w2_res
        local_e, fc1_out, h_in = w1_packed.shape
        local_e2, h_out, fc2_in = w2_packed.shape
        if local_e2 != local_e or int(recv_x.shape[1]) != h_in or fc1_out != 2 * fc2_in:
            return None
        if w1_packed.device != dev or w2_packed.device != dev:
            return None
        if len(tokens_per_expert) != local_e:
            return None

        recv_c = recv_x if recv_x.is_contiguous() else recv_x.contiguous()
        idx_c = indices if indices.is_contiguous() else indices.contiguous()
        probs_c = probs if probs.is_contiguous() else probs.contiguous()

        use_graph = (
            dev.type == "cuda"
            and self._direct_deepep_graph_enabled
            and w1_kind != "copy"
            and w2_kind != "copy"
            and 0 < n_recv <= max_m
            and not torch.cuda.is_current_stream_capturing()
        )
        if use_graph:
            out_recv = self._run_direct_deepep_graphed(
                mlp,
                recv_c,
                idx_c,
                probs_c,
                n_recv,
                dev=dev,
                local_e=local_e,
                max_m=max_m,
                expected_m=expected_m,
                h_in=h_in,
                fc1_out=fc1_out,
                fc2_in=fc2_in,
                h_out=h_out,
                topk=topk,
                w1_packed=w1_packed,
                w2_packed=w2_packed,
                rev1=rev1,
                rev2=rev2,
                act_mode=act_mode,
                clamp_limit=clamp_limit,
                allow_alias_output=allow_alias_output,
            )
        else:
            x_3d, out1_3d, act_3d, out2_3d, masked_m1, masked_m2, _ = self._get_masked_buffers(
                dev, local_e, max_m, h_in, fc1_out, fc2_in, h_out
            )
            m2_buf = masked_m1 if rev1 == rev2 else masked_m2
            out_recv = torch.empty((n_recv, h_out), dtype=torch.bfloat16, device=dev)

            if dev.type == "cuda":
                tok_slot, probs_3d = self._get_direct_deepep_buffers(dev, local_e, max_m, n_recv, topk)
                run_meta, run_scatter, run_swiglu_3d, run_unpermute = _get_triton_direct_deepep_ops()
                run_meta(
                    idx_c,
                    probs_c,
                    tok_slot,
                    probs_3d,
                    masked_m1,
                    m2_buf,
                    local_e=local_e,
                    max_m=max_m,
                    rev1=rev1,
                    rev2=rev2,
                )
                run_scatter(recv_c, idx_c, tok_slot, x_3d, local_e=local_e, rev1=rev1)
                self._masked_gemm_fn(x_3d, w1_packed, out1_3d, masked_m1, expected_m)
                run_swiglu_3d(
                    out1_3d,
                    probs_3d,
                    masked_m1,
                    act_3d,
                    local_e=local_e,
                    max_m=max_m,
                    rev1=rev1,
                    rev2=rev2,
                    act_mode=act_mode,
                    clamp_limit=clamp_limit,
                )
                self._masked_gemm_fn(act_3d, w2_packed, out2_3d, m2_buf, expected_m)
                run_unpermute(out2_3d, idx_c, tok_slot, out_recv, local_e=local_e, rev2=rev2)
            else:
                # Pure-PyTorch CPU reference matching TE moe_unpermute descending-expert FP32 accumulation.
                idx_list = idx_c.tolist()
                probs_list = probs_c.tolist()
                tok_slot_cpu = [[-1] * topk for _ in range(n_recv)]
                probs_3d_cpu = torch.zeros((local_e, max_m), dtype=torch.float32, device=dev)
                masked_m1.zero_()
                if rev1 != rev2:
                    masked_m2.zero_()
                for e in range(local_e):
                    es1 = (local_e - 1 - e) if rev1 else e
                    es2 = (local_e - 1 - e) if rev2 else e
                    slot = 0
                    for r in range(n_recv):
                        row_idx = idx_list[r]
                        for k in range(topk):
                            if row_idx[k] == e:
                                tok_slot_cpu[r][k] = slot
                                probs_3d_cpu[es1, slot] = probs_list[r][k]
                                x_3d[es1, slot].copy_(recv_c[r])
                                slot += 1
                                break
                    masked_m1[es1] = slot
                    if rev1 != rev2:
                        masked_m2[es2] = slot
                self._masked_gemm_fn(x_3d, w1_packed, out1_3d, masked_m1, expected_m)
                for e in range(local_e):
                    es1 = (local_e - 1 - e) if rev1 else e
                    es2 = (local_e - 1 - e) if rev2 else e
                    cnt = int(masked_m1[es1].item())
                    if cnt > 0:
                        fc1_e = out1_3d[es1, :cnt].float()
                        x0, x1 = fc1_e[:, :fc2_in], fc1_e[:, fc2_in:]
                        p_e = probs_3d_cpu[es1, :cnt].unsqueeze(-1)
                        if act_mode == 0:
                            act_e = (F.silu(x0) * x1 * p_e).to(torch.bfloat16)
                        elif act_mode == 1:
                            act_e = ((F.silu(x0) * x1).to(torch.bfloat16).float() * p_e).to(torch.bfloat16)
                        else:
                            g_c = x0.clamp(max=clamp_limit)
                            u_c = x1.clamp(-clamp_limit, clamp_limit)
                            act_e = ((F.silu(g_c) * u_c).to(torch.bfloat16).float() * p_e).to(torch.bfloat16)
                        act_3d[es2, :cnt].copy_(act_e)
                self._masked_gemm_fn(act_3d, w2_packed, out2_3d, m2_buf, expected_m)
                for r in range(n_recv):
                    pairs = sorted(
                        (
                            (e_id, tok_slot_cpu[r][k])
                            for k, e_id in enumerate(idx_list[r])
                            if e_id >= 0
                        ),
                        reverse=True,
                    )
                    acc = torch.zeros((h_out,), dtype=torch.float32, device=dev)
                    for e_id, slot in pairs:
                        es2 = (local_e - 1 - e_id) if rev2 else e_id
                        acc = acc + out2_3d[es2, slot].float()
                    out_recv[r].copy_(acc.to(torch.bfloat16))

        self._counts["eval.deepgemm_forward"] += 2
        self._counts["eval.deepgemm_masked_forward"] += 2
        self._counts["eval.deepgemm_direct_deepep"] += 1
        self._counts[f"eval.deepgemm_masked_bucket_{max_m}"] += 1
        self._counts["eval.deepgemm_masked_valid_tokens"] += n_valid
        self._counts[w1_kind] += 1
        self._counts[w2_kind] += 1
        return out_recv

    def try_run_direct_deepep_masked_eval(
        self,
        mlp: Any,
        recv_x: torch.Tensor,
    ) -> torch.Tensor | None:
        """Run small-batch eval directly from DeepEP dispatch output to combine input.

        Bypasses ``fused_indices_to_multihot`` + ``fused_permute`` + 4x 2D<->3D
        scatter/gather + ``fused_unpermute`` by scattering ``recv_x`` directly into the
        3D masked DeepGEMM buffers, applying bit-exact 3D SwiGLU*probs, and unpermuting
        from 3D directly back to ``[N_recv, H]`` in descending-expert FP32 accumulation
        order. Returns ``None`` whenever any precondition is not met so the caller runs
        the standard ``routed_experts_compute`` path with zero silent numeric change.
        """
        td = getattr(mlp, "token_dispatcher", None)
        cm = getattr(td, "_comm_manager", None) if td is not None else None
        if cm is None:
            return None
        return self.try_run_direct_deepep_masked_eval_direct(
            mlp,
            recv_x,
            getattr(cm, "dispatched_indices", None),
            getattr(cm, "dispatched_probs", None),
            getattr(cm, "tokens_per_expert", None),
            allow_alias_output=False,
        )

    def _get_masked_buffers(
        self,
        device: torch.device,
        local_e: int,
        max_m: int,
        h_in: int,
        fc1_out: int,
        fc2_in: int,
        h_out: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # A later decode on another stream can start before FC2 and gather
        # have finished reading the previous batch's scratch tensors.
        stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
        key = (str(device), stream, local_e, max_m, h_in, fc1_out, fc2_in, h_out)
        bufs = self._masked_buffers.get(key)
        if bufs is None:
            # Allocate once with zeros so unused rows never contain NaN/Inf; no per-step zeroing needed.
            bufs = (
                torch.zeros((local_e, max_m, h_in), dtype=torch.bfloat16, device=device),
                torch.zeros((local_e, max_m, fc1_out), dtype=torch.bfloat16, device=device),
                torch.zeros((local_e, max_m, fc2_in), dtype=torch.bfloat16, device=device),
                torch.zeros((local_e, max_m, h_out), dtype=torch.bfloat16, device=device),
                torch.zeros((local_e,), dtype=torch.int32, device=device),
                torch.zeros((local_e,), dtype=torch.int32, device=device),
                torch.empty((max_m, fc1_out), dtype=torch.bfloat16, device=device),
            )
            self._masked_buffers[key] = bufs
        return bufs

    def try_run_masked_eval_mlp(
        self,
        mlp: Any,
        x: torch.Tensor,
        tokens_per_expert: Any,
        permuted_probs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Run small-batch eval TEGroupedMLP via Masked DeepGEMM with zero CPU sync.

        Returns ``None`` when preconditions are not met (e.g. prefill ``N_valid > 256``,
        training/grad enabled, FP8, bias, or disabled via ``MEGATRON_KL0_DEEPGEMM_MASKED_EVAL=0``),
        letting the caller fall through to the contiguous 128-row DeepGEMM path.
        """
        if (
            not self._masked_eval_enabled
            or self._uninstalled
            or self._masked_gemm_fn is None
            or id(mlp) not in self._target_mlp_ids
            or getattr(mlp, "training", False)
            or torch.is_grad_enabled()
        ):
            return None

        if (
            not isinstance(x, torch.Tensor)
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or permuted_probs is None
            or not isinstance(permuted_probs, torch.Tensor)
            or x.device != permuted_probs.device
        ):
            return None

        if (
            getattr(mlp, "_with_fused_impl", False)
            or getattr(mlp, "_use_grouped_tensor", False)
            or getattr(mlp, "offload_expert_fc1", False)
            or getattr(mlp, "offload_moe_act", False)
        ):
            return None

        cfg = getattr(mlp, "config", None)
        if cfg is None:
            return None
        if (
            getattr(cfg, "fp8", False)
            or getattr(cfg, "fp4", False)
            or getattr(cfg, "moe_apply_probs_on_input", False)
            or getattr(cfg, "moe_mlp_glu_interleave_size", None) is not None
        ):
            return None

        use_te_act = bool(getattr(cfg, "use_te_activation_func", False))
        use_fused_swiglu = (
            not use_te_act
            and bool(getattr(cfg, "bias_activation_fusion", False))
            and bool(getattr(cfg, "gated_linear_unit", False))
            and getattr(mlp, "activation_func", None) == F.silu
        )
        if use_te_act:
            act_fn = getattr(mlp, "activation_func", None)
            if not callable(act_fn) or getattr(act_fn, "__name__", None) == "situlu":
                return None
        elif not use_fused_swiglu:
            return None

        lin1 = getattr(mlp, "linear_fc1", None)
        lin2 = getattr(mlp, "linear_fc2", None)
        if lin1 is None or lin2 is None:
            return None
        for lin in (lin1, lin2):
            if (
                getattr(lin, "apply_bias", False)
                or getattr(lin, "fp8", False)
                or getattr(lin, "sequence_parallel", False)
            ):
                return None

        n_valid = int(x.shape[0])
        if n_valid == 0:
            w2_list = _extract_grouped_linear_weights(lin2)
            if not w2_list:
                return None
            h_out = int(w2_list[0].shape[0])
            self._counts["eval.deepgemm_empty"] += 2
            self._counts["eval.deepgemm_masked_empty"] += 1
            return torch.empty((0, h_out), dtype=torch.bfloat16, device=x.device)

        bucket_cfg = _select_masked_bucket(n_valid, self._masked_max_tokens)
        if bucket_cfg is None:
            return None
        max_m, expected_m = bucket_cfg

        w1_res = self._prepare_linear_weights_fast(lin1)
        w2_res = self._prepare_linear_weights_fast(lin2)
        if w1_res is None or w2_res is None:
            return None
        w1_packed, rev1, w1_kind = w1_res
        w2_packed, rev2, w2_kind = w2_res
        local_e, fc1_out, h_in = w1_packed.shape
        local_e2, h_out, fc2_in = w2_packed.shape
        if local_e2 != local_e or int(x.shape[1]) != h_in or fc1_out != 2 * fc2_in:
            return None

        dev = x.device
        if w1_packed.device != dev or w2_packed.device != dev:
            return None

        swiglu_fn = None
        if use_fused_swiglu:
            swiglu_fn = self._weighted_swiglu_fn
            if swiglu_fn is None:
                swiglu_fn = _get_weighted_swiglu_fn()
                self._weighted_swiglu_fn = swiglu_fn

        if isinstance(tokens_per_expert, torch.Tensor):
            if tokens_per_expert.device == dev:
                counts_dev = tokens_per_expert.to(dtype=torch.int32)
            else:
                counts_dev = tokens_per_expert.to(device=dev, dtype=torch.int32, non_blocking=dev.type == "cuda")
        else:
            counts_dev = torch.tensor(tokens_per_expert, dtype=torch.int32, device=dev)
        if counts_dev.numel() != local_e:
            return None
        offsets_dev = counts_dev.cumsum(0, dtype=torch.int32) - counts_dev

        x_3d, out1_3d, act_3d, out2_3d, masked_m1, masked_m2, fc1_2d_buf = self._get_masked_buffers(
            dev, local_e, max_m, h_in, fc1_out, fc2_in, h_out
        )

        x_c = x if x.is_contiguous() else x.contiguous()
        _scatter_2d_to_3d(x_c, counts_dev, offsets_dev, x_3d, masked_m1, rev=rev1, n_valid=n_valid)
        self._masked_gemm_fn(x_3d, w1_packed, out1_3d, masked_m1, expected_m)

        fc1_2d = fc1_2d_buf[:n_valid]
        _gather_3d_to_2d(out1_3d, counts_dev, offsets_dev, fc1_2d, rev=rev1, n_valid=n_valid)

        probs_2d = permuted_probs.unsqueeze(-1) if permuted_probs.ndim == 1 else permuted_probs
        if use_te_act:
            act_2d = mlp.activation_func(fc1_2d)
            orig_dtype = act_2d.dtype
            act_2d = (act_2d * probs_2d).to(orig_dtype)
        else:
            assert swiglu_fn is not None
            act_2d = swiglu_fn(
                fc1_2d,
                None,
                probs_2d,
                getattr(cfg, "activation_func_fp8_input_store", False),
                getattr(cfg, "activation_func_clamp_value", None),
                gate_clamp_scale=getattr(cfg, "activation_func_tanh_clamp_scale", None),
                linear_clamp_scale=getattr(cfg, "activation_func_tanh_clamp_scale_linear", None),
            )
        act_c = act_2d if act_2d.is_contiguous() else act_2d.contiguous()
        _scatter_2d_to_3d(act_c, counts_dev, offsets_dev, act_3d, masked_m2, rev=rev2, n_valid=n_valid)
        self._masked_gemm_fn(act_3d, w2_packed, out2_3d, masked_m2, expected_m)

        out_2d = torch.empty((n_valid, h_out), dtype=torch.bfloat16, device=dev)
        _gather_3d_to_2d(out2_3d, counts_dev, offsets_dev, out_2d, rev=rev2, n_valid=n_valid)

        self._counts["eval.deepgemm_forward"] += 2
        self._counts["eval.deepgemm_masked_forward"] += 2
        self._counts[f"eval.deepgemm_masked_bucket_{max_m}"] += 1
        self._counts["eval.deepgemm_masked_valid_tokens"] += n_valid
        self._counts[w1_kind] += 1
        self._counts[w2_kind] += 1
        return out_2d

    def _handle_grouped_gemm(self, phase: str, args: tuple[Any, ...], kwargs: dict[str, Any]):
        # Backward passes or non-TN layouts ALWAYS stay on native TE.
        if kwargs.get("grad", False) or kwargs.get("layout", "TN") != "TN":
            self._counts["te_backward"] += 1
            orig = _ORIG_GENERAL_GROUPED_GEMM
            assert orig is not None
            return orig(*args, **kwargs)

        if len(args) < 3:
            raise ValueError(
                f"Expected general_grouped_gemm(weights, inputs, outs, ...), got {len(args)} positional args"
            )
        ws, xs, outs = args[0], args[1], args[2]

        if not kwargs.get("single_output", False):
            raise RuntimeError("DeepGEMM expert forward requires single_output=True (no silent TE fallback)")
        if kwargs.get("use_bias", False):
            raise RuntimeError("DeepGEMM expert forward does not support bias (use_bias=True; no silent TE fallback)")
        if not outs:
            raise RuntimeError("DeepGEMM expert forward received empty output list")

        sizes = _normalize_sizes(kwargs.get("m_splits"), len(ws))
        total = sum(sizes)
        out = outs[0]
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"Expected Tensor output in outs[0], got {type(out).__name__}")
        if out.dtype != torch.bfloat16:
            raise ValueError(f"DeepGEMM BF16 grouped GEMM requires bfloat16 output, got {out.dtype}")
        if not out.is_contiguous():
            raise ValueError("DeepGEMM BF16 grouped GEMM requires contiguous output tensor")

        if total == 0:
            if out.numel() != 0:
                raise ValueError(f"m_splits sums to 0 but output tensor has {out.numel()} elements")
            self._counts[f"{phase}.deepgemm_empty"] += 1
            return None

        w_packed, rev, w_kind = prepare_grouped_weights(ws, view_cache=self._weight_views)
        _, n_out, k_in = w_packed.shape
        if out.numel() != total * n_out:
            raise ValueError(
                f"Output numel {out.numel()} does not match expected total_m * N = {total} * {n_out}"
            )
        if out.device != w_packed.device:
            raise ValueError(f"Output device {out.device} != weight device {w_packed.device}")

        x_mat, x_kind = prepare_grouped_inputs(xs, sizes, expected_k=k_in, expected_device=w_packed.device)
        ids = self._id_builder.build(sizes, total, len(ws), rev, x_mat.device)
        self._gemm_fn(x_mat, w_packed, out.view(total, n_out), ids)

        self._counts[f"{phase}.deepgemm_forward"] += 1
        self._counts[f"{phase}.deepgemm_contig_forward"] += 1
        self._counts[f"{phase}.deepgemm_contig_padded_rows"] += total
        self._counts[w_kind] += 1
        self._counts[x_kind] += 1
        return None


def install_deepgemm_experts(
    model: Any,
    *,
    grouped_linear_module: Any = None,
    gemm_fn: Callable[..., Any] | None = None,
    masked_gemm_fn: Callable[..., Any] | None = None,
    weighted_swiglu_fn: Callable[..., Any] | None = None,
    masked_eval: bool | None = None,
    masked_max_tokens: int | None = None,
    direct_deepep: bool | None = None,
    direct_deepep_graph: bool | None = None,
    te_grouped_mlp_cls: type | None = None,
    ring_size: int = 16,
    jit_cache_dir: str | Path | None = None,
    jit_cache_mode: str | None = None,
    jit_isolated_root: str | Path | None = None,
    configure_jit_cache: bool | None = None,
) -> DeepGemmExpertController:
    """Install scoped DeepGEMM BF16 expert forward (contiguous + small-batch masked eval) on ``model``."""
    return DeepGemmExpertController(
        model,
        grouped_linear_module=grouped_linear_module,
        gemm_fn=gemm_fn,
        masked_gemm_fn=masked_gemm_fn,
        weighted_swiglu_fn=weighted_swiglu_fn,
        masked_eval=masked_eval,
        masked_max_tokens=masked_max_tokens,
        direct_deepep=direct_deepep,
        direct_deepep_graph=direct_deepep_graph,
        te_grouped_mlp_cls=te_grouped_mlp_cls,
        ring_size=ring_size,
        jit_cache_dir=jit_cache_dir,
        jit_cache_mode=jit_cache_mode,
        jit_isolated_root=jit_isolated_root,
        configure_jit_cache=configure_jit_cache,
    ).install()


__all__ = [
    "DeepGemmExpertController",
    "ExpertIdBuilder",
    "get_active_deepgemm_controller",
    "install_deepgemm_experts",
    "is_deepgemm_scope_active",
    "prepare_grouped_inputs",
    "prepare_grouped_weights",
]
