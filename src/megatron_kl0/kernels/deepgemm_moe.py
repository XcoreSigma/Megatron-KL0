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
_MASKED_BUCKETS = (64, 128, 256)
_MASKED_EXPECTED_M = {64: 4, 128: 8, 256: 16}

_TRITON_MASKED_OPS: tuple[Callable[..., Any], Callable[..., Any]] | None = None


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
        pid_m = tl.program_id(1)
        pid_d = tl.program_id(2)
        cnt = tl.load(counts_ptr + pid_e).to(tl.int32)
        e_slot = (LOCAL_E - 1 - pid_e) if REV else pid_e
        if pid_m == 0 and pid_d == 0:
            tl.store(masked_m_ptr + e_slot, cnt)
        if pid_m >= cnt:
            return
        off = tl.load(offsets_ptr + pid_e).to(tl.int32)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        row_idx = (off + pid_m).to(tl.int64)
        val = tl.load(x_ptr + row_idx * stride_x_m + offs_d, mask=mask)
        tl.store(
            out_ptr + e_slot.to(tl.int64) * stride_o_e + pid_m.to(tl.int64) * stride_o_m + offs_d,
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
        pid_m = tl.program_id(1)
        pid_d = tl.program_id(2)
        cnt = tl.load(counts_ptr + pid_e).to(tl.int32)
        if pid_m >= cnt:
            return
        e_slot = (LOCAL_E - 1 - pid_e) if REV else pid_e
        off = tl.load(offsets_ptr + pid_e).to(tl.int32)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        val = tl.load(
            x3d_ptr + e_slot.to(tl.int64) * stride_x_e + pid_m.to(tl.int64) * stride_x_m + offs_d,
            mask=mask,
        )
        row_idx = (off + pid_m).to(tl.int64)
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
        local_e, max_m, d = out_3d.shape
        block_d = 512
        grid_m = max(1, min(max_m, n_valid))
        grid = (local_e, grid_m, triton.cdiv(d, block_d))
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
        local_e, max_m, d = x_3d.shape
        block_d = 512
        grid_m = max(1, min(max_m, n_valid))
        grid = (local_e, grid_m, triton.cdiv(d, block_d))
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
        raw_max_tok = (
            int(masked_max_tokens)
            if masked_max_tokens is not None
            else int(os.getenv(_MASKED_MAX_TOKENS_ENV, "256"))
        )
        self._masked_max_tokens = max(0, min(raw_max_tok, max(_MASKED_BUCKETS)))
        self._te_grouped_mlp_cls = te_grouped_mlp_cls if te_grouped_mlp_cls is not None else get_te_grouped_mlp_cls()
        self._id_builder = ExpertIdBuilder(ring_size=ring_size)
        self._weight_views: "OrderedDict[tuple[Any, ...], tuple[torch.Tensor, bool, str]]" = OrderedDict()
        self._masked_buffers: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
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
            self._masked_buffers.clear()
            self._id_builder.clear()
            _ACTIVE_CONTROLLERS.discard(self)
            if _MODEL_CONTROLLERS.get(self.model) is self:
                del _MODEL_CONTROLLERS[self.model]
            if not _ACTIVE_CONTROLLERS and _ORIG_GENERAL_GROUPED_GEMM is not None and _PATCHED_GL_MODULE is not None:
                _PATCHED_GL_MODULE.general_grouped_gemm = _ORIG_GENERAL_GROUPED_GEMM
                _ORIG_GENERAL_GROUPED_GEMM = None
                _PATCHED_GL_MODULE = None
            self._uninstalled = True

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

        w1_list = _extract_grouped_linear_weights(lin1)
        w2_list = _extract_grouped_linear_weights(lin2)
        if not w1_list or not w2_list or len(w1_list) != len(w2_list):
            return None

        w1_packed, rev1, w1_kind = prepare_grouped_weights(w1_list, view_cache=self._weight_views)
        w2_packed, rev2, w2_kind = prepare_grouped_weights(w2_list, view_cache=self._weight_views)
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
