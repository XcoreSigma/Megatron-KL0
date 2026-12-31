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
from pathlib import Path
import threading
from typing import Any, Callable, Sequence
import weakref

import torch

from megatron_kl0.config import configure_deepgemm_jit_cache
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
        self._te_grouped_mlp_cls = te_grouped_mlp_cls if te_grouped_mlp_cls is not None else get_te_grouped_mlp_cls()
        self._id_builder = ExpertIdBuilder(ring_size=ring_size)
        self._weight_views: "OrderedDict[tuple[Any, ...], tuple[torch.Tensor, bool, str]]" = OrderedDict()
        self._wrapped_linears: list[tuple[Any, bool, Any]] = []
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
            self._id_builder.clear()
            _ACTIVE_CONTROLLERS.discard(self)
            if _MODEL_CONTROLLERS.get(self.model) is self:
                del _MODEL_CONTROLLERS[self.model]
            if not _ACTIVE_CONTROLLERS and _ORIG_GENERAL_GROUPED_GEMM is not None and _PATCHED_GL_MODULE is not None:
                _PATCHED_GL_MODULE.general_grouped_gemm = _ORIG_GENERAL_GROUPED_GEMM
                _ORIG_GENERAL_GROUPED_GEMM = None
                _PATCHED_GL_MODULE = None
            self._uninstalled = True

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
        self._counts[w_kind] += 1
        self._counts[x_kind] += 1
        return None


def install_deepgemm_experts(
    model: Any,
    *,
    grouped_linear_module: Any = None,
    gemm_fn: Callable[..., Any] | None = None,
    te_grouped_mlp_cls: type | None = None,
    ring_size: int = 16,
    jit_cache_dir: str | Path | None = None,
    jit_cache_mode: str | None = None,
    jit_isolated_root: str | Path | None = None,
    configure_jit_cache: bool | None = None,
) -> DeepGemmExpertController:
    """Install scoped DeepGEMM BF16 contiguous expert forward on ``model``."""
    return DeepGemmExpertController(
        model,
        grouped_linear_module=grouped_linear_module,
        gemm_fn=gemm_fn,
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
