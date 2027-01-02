"""Megatron MoE dispatcher verification and reversible runtime backend telemetry.

Because Megatron selects its ``token_dispatcher`` (All-to-All vs Flex/DeepEP) at model
construction time, ``verify_moe_dispatcher`` validates both the pre-construction ``args``
(when available) and the live built model's ``token_dispatcher`` and ``_comm_manager``
objects, failing closed on any mismatch or fake activation.
"""
from __future__ import annotations

import atexit
from collections import Counter
import importlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable

from megatron_kl0.config import (
    KL0Config,
    VALID_MOE_DISPATCHERS,
    megatron_dispatcher_args,
    normalize_moe_dispatcher,
)


def _iter_moe_layers(model: Any) -> list[Any]:
    if model is None:
        return []
    modules_fn = getattr(model, "modules", None)
    if not callable(modules_fn):
        return []
    return [m for m in modules_fn() if getattr(m, "token_dispatcher", None) is not None]


def _check_deep_ep_importable() -> Any:
    try:
        mod = importlib.import_module("deep_ep")
    except Exception as exc:
        raise RuntimeError(
            "MOE_DISPATCHER=deepep requires the deep_ep package to be installed and importable in every worker. "
            "Install deep_ep, or switch to the compatible All-to-All dispatcher with MOE_DISPATCHER=alltoall "
            "(or KL0_PRESET=compat)."
        ) from exc
    if not hasattr(mod, "Buffer"):
        raise RuntimeError(
            "MOE_DISPATCHER=deepep requires deep_ep.Buffer to be available. "
            "Install a compatible deep_ep build, or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
        )
    return mod


def verify_moe_dispatcher(
    model: Any,
    expected_dispatcher: str,
    *,
    args: Any = None,
    check_deep_ep_import: bool = True,
) -> dict[str, Any]:
    """Strictly verify that ``args`` and ``model`` match ``expected_dispatcher``.

    Raises ``ValueError`` for invalid dispatcher names and ``RuntimeError`` for any
    mismatch, fake activation, missing MoE layers (when ``expected_dispatcher == 'deepep'``),
    or unsupported flex backend (such as ``deepepv2`` or ``hybridep``).
    """
    expected = normalize_moe_dispatcher(expected_dispatcher)
    if expected not in VALID_MOE_DISPATCHERS:
        raise ValueError(
            f"Unsupported expected_dispatcher: {expected_dispatcher!r} (expected one of {VALID_MOE_DISPATCHERS})"
        )

    hint = " ".join(megatron_dispatcher_args(expected))

    if args is not None:
        args_type = getattr(args, "moe_token_dispatcher_type", None)
        args_backend = getattr(args, "moe_flex_dispatcher_backend", None)
        args_enable_deepep = getattr(args, "moe_enable_deepep", None)
        if expected == "alltoall":
            if args_type is not None and str(args_type).strip().lower() != "alltoall":
                raise RuntimeError(
                    f"MOE_DISPATCHER=alltoall conflicts with built Megatron args "
                    f"moe_token_dispatcher_type={args_type!r}. Rebuild model with: {hint}"
                )
            if args_enable_deepep is True:
                raise RuntimeError(
                    f"MOE_DISPATCHER=alltoall conflicts with built Megatron args moe_enable_deepep=True. "
                    f"Rebuild model with: {hint}"
                )
        else:
            if args_type is None or str(args_type).strip().lower() != "flex":
                raise RuntimeError(
                    f"MOE_DISPATCHER=deepep requires pre-construction Megatron args "
                    f"moe_token_dispatcher_type='flex', got {args_type!r}. "
                    f"Rebuild model with: {hint} — or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
                )
            if args_backend is not None and str(args_backend).strip().lower() != "deepep":
                raise RuntimeError(
                    f"MOE_DISPATCHER=deepep requires moe_flex_dispatcher_backend='deepep', "
                    f"got {args_backend!r} (refusing fake activation). "
                    f"Rebuild model with: {hint} — or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
                )
            if args_enable_deepep is False:
                raise RuntimeError(
                    f"MOE_DISPATCHER=deepep requires moe_enable_deepep=True, got False. "
                    f"Rebuild model with: {hint} — or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
                )

    moe_layers = _iter_moe_layers(model)
    if not moe_layers:
        if expected == "deepep":
            raise RuntimeError(
                f"MOE_DISPATCHER=deepep requires at least one Megatron MoE layer with token_dispatcher, "
                f"found 0 (refusing fake activation). Ensure model was built with: {hint} "
                "— or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat) for dense-only models."
            )
        return {
            "dispatcher": expected,
            "moe_layers": 0,
            "dispatcher_types": [],
            "comm_managers": [],
            "layers": [],
            "verified": True,
        }

    if expected == "deepep" and check_deep_ep_import:
        _check_deep_ep_importable()

    dispatcher_types: set[str] = set()
    comm_managers: set[str] = set()
    layer_records: list[dict[str, Any]] = []

    for idx, layer in enumerate(moe_layers):
        td = layer.token_dispatcher
        td_cls = type(td).__name__
        td_lower = td_cls.lower()
        td_cfg = getattr(td, "config", None)
        cm = getattr(td, "_comm_manager", None)
        cm_cls = type(cm).__name__ if cm is not None else None
        experts = getattr(layer, "experts", None)

        if expected == "alltoall":
            if "alltoall" not in td_lower or "flex" in td_lower:
                raise RuntimeError(
                    f"MOE_DISPATCHER=alltoall mismatch at MoE layer {idx}: "
                    f"found token_dispatcher={td_cls} (_comm_manager={cm_cls}). "
                    f"Megatron dispatcher is a pre-model-construction arg; rebuild with: {hint}"
                )
            if cm_cls is not None and "deepep" in cm_cls.lower():
                raise RuntimeError(
                    f"MOE_DISPATCHER=alltoall mismatch at MoE layer {idx}: unexpected DeepEP comm manager {cm_cls}"
                )
            if td_cfg is not None:
                cfg_type = getattr(td_cfg, "moe_token_dispatcher_type", None)
                if cfg_type is not None and str(cfg_type).strip().lower() != "alltoall":
                    raise RuntimeError(
                        f"MOE_DISPATCHER=alltoall mismatch at MoE layer {idx}: "
                        f"token_dispatcher.config.moe_token_dispatcher_type={cfg_type!r}"
                    )
                if getattr(td_cfg, "moe_enable_deepep", False):
                    raise RuntimeError(
                        f"MOE_DISPATCHER=alltoall mismatch at MoE layer {idx}: "
                        "token_dispatcher.config.moe_enable_deepep is True"
                    )
        else:
            if "flex" not in td_lower:
                raise RuntimeError(
                    f"MOE_DISPATCHER=deepep mismatch at MoE layer {idx}: "
                    f"found token_dispatcher={td_cls} instead of MoEFlexTokenDispatcher. "
                    f"Megatron dispatcher is a pre-model-construction arg; rebuild with: {hint} "
                    "— or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
                )
            if cm is None or cm_cls != "_DeepepManager":
                raise RuntimeError(
                    f"MOE_DISPATCHER=deepep mismatch at MoE layer {idx}: "
                    f"expected _comm_manager=_DeepepManager (MCore regular DeepEP flex backend), "
                    f"got {cm_cls!r}. Rebuild with: {hint} "
                    "— or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
                )
            if td_cfg is not None:
                cfg_type = getattr(td_cfg, "moe_token_dispatcher_type", None)
                if cfg_type is not None and str(cfg_type).strip().lower() != "flex":
                    raise RuntimeError(
                        f"MOE_DISPATCHER=deepep mismatch at MoE layer {idx}: "
                        f"token_dispatcher.config.moe_token_dispatcher_type={cfg_type!r}"
                    )
                cfg_backend = getattr(td_cfg, "moe_flex_dispatcher_backend", None)
                if cfg_backend is not None and str(cfg_backend).strip().lower() != "deepep":
                    raise RuntimeError(
                        f"MOE_DISPATCHER=deepep mismatch at MoE layer {idx}: "
                        f"token_dispatcher.config.moe_flex_dispatcher_backend={cfg_backend!r}"
                    )
                if getattr(td_cfg, "moe_enable_deepep", None) is False:
                    raise RuntimeError(
                        f"MOE_DISPATCHER=deepep mismatch at MoE layer {idx}: "
                        "token_dispatcher.config.moe_enable_deepep is False"
                    )

        dispatcher_types.add(td_cls)
        if cm_cls is not None:
            comm_managers.add(cm_cls)
        layer_records.append(
            {
                "index": idx,
                "dispatcher": td_cls,
                "comm_manager": cm_cls,
                "experts": type(experts).__name__ if experts is not None else None,
                "linear_fc1": type(getattr(experts, "linear_fc1", None)).__name__ if experts is not None else None,
                "linear_fc2": type(getattr(experts, "linear_fc2", None)).__name__ if experts is not None else None,
            }
        )

    return {
        "dispatcher": expected,
        "moe_layers": len(moe_layers),
        "dispatcher_types": sorted(dispatcher_types),
        "comm_managers": sorted(comm_managers),
        "layers": layer_records,
        "verified": True,
    }


def _resolve_rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:
        pass
    raw = os.environ.get("RANK", "0").strip()
    return int(raw) if raw.isdigit() else 0


class MoEBackendObserver:
    """Reversible runtime counter for real MoE dispatcher and expert GEMM calls."""

    def __init__(
        self,
        model: Any,
        cfg: KL0Config,
        *,
        deepgemm_controller: Any = None,
        evidence_dir: Path | None = None,
        grouped_linear_module: Any = None,
        deep_ep_module: Any = None,
        rank: int | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self._deepgemm_controller = deepgemm_controller
        self._evidence_dir = Path(evidence_dir) if evidence_dir is not None else None
        self._gl_override = grouped_linear_module
        self._deep_ep_override = deep_ep_module
        self._rank = rank
        self._restore_callbacks: list[Callable[[], None]] = []
        self._counts: Counter[str] = Counter()
        self._moe_layers: list[Any] = []
        self._installed = False
        self._last_phase: str | None = None
        self._atexit_registered = False

    def _rollback(self) -> None:
        first_exc: Exception | None = None
        while self._restore_callbacks:
            cb = self._restore_callbacks.pop()
            try:
                cb()
            except Exception as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def _current_phase(self) -> str:
        if self._moe_layers:
            training = bool(getattr(self._moe_layers[0], "training", False))
        else:
            training = bool(getattr(self.model, "training", False))
        phase = "train" if training else "eval"
        if self._evidence_dir is not None and self._last_phase is not None and self._last_phase != phase:
            self.flush_evidence()
        self._last_phase = phase
        return phase

    def _get_dg_controller(self):
        if self._deepgemm_controller is not None:
            return self._deepgemm_controller
        if self.cfg.moe_expert_gemm != "deepgemm":
            return None
        from megatron_kl0.kernels.deepgemm_moe import get_active_deepgemm_controller

        return get_active_deepgemm_controller(self.model)

    def install(self) -> "MoEBackendObserver":
        if self._installed:
            return self
        self._moe_layers = _iter_moe_layers(self.model)
        try:
            for layer in self._moe_layers:
                td = layer.token_dispatcher
                has_obs_attr = "_megatron_kl0_obs_counts" in td.__dict__
                prev_obs_attr = td.__dict__.get("_megatron_kl0_obs_counts")
                setattr(td, "_megatron_kl0_obs_counts", self._counts)
                self._restore_callbacks.append(
                    lambda _td=td, _had=has_obs_attr, _prev=prev_obs_attr: (
                        setattr(_td, "_megatron_kl0_obs_counts", _prev)
                        if _had
                        else (_td.__dict__.pop("_megatron_kl0_obs_counts", None))
                    )
                )
                for method_name in ("token_dispatch", "token_combine"):
                    if not hasattr(td, method_name) or not callable(getattr(td, method_name)):
                        continue
                    has_own = method_name in td.__dict__
                    prev_own = td.__dict__.get(method_name)
                    orig_fn = getattr(td, method_name)

                    def _wrap_td(*a, _orig=orig_fn, _layer=layer, _name=method_name, _obs=self, **kw):
                        phase = "train" if getattr(_layer, "training", False) else "eval"
                        if _obs._evidence_dir is not None and _obs._last_phase is not None and _obs._last_phase != phase:
                            _obs.flush_evidence()
                        _obs._last_phase = phase
                        res = _orig(*a, **kw)
                        _obs._counts[f"{phase}.{_name}"] += 1
                        return res

                    setattr(td, method_name, _wrap_td)
                    self._restore_callbacks.append(
                        lambda _td=td, _m=method_name, _own=has_own, _prev=prev_own: (
                            setattr(_td, _m, _prev) if _own else (_td.__dict__.pop(_m, None))
                        )
                    )

            deep_ep_mod = self._deep_ep_override
            if deep_ep_mod is None and self.cfg.moe_dispatcher == "deepep":
                deep_ep_mod = _check_deep_ep_importable()
            if deep_ep_mod is not None and hasattr(deep_ep_mod, "Buffer"):
                buf_cls = deep_ep_mod.Buffer
                for ep_name in ("dispatch", "combine", "low_latency_dispatch", "low_latency_combine"):
                    if not hasattr(buf_cls, ep_name):
                        continue
                    orig_ep = getattr(buf_cls, ep_name)

                    def _wrap_ep(*a, _orig=orig_ep, _name=ep_name, _obs=self, **kw):
                        phase = _obs._current_phase()
                        res = _orig(*a, **kw)
                        _obs._counts[f"{phase}.deepep_{_name}"] += 1
                        return res

                    setattr(buf_cls, ep_name, _wrap_ep)
                    self._restore_callbacks.append(
                        lambda _cls=buf_cls, _n=ep_name, _o=orig_ep: setattr(_cls, _n, _o)
                    )

            gl_mod = self._gl_override
            if gl_mod is None:
                try:
                    import transformer_engine.pytorch.module.grouped_linear as gl_mod
                except ImportError:
                    gl_mod = None
            if gl_mod is not None and hasattr(gl_mod, "general_grouped_gemm"):
                orig_ggg = gl_mod.general_grouped_gemm
                scope_check = None
                if self.cfg.moe_expert_gemm == "deepgemm" or self._deepgemm_controller is not None:
                    from megatron_kl0.kernels.deepgemm_moe import is_deepgemm_scope_active

                    scope_check = is_deepgemm_scope_active

                def _wrap_ggg(*a, _orig=orig_ggg, _obs=self, _in_dg=scope_check, **kw):
                    is_bwd = bool(kw.get("grad", False)) or kw.get("layout", "TN") != "TN"
                    in_dg = bool(_in_dg()) if _in_dg is not None else False
                    res = _orig(*a, **kw)
                    if is_bwd:
                        _obs._counts["te_backward"] += 1
                    elif kw.get("single_output", False) and not in_dg:
                        phase = _obs._current_phase()
                        _obs._counts[f"{phase}.te_forward"] += 1
                    return res

                gl_mod.general_grouped_gemm = _wrap_ggg
                self._restore_callbacks.append(
                    lambda _m=gl_mod, _o=orig_ggg: setattr(_m, "general_grouped_gemm", _o)
                )

            if self._evidence_dir is not None:
                self._evidence_dir.mkdir(parents=True, exist_ok=True)
                self.flush_evidence()
                atexit.register(self.flush_evidence)
                self._atexit_registered = True
            self._installed = True
            return self
        except Exception:
            self._rollback()
            raise

    def snapshot(self) -> dict[str, Any]:
        merged = dict(self._counts)
        ctrl = self._get_dg_controller()
        if ctrl is not None:
            for k, v in ctrl.snapshot_counts().items():
                if k == "te_backward":
                    # Observer already counts all TE backward calls via gl.general_grouped_gemm.
                    merged[k] = max(merged.get(k, 0), v)
                else:
                    merged[k] = merged.get(k, 0) + v
        snap = {
            "rank": self._rank if self._rank is not None else _resolve_rank(),
            "moe_dispatcher": self.cfg.moe_dispatcher,
            "moe_expert_gemm": self.cfg.moe_expert_gemm,
            "moe_expert_gemm_backward": "te",
            "moe_layers": len(self._moe_layers),
            "counts": dict(sorted(merged.items())),
        }
        if ctrl is not None and getattr(ctrl, "jit_cache_info", None) is not None:
            snap["deepgemm_jit_cache"] = dict(ctrl.jit_cache_info)
        return snap

    def reset(self) -> None:
        self._counts.clear()
        ctrl = self._get_dg_controller()
        if ctrl is not None:
            ctrl.reset_counts()

    def flush_evidence(self) -> Path | None:
        if self._evidence_dir is None:
            return None
        self._evidence_dir.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot()
        path = self._evidence_dir / f"moe_backend_rank{snap['rank']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, indent=2, sort_keys=True))
        tmp.replace(path)
        return path

    def uninstall(self) -> None:
        if not self._installed:
            return
        try:
            if self._evidence_dir is not None:
                self.flush_evidence()
        except OSError:
            # A full disk must not interrupt the installer's remaining undo callbacks.
            logging.getLogger(__name__).exception("Failed to write final MoE backend evidence")
        finally:
            if self._atexit_registered:
                atexit.unregister(self.flush_evidence)
                self._atexit_registered = False
            self._rollback()
            self._installed = False

    def __enter__(self) -> "MoEBackendObserver":
        return self.install()

    def __exit__(self, *exc) -> None:
        self.uninstall()


__all__ = [
    "MoEBackendObserver",
    "verify_moe_dispatcher",
]
