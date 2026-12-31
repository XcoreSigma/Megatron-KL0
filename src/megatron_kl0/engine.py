"""Public lifecycle and rollout engine boundary for megatron-kl0.

``KL0Engine`` manages shared Megatron patch installation, fixed-length
and continuous-batching rollout dispatch, and model ``training``-state preservation.
Higher-level orchestration (weight versioning, taint handling, and collective
pre-flight synchronization) belongs to the application layer.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from megatron_kl0.config import ARCHITECTURE, ENGINE_MODE, KL0Config
from megatron_kl0.installer import install_kl0
from megatron_kl0.integrations.megatron import RuntimeContext
from megatron_kl0.patch_registry import InstallReport
from megatron_kl0.rollout.backends import RolloutResult, run_rollout
from megatron_kl0.rollout.continuous import (
    ContinuousRolloutResult,
    RolloutRequest,
    rollout_continuous,
)


class KL0Engine:
    """Side-effect-free controller for a single Megatron KL0 model instance."""

    architecture = ARCHITECTURE
    mode = ENGINE_MODE

    def __init__(self, ctx: RuntimeContext, config: KL0Config | None = None) -> None:
        self.ctx = ctx
        self.config = config if config is not None else KL0Config()
        self._report: InstallReport | None = None
        self._opened_model: Any = None

    def _has_active_report(self) -> bool:
        return self._report is not None and not getattr(self._report, "uninstalled", False)

    @property
    def is_open(self) -> bool:
        return self._has_active_report()

    @property
    def report(self) -> InstallReport | None:
        return self._report if self._has_active_report() else None

    def open(
        self,
        *,
        kda_cache_dir: Path | None = None,
        pin_config_dir: Path | None = None,
    ) -> InstallReport:
        """Install configured KL0 patches on ``ctx.model`` and return ``InstallReport``."""
        if self._has_active_report():
            raise RuntimeError("KL0Engine is already open")
        if self._report is not None:
            self._report = None
            self._opened_model = None
        target_kda_dir = kda_cache_dir
        if target_kda_dir is None and self.ctx.run_dir is not None:
            target_kda_dir = Path(self.ctx.run_dir) / f"kda{self.ctx.rank}"
        install_kwargs: dict[str, Any] = {
            "kda_cache_dir": target_kda_dir,
            "pin_config_dir": pin_config_dir,
        }
        if self.ctx.args is not None:
            install_kwargs["args"] = self.ctx.args
        report = install_kl0(
            self.ctx.model,
            self.config,
            **install_kwargs,
        )
        self._report = report
        self._opened_model = self.ctx.model
        return report

    def close(self) -> None:
        """Idempotently uninstall active KL0 patches and release engine state."""
        report = self._report
        if report is None:
            return
        if not getattr(report, "uninstalled", False):
            report.uninstall()
        self._report = None
        self._opened_model = None

    def __enter__(self) -> "KL0Engine":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_open(self) -> None:
        if not self._has_active_report():
            if self._report is not None:
                self._report = None
                self._opened_model = None
            raise RuntimeError("KL0Engine is not open; call open() before generating")
        if self.ctx.model is not self._opened_model:
            raise RuntimeError("RuntimeContext.model changed after KL0Engine.open()")

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int,
        seed: int,
        *,
        sample_calc_lp: Callable[..., Any] | None = None,
        make_batch_fn: Callable[[Any, int], dict[str, Any]] | None = None,
    ) -> RolloutResult:
        """Execute fixed-length rollout via ``config.rollout_backend`` while preserving ``model.training``."""
        self._require_open()
        model = self.ctx.model
        was_training = getattr(model, "training", None) if model is not None else None
        try:
            return run_rollout(
                self.ctx,
                self.config,
                self.config.rollout_backend,
                prompts,
                max_new_tokens,
                seed,
                sample_calc_lp=sample_calc_lp,
                make_batch_fn=make_batch_fn,
            )
        finally:
            if model is not None and was_training is not None and hasattr(model, "train"):
                model.train(was_training)

    def generate_continuous(
        self,
        requests: Sequence[RolloutRequest],
        *,
        slot_capacity: int | None = None,
        per_request_rng: bool = True,
        seed_base: int = 4242,
        sample_calc_lp: Callable[..., Any] | None = None,
        make_batch_fn: Callable[[Any, int], dict[str, Any]] | None = None,
    ) -> ContinuousRolloutResult:
        """Execute continuous-batching rollout via ``config.rollout_backend`` while preserving ``model.training``."""
        self._require_open()
        model = self.ctx.model
        was_training = getattr(model, "training", None) if model is not None else None
        try:
            return rollout_continuous(
                self.ctx,
                self.config,
                self.config.rollout_backend,
                requests,
                slot_capacity=slot_capacity,
                seed_base=seed_base,
                per_request_rng=per_request_rng,
                sample_calc_lp=sample_calc_lp,
                make_batch_fn=make_batch_fn,
            )
        finally:
            if model is not None and was_training is not None and hasattr(model, "train"):
                model.train(was_training)


__all__ = ["KL0Engine"]
