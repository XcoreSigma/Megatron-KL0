"""Strict KL0 logprob/logit comparison, distributed reduction, and training audit observer."""
from __future__ import annotations

from typing import Any, Callable


def _validate_fp32_pair(left, right) -> None:
    import torch

    if left.shape != right.shape or not left.numel():
        raise ValueError("expected matching non-empty tensor shapes")
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError("expected FP32 observations")
    if not (torch.isfinite(left).all() & torch.isfinite(right).all()).item():
        raise ValueError("non-finite observations")


def bits_diff(x, y) -> int:
    """Count exact byte-level mismatches between two identically shaped tensors."""
    import torch

    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("tensor shape or dtype mismatch")
    return int((x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).sum())


def compare_logprobs(sampler_lp, trainer_lp) -> dict[str, Any]:
    """Compare FP32 sampler vs trainer logprobs bit-for-bit (including signed zero)."""
    import torch

    _validate_fp32_pair(sampler_lp, trainer_lp)
    s_flat = sampler_lp.contiguous().view(-1)
    t_flat = trainer_lp.contiguous().view(-1)
    mismatch = s_flat.view(torch.int32) != t_flat.view(torch.int32)
    diffs = int(mismatch.sum().item())
    delta64 = (t_flat.double() - s_flat.double()).abs()
    return dict(
        bit_diffs=diffs,
        total_positions=int(s_flat.numel()),
        max_abs_lp_diff=float(delta64.max().item()) if diffs else 0.0,
        mean_abs_lp_diff=float(delta64.mean().item()) if diffs else 0.0,
    )


def compare_logits(sampler_rows, trainer_rows) -> dict[str, Any]:
    """Compare full-vocabulary FP32 sampler vs trainer logits and compute FP64 KL per position."""
    import torch

    _validate_fp32_pair(sampler_rows, trainer_rows)
    if sampler_rows.ndim != 2:
        raise ValueError("expected [positions, vocabulary] logits")
    left = sampler_rows.contiguous()
    right = trainer_rows.contiguous()
    lp = left.double().log_softmax(-1)
    lq = right.double().log_softmax(-1)
    return dict(
        logit_mismatches=int((right.view(torch.int32) != left.view(torch.int32)).sum().item()),
        max_logit_diff=float((right - left).abs().max().item()),
        kl_per_position=(lp.exp() * (lp - lq)).sum(-1).tolist(),
    )


def reduce_kl0_stats(local_stats: dict[str, Any], device: Any = "cuda") -> dict[str, Any]:
    """Sum bit_diffs/total_positions and take max_abs_lp_diff across distributed ranks."""
    import torch
    import torch.distributed as dist

    kv = torch.tensor(
        [
            float(local_stats["bit_diffs"]),
            float(local_stats["total_positions"]),
            float(local_stats["max_abs_lp_diff"]),
        ],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(kv[:2], op=dist.ReduceOp.SUM)
    dist.all_reduce(kv[2:], op=dist.ReduceOp.MAX)
    return dict(
        bit_diffs=int(kv[0].item()),
        total_positions=int(kv[1].item()),
        max_abs_lp_diff=float(kv[2].item()),
    )


def merge_kl0_rep_stats(
    acc: dict[str, Any] | None,
    rep_stats: dict[str, Any],
    rep: int,
) -> dict[str, Any]:
    """Accumulate per-repetition KL0 audit statistics (e.g., rep=0 capture + rep=1 replay)."""
    if acc is None:
        return dict(
            bit_diffs=int(rep_stats["bit_diffs"]),
            total_positions=int(rep_stats["total_positions"]),
            max_abs_lp_diff=float(rep_stats["max_abs_lp_diff"]),
            checked_reps=[rep],
        )
    return dict(
        bit_diffs=int(acc["bit_diffs"]) + int(rep_stats["bit_diffs"]),
        total_positions=int(acc["total_positions"]) + int(rep_stats["total_positions"]),
        max_abs_lp_diff=max(float(acc["max_abs_lp_diff"]), float(rep_stats["max_abs_lp_diff"])),
        checked_reps=[*acc["checked_reps"], rep],
    )


class TrainingAuditObserver:
    """Reversible observer capturing trainer logprobs, optional logits, and pre-step main_grad digests.

    Shared by both ``megatron_kl0.training.trainer`` and ``megatron_kl0.bench.e2e``.
    """

    def __init__(
        self,
        loss_module: Any,
        *,
        optimizer: Any = None,
        model: Any = None,
        snapshot_fn: Callable[[Any], dict[str, str]] | None = None,
        extract_logit_rows: Callable[[Any, dict[str, Any]], Any] | None = None,
        capture_grads: bool = False,
        capturing: bool = True,
    ):
        self.loss_module = loss_module
        self.optimizer = optimizer
        self.model = model
        self.snapshot_fn = snapshot_fn
        self.extract_logit_rows = extract_logit_rows
        self.capture_grads = capture_grads
        self.capturing = capturing

        self._orig_get_lp = None
        self._orig_step = None
        self._installed = False

        self.logprobs: list[Any] = []
        self.logit_rows: list[Any] = []
        self.grad_snapshot: dict[str, str] | None = None

    def reset(self) -> None:
        self.logprobs.clear()
        self.logit_rows.clear()
        self.grad_snapshot = None

    def set_capturing(self, enabled: bool) -> None:
        self.capturing = bool(enabled)

    def install(self) -> "TrainingAuditObserver":
        if self._installed:
            return self

        # Pre-validate all dependencies and target attributes before mutating anything.
        orig_lp = getattr(self.loss_module, "get_log_probs_and_entropy")
        if not callable(orig_lp):
            raise TypeError("loss_module.get_log_probs_and_entropy must be callable")

        orig_step = None
        if self.capture_grads:
            if self.optimizer is None or self.model is None or self.snapshot_fn is None:
                raise ValueError("capture_grads=True requires optimizer, model, and snapshot_fn")
            orig_step = getattr(self.optimizer, "step")
            if not callable(orig_step):
                raise TypeError("optimizer.step must be callable")

        def _observing_get_lp(logits, **kw):
            if self.capturing and self.extract_logit_rows is not None:
                row_slice = self.extract_logit_rows(logits, kw)
                if row_slice is not None:
                    self.logit_rows.append(row_slice.detach().float().clone())
            out = orig_lp(logits, **kw)
            if self.capturing:
                for lp_t in out[1]["log_probs"]:
                    self.logprobs.append(lp_t.detach().float().clone().flatten())
            return out

        def _before_update(*args, **kw):
            if self.capturing:
                self.grad_snapshot = self.snapshot_fn(
                    (k, p.main_grad) for k, p in self.model.named_parameters() if p.requires_grad
                )
            return orig_step(*args, **kw)

        attempted_loss = False
        attempted_opt = False
        try:
            attempted_loss = True
            self.loss_module.get_log_probs_and_entropy = _observing_get_lp
            if self.capture_grads:
                attempted_opt = True
                self.optimizer.step = _before_update
        except Exception:
            if attempted_opt and self.optimizer is not None:
                try:
                    self.optimizer.step = orig_step
                except Exception:
                    pass
            if attempted_loss:
                try:
                    self.loss_module.get_log_probs_and_entropy = orig_lp
                except Exception:
                    pass
            self._orig_get_lp = None
            self._orig_step = None
            self._installed = False
            raise

        self._orig_get_lp = orig_lp
        self._orig_step = orig_step
        self._installed = True
        return self

    def uninstall(self) -> None:
        if not self._installed:
            return
        if self._orig_get_lp is not None:
            self.loss_module.get_log_probs_and_entropy = self._orig_get_lp
            self._orig_get_lp = None
        if self._orig_step is not None and self.optimizer is not None:
            self.optimizer.step = self._orig_step
            self._orig_step = None
        self._installed = False

    def __enter__(self) -> "TrainingAuditObserver":
        return self.install()

    def __exit__(self, *exc) -> None:
        self.uninstall()
