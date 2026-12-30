"""megatron_kl0: Single-framework Megatron strict KL0, deterministic backward, and dual-cache rollout."""
from __future__ import annotations

from megatron_kl0.config import KL0Config, parse_bool_env
from megatron_kl0.engine import KL0Engine
from megatron_kl0.installer import install_kl0
from megatron_kl0.integrations.megatron import RuntimeContext
from megatron_kl0.patch_registry import InstallReport, PatchRegistry
from megatron_kl0.rollout.continuous import (
    RolloutRequest,
    make_request_seed,
    reset_cpu_sync_group,
)

__version__ = "0.2.0"

__all__ = [
    "InstallReport",
    "KL0Config",
    "KL0Engine",
    "PatchRegistry",
    "RolloutRequest",
    "RuntimeContext",
    "__version__",
    "install_kl0",
    "make_request_seed",
    "parse_bool_env",
    "reset_cpu_sync_group",
]
