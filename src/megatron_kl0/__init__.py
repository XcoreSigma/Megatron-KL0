"""megatron_kl0: Single-framework Megatron strict KL0, deterministic backward, and dual-cache rollout."""
from __future__ import annotations

from megatron_kl0.config import KL0Config, parse_bool_env
from megatron_kl0.installer import install_kl0
from megatron_kl0.patch_registry import InstallReport, PatchRegistry

__all__ = ["InstallReport", "KL0Config", "PatchRegistry", "install_kl0", "parse_bool_env"]
