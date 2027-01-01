"""Unified Megatron training and inference for bit-exact on-policy RL."""
from __future__ import annotations

from megatron_kl0.config import (
    COMPAT_MOE_DISPATCHER,
    COMPAT_MOE_EXPERT_GEMM,
    DEFAULT_MOE_DISPATCHER,
    DEFAULT_MOE_EXPERT_GEMM,
    KL0Config,
    VALID_CACHE_MODES,
    VALID_DEEPGEMM_CACHE_MODES,
    VALID_MOE_DISPATCHERS,
    VALID_MOE_EXPERT_GEMMS,
    compute_cache_fingerprint,
    configure_deepgemm_jit_cache,
    configure_kl0_caches,
    extract_model_cache_signature,
    megatron_dispatcher_args,
    parse_bool_env,
)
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
    "COMPAT_MOE_DISPATCHER",
    "COMPAT_MOE_EXPERT_GEMM",
    "DEFAULT_MOE_DISPATCHER",
    "DEFAULT_MOE_EXPERT_GEMM",
    "InstallReport",
    "KL0Config",
    "KL0Engine",
    "PatchRegistry",
    "RolloutRequest",
    "RuntimeContext",
    "VALID_CACHE_MODES",
    "VALID_DEEPGEMM_CACHE_MODES",
    "VALID_MOE_DISPATCHERS",
    "VALID_MOE_EXPERT_GEMMS",
    "__version__",
    "compute_cache_fingerprint",
    "configure_deepgemm_jit_cache",
    "configure_kl0_caches",
    "extract_model_cache_signature",
    "install_kl0",
    "make_request_seed",
    "megatron_dispatcher_args",
    "parse_bool_env",
    "reset_cpu_sync_group",
]
