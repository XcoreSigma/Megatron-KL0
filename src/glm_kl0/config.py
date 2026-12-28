"""Central configuration for single-framework Megatron KL0 training and rollout."""
from __future__ import annotations

from dataclasses import dataclass
import os


def parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable consistently across all entrypoints.

    Treats "", "0", "false", "no", "off" (case-insensitive, whitespace-trimmed) as False,
    any other non-empty value as True, and unset variables as `default`.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


_flag = parse_bool_env


@dataclass(frozen=True)
class KL0Config:
    """Runtime toggles for strict train-inference KL0 and deterministic training."""

    # Deterministic DSA backward backend: "persistent" (recommended), "blocked", or "atomic".
    dsa_backward: str = "persistent"
    persistent_ctas: int = 132
    persistent_threads: int = 512
    persistent_workspace_mib: int = 1200
    check_dsa_indices: bool = True

    # KDA operator fix: disable FLA safe_gate prefix dependence with head_dim=128 specialization.
    causal_kda: bool = True

    # Stable DSA indexer scoring (128x128 FP32 tiles + stable argsort).
    stable_dsa_index: bool = True

    # Fixed 128-row projection tiling for length invariance.
    tiled_linear: bool = True
    tiled_mhc: bool = True
    tiled_router: bool = True
    tiled_indexer: bool = True
    disable_bf16_reduced_precision: bool = True

    # MoE deterministic row bucketing.
    # Recommended: train_pad="floor" (non-empty >=256, 128-multiple), rollout_pad="active" (non-empty >=128).
    train_moe_pad: str = "floor"
    rollout_moe_pad: str = "active"
    moe_capacity_rows: int = 2048

    # Training-side KL0 accelerators (P0 / P1 / Triton det_logprob).
    response_only_logprob: bool = True
    sparse_output_layer: bool = True
    triton_det_logprob: bool = True

    # P2 Rollout Decode Accelerators (Triton mHC / Triton DSA / Fast MoE Eval / Piecewise CUDA Graph).
    fast_mhc: bool = True
    fast_dsa: bool = True
    fast_moe_pad: bool = True
    piecewise_graph_decode: bool = True
    moe_mask_dummy: bool = True

    # Dual-cache Megatron incremental rollout.
    cache_tile: int = 128
    compact_decode: bool = True
    reuse_kda_bounds: bool = True

    # Optional cross-node Triton autotune pinning.
    triton_pin_mode: str = ""

    def validate(self) -> "KL0Config":
        if self.dsa_backward not in ("persistent", "blocked", "atomic"):
            raise ValueError(f"Unsupported dsa_backward: {self.dsa_backward}")
        if self.train_moe_pad not in ("fixed", "floor", "active", "bucket", "cap512", "native"):
            raise ValueError(f"Unsupported train_moe_pad: {self.train_moe_pad}")
        if self.rollout_moe_pad not in ("fixed", "floor", "active", "bucket", "cap512", "native"):
            raise ValueError(f"Unsupported rollout_moe_pad: {self.rollout_moe_pad}")
        if self.cache_tile <= 0:
            raise ValueError(f"cache_tile must be positive, got {self.cache_tile}")
        if self.moe_capacity_rows <= 0:
            raise ValueError(f"moe_capacity_rows must be positive, got {self.moe_capacity_rows}")
        return self

    @classmethod
    def from_env(cls) -> "KL0Config":
        return cls(
            dsa_backward=os.getenv("DSA_BACKEND", os.getenv("MODE", "persistent")),
            persistent_ctas=int(os.getenv("PERSISTENT_CTAS", "132")),
            persistent_threads=int(os.getenv("PERSISTENT_THREADS", "512")),
            persistent_workspace_mib=int(os.getenv("PERSISTENT_WORKSPACE_MIB", "1200")),
            check_dsa_indices=_flag("CHECK_DSA_INDICES", True),
            causal_kda=_flag("CAUSAL_DIAG", True),
            stable_dsa_index=_flag("STABLE_IX", True),
            tiled_linear=_flag("TILED", True),
            tiled_mhc=_flag("MHC_TILES", True),
            tiled_router=_flag("ROUTER_TILES", True),
            tiled_indexer=_flag("INDEXER_TILES", True),
            disable_bf16_reduced_precision=_flag("NO_BF16_RED", True),
            train_moe_pad=os.getenv("TRAIN_PAD", "floor"),
            rollout_moe_pad=os.getenv("MOE_PAD", "active"),
            moe_capacity_rows=int(os.getenv("EXPERT_ROWS", "2048")),
            response_only_logprob=_flag("RESP_ONLY_LP", True),
            sparse_output_layer=_flag("SPARSE_OUTPUT", True),
            triton_det_logprob=_flag("DET_TRITON_LP", True),
            fast_mhc=_flag("P2_OPT", True),
            fast_dsa=_flag("P2_OPT", True),
            fast_moe_pad=_flag("FAST_MOE_PAD", True),
            piecewise_graph_decode=_flag("P2_GRAPH", True),
            moe_mask_dummy=_flag("MOE_MASK_DUMMY", True),
            cache_tile=int(os.getenv("TILE", "128")),
            compact_decode=_flag("FAST", True),
            reuse_kda_bounds=_flag("REUSE_BOUNDS", True),
            triton_pin_mode=os.getenv("PIN", ""),
        ).validate()
