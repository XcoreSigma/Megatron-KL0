"""glm_kl0: Single-framework Megatron strict KL0, deterministic backward, and dual-cache rollout."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from glm_kl0.config import KL0Config, parse_bool_env

__all__ = ["KL0Config", "install_kl0", "parse_bool_env"]


def install_kl0(
    model,
    config: Optional[KL0Config] = None,
    *,
    kda_cache_dir: Optional[Path] = None,
    pin_config_dir: Optional[Path] = None,
) -> dict:
    """Install all enabled operator patches and KL0 guards onto a Megatron GLM-5.3-Flash model.

    Does not modify upstream slime / Megatron / FLA / TileLang source files on disk.
    """
    import torch

    cfg = (config or KL0Config.from_env()).validate()
    installed = {}

    if cfg.disable_bf16_reduced_precision:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        installed["bf16_reduced_precision_reduction"] = False

    if cfg.triton_pin_mode:
        from glm_kl0.determinism.triton_pin import install as install_pin

        install_pin(cfg.triton_pin_mode, config_dir=pin_config_dir)
        installed["triton_pin"] = cfg.triton_pin_mode

    # 1. Operator patches
    if cfg.dsa_backward != "atomic":
        from slime_plugins.models.glm5.ops import sparse_mla

        if cfg.dsa_backward == "persistent":
            from glm_kl0.ops.persistent_dsa import persistent

            def _persistent_bwd(*args, **kwargs):
                kwargs.setdefault("ctas", cfg.persistent_ctas)
                kwargs.setdefault("threads", cfg.persistent_threads)
                kwargs.setdefault("workspace_mib", cfg.persistent_workspace_mib)
                kwargs.setdefault("check_indices", cfg.check_dsa_indices)
                return persistent(*args, **kwargs)

            new_kernel = _persistent_bwd
        else:
            from glm_kl0.ops.blocked_dsa import blocked

            new_kernel = blocked

        existing_bwd = getattr(sparse_mla, "sparse_mla_bwd", None)
        rebind = getattr(existing_bwd, "_glm_kl0_rebind", None)
        if callable(rebind):
            rebind(new_kernel)
        else:
            sparse_mla.sparse_mla_bwd = new_kernel
        installed["dsa_backward"] = cfg.dsa_backward

    if cfg.causal_kda:
        from glm_kl0.ops.causal_kda import install as install_kda

        target_dir = Path(kda_cache_dir) if kda_cache_dir is not None else Path.cwd() / ".kda_cache"
        target_dir.mkdir(parents=True, exist_ok=True)
        install_kda(target_dir)
        installed["causal_kda"] = str(target_dir)

    if cfg.stable_dsa_index:
        if cfg.fast_dsa:
            from glm_kl0.ops.fast_dsa import install as install_fast_dsa

            install_fast_dsa()
            installed["stable_dsa_index"] = "triton_fast_dsa"
        else:
            from glm_kl0.ops.sparse_order import install as install_sparse_order

            install_sparse_order()
            installed["stable_dsa_index"] = "sparse_order"

    if cfg.tiled_indexer:
        from glm_kl0.determinism.indexer_tiles import install as install_indexer_tiles

        install_indexer_tiles(tile=cfg.cache_tile)
        installed["tiled_indexer"] = True

    # 2. Numerical alignment & training optimizations
    if cfg.tiled_linear:
        from glm_kl0.determinism.tiled import install as install_tiled

        install_tiled(model, "attn")
        if cfg.sparse_output_layer:
            install_tiled(model, "mlp")
        else:
            install_tiled(model, "rest")
        installed["tiled_linear"] = True

    if cfg.sparse_output_layer:
        from glm_kl0.determinism.sparse_output import install as install_sparse_output

        install_sparse_output(model, tile=cfg.cache_tile)
        installed["sparse_output_layer"] = True

    if cfg.tiled_mhc:
        if cfg.fast_mhc:
            from glm_kl0.determinism.fast_mhc import install as install_fast_mhc

            install_fast_mhc()
            installed["tiled_mhc"] = "triton_fast_mhc"
        else:
            from glm_kl0.determinism.mhc_tiles import install as install_mhc

            install_mhc()
            installed["tiled_mhc"] = "mhc_tiles"

    if cfg.tiled_router:
        from glm_kl0.determinism.router_tiles import install as install_router

        install_router(model)
        installed["tiled_router"] = True

    if cfg.moe_capacity_rows > 0:
        if cfg.fast_moe_pad:
            from glm_kl0.determinism.fast_moe_pad import install_fast as install_moe
        else:
            from glm_kl0.determinism.fixed_moe import install as install_moe

        install_moe(
            model,
            cfg.moe_capacity_rows,
            train_mode=cfg.train_moe_pad,
            eval_mode=cfg.rollout_moe_pad,
        )
        installed["moe_pad"] = dict(
            train=cfg.train_moe_pad,
            rollout=cfg.rollout_moe_pad,
            capacity=cfg.moe_capacity_rows,
            fast_eval=cfg.fast_moe_pad,
        )

    if cfg.response_only_logprob:
        from glm_kl0.determinism.resp_logprob import install as install_resp_lp

        install_resp_lp(use_triton=cfg.triton_det_logprob)
        installed["response_only_logprob"] = True
        installed["triton_det_logprob"] = cfg.triton_det_logprob

    return installed
