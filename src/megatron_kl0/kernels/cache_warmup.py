"""Leader-first kernel precompilation to eliminate multi-rank cold-start compilation storms.

On multi-GPU nodes sharing a fingerprinted cache (either persistent ``reuse`` or a
single-run ``isolated`` cache), running all 8 ranks concurrently through the first
TileLang / DeepGEMM / Triton JIT compilation saturates host CPUs and causes 8x
redundant compilation.

``precompile_kl0_kernels`` compiles the exact deterministic kernels once on the local
node leader (``local_rank == 0``), synchronizes via ``torch.distributed.barrier()``,
and lets peer ranks hit warm disk caches immediately. It uses zero-filled scratch
tensors only and never mutates model parameters or RNG state.
"""
from __future__ import annotations

import os
import time
from typing import Any

from megatron_kl0.config import KL0Config, KL0_LEADER_PRECOMPILE_ENV, parse_bool_env
from megatron_kl0.integrations.megatron import get_te_grouped_mlp_cls


def _resolve_local_leader() -> tuple[bool, bool]:
    """Return ``(is_local_leader, is_distributed)``."""
    is_dist = False
    rank = 0
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            is_dist = True
            rank = dist.get_rank()
    except Exception:
        pass

    env_local = os.getenv("LOCAL_RANK", "").strip()
    if env_local.isdigit():
        return int(env_local) == 0, is_dist
    try:
        import torch

        cuda_mod = getattr(torch, "cuda", None)
        if is_dist and cuda_mod is not None and cuda_mod.is_available():
            n_dev = max(1, cuda_mod.device_count())
            return (rank % n_dev) == 0, is_dist
    except Exception:
        pass
    return rank == 0, is_dist


def _model_cuda_device(model: Any) -> Any:
    if model is None:
        return None
    try:
        import torch

        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is None or not cuda_mod.is_available():
            return None
    except Exception:
        return None
    params_fn = getattr(model, "parameters", None)
    if not callable(params_fn):
        return None
    try:
        for p in params_fn():
            if isinstance(p, torch.Tensor) and p.is_cuda:
                return p.device
    except Exception:
        return None
    return None


def _extract_moe_shapes(model: Any) -> tuple[int, int, int, int] | None:
    """Return ``(local_e, h_in, fc1_out, h_out)`` for the first BF16 TEGroupedMLP."""
    import torch

    try:
        te_cls = get_te_grouped_mlp_cls()
    except Exception:
        return None
    modules_fn = getattr(model, "modules", None)
    if not callable(modules_fn):
        return None
    for mod in modules_fn():
        if not isinstance(mod, te_cls):
            continue
        lin1 = getattr(mod, "linear_fc1", None)
        lin2 = getattr(mod, "linear_fc2", None)
        if lin1 is None or lin2 is None:
            continue
        try:
            w1s = lin1._get_weight_tensors() if hasattr(lin1, "_get_weight_tensors") else None
            w2s = lin2._get_weight_tensors() if hasattr(lin2, "_get_weight_tensors") else None
        except Exception:
            continue
        if not w1s or not w2s:
            continue
        w1 = w1s[0]
        w2 = w2s[0]
        if w1.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16 and w1.ndim == 2 and w2.ndim == 2:
            return len(w1s), int(w1.shape[1]), int(w1.shape[0]), int(w2.shape[0])
    return None


def _extract_dsa_spec(model: Any) -> dict[str, int] | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    topk = getattr(cfg, "dsa_topk", None) or getattr(cfg, "index_topk", None)
    n_heads = getattr(cfg, "num_attention_heads", None)
    if not topk or not n_heads:
        return None
    # Verify model actually has a DSA attention layer before compiling TileLang DSA kernels.
    modules_fn = getattr(model, "modules", None)
    has_dsa = False
    if callable(modules_fn):
        for mod in modules_fn():
            if hasattr(mod, "indexer") or type(mod).__name__ in ("DSAAttention", "MLASelfAttention"):
                has_dsa = True
                break
    if not has_dsa:
        return None
    d_nope = int(getattr(cfg, "kv_lora_rank", 512) or 512)
    d_rope = int(getattr(cfg, "qk_pos_emb_head_dim", 64) or 64)
    return {
        "heads": int(n_heads),
        "d": d_nope,
        "d_tail": d_rope,
        "topk": int(topk),
    }


def _precompile_tilelang_dsa(spec: dict[str, int], cfg: KL0Config, device: Any) -> list[str]:
    import torch

    compiled: list[str] = []
    heads = spec["heads"]
    d = spec["d"]
    d_tail = spec["d_tail"]
    topk = spec["topk"]
    with torch.cuda.device(device):
        try:
            from slime_plugins.models.glm5.ops.tilelang_sparse_mla_fwd import (
                tilelang_sparse_mla_fwd,
            )

            tilelang_sparse_mla_fwd(heads, d, d_tail, topk, kv_group=1, sm_scale=None, is_causal=True)
            compiled.append(f"tilelang_sparse_mla_fwd(h={heads},d={d},tail={d_tail},topk={topk})")
        except Exception:
            pass

        if cfg.dsa_backward == "persistent":
            try:
                from slime_plugins.models.glm5.ops.tilelang_sparse_mla_bwd import (
                    postprocess,
                    preprocess,
                )
                from megatron_kl0.kernels.persistent_bwd import persistent_bwd

                preprocess(heads, d)
                postprocess(d, heads)
                persistent_bwd(
                    heads,
                    d,
                    d_tail,
                    topk,
                    1,
                    None,
                    True,
                    True,
                    threads=cfg.persistent_threads,
                )
                compiled.append(f"tilelang_persistent_bwd(h={heads},d={d},topk={topk},t={cfg.persistent_threads})")
            except Exception:
                pass
    return compiled


def _precompile_deepgemm_masked(
    shapes: tuple[int, int, int, int],
    device: Any,
) -> list[str]:
    import torch

    compiled: list[str] = []
    local_e, h_in, fc1_out, h_out = shapes
    ffn = fc1_out // 2
    if fc1_out != 2 * ffn:
        return compiled
    try:
        import deep_gemm
    except Exception:
        return compiled

    with torch.cuda.device(device), torch.no_grad():
        w1 = torch.zeros((local_e, fc1_out, h_in), dtype=torch.bfloat16, device=device)
        w2 = torch.zeros((local_e, h_out, ffn), dtype=torch.bfloat16, device=device)
        masked_m = torch.zeros((local_e,), dtype=torch.int32, device=device)
        for max_m, expected_m in ((64, 4), (128, 8)):
            x1 = torch.zeros((local_e, max_m, h_in), dtype=torch.bfloat16, device=device)
            o1 = torch.empty((local_e, max_m, fc1_out), dtype=torch.bfloat16, device=device)
            x2 = torch.zeros((local_e, max_m, ffn), dtype=torch.bfloat16, device=device)
            o2 = torch.empty((local_e, max_m, h_out), dtype=torch.bfloat16, device=device)
            deep_gemm.m_grouped_bf16_gemm_nt_masked(x1, w1, o1, masked_m, expected_m)
            deep_gemm.m_grouped_bf16_gemm_nt_masked(x2, w2, o2, masked_m, expected_m)
            compiled.append(f"deepgemm_masked(e={local_e},m={max_m},h={h_in},ffn={ffn})")
        contig_fn = getattr(deep_gemm, "m_grouped_bf16_gemm_nt_contiguous", None)
        if callable(contig_fn):
            m_contig = 128
            ids = torch.zeros((m_contig,), dtype=torch.int32, device=device)
            xc1 = torch.zeros((m_contig, h_in), dtype=torch.bfloat16, device=device)
            oc1 = torch.empty((m_contig, fc1_out), dtype=torch.bfloat16, device=device)
            xc2 = torch.zeros((m_contig, ffn), dtype=torch.bfloat16, device=device)
            oc2 = torch.empty((m_contig, h_out), dtype=torch.bfloat16, device=device)
            contig_fn(xc1, w1, oc1, ids)
            contig_fn(xc2, w2, oc2, ids)
            compiled.append(f"deepgemm_contig(e={local_e},h={h_in},ffn={ffn})")
        torch.cuda.synchronize(device)
    return compiled


def precompile_kl0_kernels(
    model: Any,
    cfg: KL0Config,
    *,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Leader-first kernel precompilation with explicit timing accounting.

    Returns a summary dict containing ``enabled``, ``is_leader``, ``precompile_ms``,
    ``barrier_ms``, ``subsystems_ms``, and ``compiled``.
    """
    use_precompile = parse_bool_env(KL0_LEADER_PRECOMPILE_ENV, True) if enabled is None else bool(enabled)
    if not use_precompile:
        return {
            "enabled": False,
            "is_leader": False,
            "precompile_ms": 0.0,
            "barrier_ms": 0.0,
            "subsystems_ms": {},
            "compiled": [],
        }

    device = _model_cuda_device(model)
    if device is None:
        return {
            "enabled": True,
            "skipped": "no_cuda_model",
            "is_leader": False,
            "precompile_ms": 0.0,
            "barrier_ms": 0.0,
            "subsystems_ms": {},
            "compiled": [],
        }

    is_leader, is_dist = _resolve_local_leader()
    t_total0 = time.perf_counter()
    subsystems_ms: dict[str, float] = {}
    compiled: list[str] = []

    if is_leader:
        dsa_spec = _extract_dsa_spec(model)
        if dsa_spec is not None:
            t0 = time.perf_counter()
            compiled.extend(_precompile_tilelang_dsa(dsa_spec, cfg, device))
            subsystems_ms["tilelang_dsa_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if cfg.moe_expert_gemm == "deepgemm":
            moe_shapes = _extract_moe_shapes(model)
            if moe_shapes is not None:
                t0 = time.perf_counter()
                compiled.extend(_precompile_deepgemm_masked(moe_shapes, device))
                subsystems_ms["deepgemm_masked_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    precompile_ms = (time.perf_counter() - t_total0) * 1000.0

    barrier_ms = 0.0
    if is_dist:
        import torch.distributed as dist

        tb0 = time.perf_counter()
        dist.barrier()
        barrier_ms = (time.perf_counter() - tb0) * 1000.0

    return {
        "enabled": True,
        "is_leader": is_leader,
        "precompile_ms": round(precompile_ms, 2),
        "barrier_ms": round(barrier_ms, 2),
        "subsystems_ms": subsystems_ms,
        "compiled": compiled,
    }


__all__ = ["precompile_kl0_kernels"]
