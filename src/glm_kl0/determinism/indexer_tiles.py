"""Make FP32 indexer.weights_proj sequence-length invariant via fixed 128-row tiles.

``PooledIndexer.forward`` computes ``F.linear(x.float(), self.weights_proj.weight.float())``
using ``F.linear`` directly rather than calling ``self.weights_proj(x)``. Because it bypasses
``nn.Linear.forward``, ``tiled.install(model, 'attn')`` does NOT tile ``weights_proj``.

At long rollout lengths (e.g. prompt ~2K + response 512, padded length > 2560), cuBLAS FP32
GEMM can pick a different kernel/split-K between full-sequence training (e.g. M=2688) and
single-tile decode (M=128) or changing capacity (M=2176..2688). A 1-ULP shift in indexer
weights occasionally flips a near-tie top-k pool boundary in ``pooled_indexer_topk``, causing
isolated ~1e-4 to 0.04 logprob mismatches (~1 in 2048 tokens) at R=512.

Patching ``PooledIndexer.forward`` (and using ``score_rows=None`` / 128-row tiling in
``dsa_cache.project``) ensures ``weights_proj`` executes identical ``[128, H]`` FP32 GEMMs
in prefill, decode, and training.
"""
from __future__ import annotations

import sys

import torch
from torch.nn import functional as F


def tiled_fp32_linear(x: torch.Tensor, weight: torch.Tensor, tile: int = 128) -> torch.Tensor:
    """Compute ``F.linear(x.float(), weight.float())`` in fixed ``tile``-row chunks."""
    n = x.shape[0]
    if n <= tile:
        return F.linear(x.float(), weight.float())
    assert n % tile == 0, f"Expected row count divisible by {tile}, got {n}"
    w_f = weight.float()
    return torch.cat([F.linear(xi.float(), w_f) for xi in x.split(tile, dim=0)], dim=0)


def install(tile: int = 128):
    """Patch PooledIndexer.forward and dsa_cache.project to tile weights_proj in 128-row chunks.

    Returns a callable that restores all modified attributes.
    """
    from slime_plugins.models.glm5_next import attention as glm_attn

    PooledIndexer = glm_attn.PooledIndexer
    restorers = []
    def _uninstall():
        while restorers:
            restorers.pop()()

    try:
        if not getattr(PooledIndexer, "_weights_tiled_installed", False):

            @torch.no_grad()
            def _tiled_indexer_forward(self, x, q, packed_seq_params, cp_group):
                index_q = self.wq_b(q).view(-1, self.heads, self.dim)
                index_k = self.k_norm(self.wk(x))
                weights = tiled_fp32_linear(x, self.weights_proj.weight, tile=tile) * (self.heads * self.dim) ** -0.5
                gates = (
                    F.linear(x, self.index_kpool_compress_gate)
                    if x.shape[0] <= tile
                    else torch.cat(
                        [F.linear(xi, self.index_kpool_compress_gate) for xi in x.split(tile, dim=0)],
                        dim=0,
                    )
                )
                cp_size = cp_group.size() if cp_group is not None else 1
                cp_rank = cp_group.rank() if cp_group is not None else 0
                if cp_size > 1:
                    pooled_inputs = glm_attn.gather_from_sequence_parallel_region(
                        torch.cat([index_k, gates], dim=-1), group=cp_group
                    )
                    index_k, gates = pooled_inputs.chunk(2, dim=-1)
                return glm_attn.pooled_indexer_topk(
                    index_q,
                    index_k,
                    weights,
                    gates,
                    self.index_kpool_compress_ape,
                    packed_seq_params.cu_seqlens_q,
                    self.topk,
                    self.pool_size,
                    query_start=cp_rank * x.shape[0],
                )

            orig_fwd = PooledIndexer.forward
            PooledIndexer._orig_forward = orig_fwd
            PooledIndexer.forward = _tiled_indexer_forward
            PooledIndexer._weights_tiled_installed = True

            def _restore_indexer():
                PooledIndexer.forward = orig_fwd
                PooledIndexer._weights_tiled_installed = False

            restorers.append(_restore_indexer)

        # Also patch dsa_cache.project and any already-loaded cache module aliases.
        for mod_name in ("dsa_cache", "glm_kl0.cache.dsa_cache"):
            try:
                mod = __import__(mod_name, fromlist=["project"])
            except ImportError:
                continue
            if getattr(mod, "_weights_tiled_installed", False):
                continue

            def _make_project(m):
                def _tiled_project(layer, x, *, kv_rows=None, score_rows=None):
                    idx = layer.indexer
                    latent = layer.q_a_layernorm(layer.q_a_proj(x))
                    q = layer.q_b_proj(latent).view(-1, layer.heads, layer.qk_dim)
                    kv_input = x if kv_rows is None else x[:kv_rows]
                    kv = layer.kv_a_layernorm(layer.kv_a_proj_with_mqa(kv_input))
                    wk, wv = layer.kv_b_proj.weight.view(
                        layer.heads, layer.qk_dim + layer.v_dim, layer.kv_rank
                    ).split((layer.qk_dim, layer.v_dim), dim=1)
                    q = torch.bmm(q.transpose(0, 1), wk).transpose(0, 1)
                    iq = idx.wq_b(latent).view(-1, idx.heads, idx.dim)
                    ik = idx.k_norm(idx.wk(kv_input))
                    # Always tile weights_proj in fixed 128-row chunks so decode (M=128) matches
                    # prefill/training (M=k*128) bit-for-bit!
                    weights = tiled_fp32_linear(x, idx.weights_proj.weight, tile=tile) * (idx.heads * idx.dim) ** -0.5
                    # Also tile index_kpool_compress_gate in fixed 128-row chunks (BF16 F.linear).
                    gates = (
                        F.linear(kv_input, idx.index_kpool_compress_gate)
                        if kv_input.shape[0] <= tile
                        else torch.cat(
                            [F.linear(xi, idx.index_kpool_compress_gate) for xi in kv_input.split(tile, dim=0)],
                            dim=0,
                        )
                    )
                    return dict(q=q, kv=kv, iq=iq, ik=ik, weights=weights, gates=gates), wv

                return _tiled_project

            new_proj = _make_project(mod)
            orig_proj = mod.project
            alias_specs = (
                ("compact", "project"),
                ("glm_kl0.cache.compact_dsa", "project"),
                ("batched_cache", "dsa_project"),
                ("glm_kl0.cache.batched_cache", "dsa_project"),
                ("batched_cache_v2", "dsa_project"),
                ("glm_kl0.cache.batched_cache_v2", "dsa_project"),
                ("graph_decode", "dsa_project"),
                ("glm_kl0.cache.graph_decode", "dsa_project"),
            )
            # Only snapshot & patch already-loaded alias modules (never eagerly import unloaded
            # modules after replacing mod.project, which would snapshot new_proj as original).
            alias_originals = []
            for alias_mod_name, attr in alias_specs:
                am = sys.modules.get(alias_mod_name)
                if am is not None and hasattr(am, attr):
                    alias_originals.append((am, attr, getattr(am, attr)))

            mod._orig_project = orig_proj
            mod.project = new_proj
            mod._weights_tiled_installed = True
            for am, attr, _ in alias_originals:
                setattr(am, attr, new_proj)

            def _restore_mod(m=mod, orig=orig_proj, patched=new_proj, aliases=alias_originals, specs=alias_specs):
                seen_restored = set()
                for am, attr, prev in aliases:
                    setattr(am, attr, prev)
                    seen_restored.add((id(am), attr))
                # Also restore any alias modules that were first imported after install().
                for alias_mod_name, attr in specs:
                    am = sys.modules.get(alias_mod_name)
                    if am is not None and (id(am), attr) not in seen_restored and getattr(am, attr, None) is patched:
                        setattr(am, attr, orig)
                m.project = orig
                m._weights_tiled_installed = False

            restorers.append(_restore_mod)
    except Exception:
        _uninstall()
        raise

    return _uninstall
