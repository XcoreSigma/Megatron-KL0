# Architecture & KL0 Design Notes

## Overview

```text
                Shared Megatron Weights (BF16, EP4)
                                │
                 ┌──────────────┴──────────────┐
                 │                             │
      Rollout Sampling (eval)         Slime Training (train)
      - P2-b Piecewise CUDA Graph     - Full-sequence forward
        or P2-a BatchedDualRolloutV2  - Persistent CTA DSA bwd
        or CompactDSA + KdaRollout    - TRAIN_PAD=floor (>=256)
      - MOE_PAD=active (>=128)        - P0+P1 Sparse output_layer
      - MOE_MASK_DUMMY=1 slice        - Triton det_logprob (or LP_CHUNK=1)
                 │                             │
                 └──────── Strict KL0 ─────────┘
             (0 bit diff in FP32 logprobs & logits)
```

## Patch Lifecycle & Presets

- **Centralized Installer (`glm_kl0.install_kl0`)**:
  - Mounts all enabled operator/determinism patches in-memory without touching upstream Megatron-LM, `slime`, FLA, or TileLang files on disk.
  - Returns an `InstallReport` (a `dict` subclass) backed by `PatchRegistry` (`src/glm_kl0/patch_registry.py`), supporting LIFO restoration via `report.uninstall()` or context-manager usage (`with install_kl0(model, cfg) as report:`).
  - Automatically preserves any attached `sparse_mla.sparse_mla_bwd` call observer (`attach_dsa_bwd_observer`) via `_glm_kl0_rebind`.
- **Two Explicit Presets (`KL0Config.preset` / `KL0_PRESET`)**:
  - `p2` (default): Fastest strict KL0 (`fast_mhc=True`, `fast_dsa=True`, `fast_moe_pad=True`, `triton_det_logprob=True`, `piecewise_graph_decode=True`, `moe_mask_dummy=True`, `rollout_backend="piecewise_graph"`).
  - `compat`: Bit-exact match to the historical `train-rows/floor` reference trajectory (`mhc_tiles`, `sparse_order`, `fixed_moe`, chunked `LP_CHUNK=1` logprob, sequential `CompactDSA` + `KdaRollout`).

## Root Causes Solved

1. **DSA Backward Nondeterminism (`ops/persistent_bwd.py`, `ops/persistent_dsa.py`)**
   - Stock TileLang Sparse MLA backward uses atomic accumulation into `dKV`, causing step-0 gradient divergence.
   - `persistent_bwd` assigns each persistent CTA a private FP32 accumulation plane (`width = min(ctas, s, workspace_cap)`), followed by fixed-order Triton reduction `_reduce_in_order`.
   - With `ctas=132, threads=512, workspace_mib=1200`, it is both bit-exact repeatable and ~2× faster than native Atomic at seqlen 4096.

2. **KDA Prefix-Length Dependence (`ops/causal_kda.py`)**
   - FLA's `safe_gate` fast path rescales using chunk-midpoint/tail cumulative gates that shift as sequence length grows, causing finite-precision drift on earlier positions.
   - Switching to FLA's token-parallel diagonal block path (`safe_gate=False`, compile-time `BK=128` specialization) eliminates prefix dependence at negligible cost (+3.9 ms/step).

3. **DSA Indexer Drift on Long Contexts (`ops/sparse_order.py`, `ops/fast_dsa.py`, `determinism/indexer_tiles.py`)**
   - Unaligned scoring GEMMs and unstable tie-breaking alter selected top-k indices between prefill and decode when pool count exceeds 512.
   - `PooledIndexer.forward` also calls `F.linear` directly on `weights_proj` and `index_kpool_compress_gate`, bypassing `tiled.install`.
   - `indexer_tiles.py` enforces 128-row tiling on `weights_proj` and `index_kpool_compress_gate`; `fast_dsa.py` computes batch/length-invariant IEEE FP32 Triton scores (52× faster than PyTorch einsum) with `argsort(..., stable=True)`.

4. **Projection & Normalization Shape Dependence (`determinism/tiled.py`, `mhc_tiles.py`, `fast_mhc.py`, `router_tiles.py`)**
   - Varying M-dimension across prefill vs. decode changes cuBLAS / RMSNorm / FP32 linear accumulation order.
   - Two-sided 128-row tiling aligns Attention Linears, Dense MLP, `output_layer`, FP32 mHC pre-projection, and FP32 MoE router gating.
   - `fast_mhc.py` fuses the 20-iteration Sinkhorn loop and 4-stream combine/mix into single Triton launches (6.5× faster) with exact row independence across train and eval.
   - `dynamic_rows.py` is retained as an alternative that pads only during decode when total response budget is known.

5. **MoE Expert Row Alignment (`determinism/fixed_moe.py`, `determinism/fast_moe_pad.py`)**
   - Native unpadded `TEGroupedMLP` causes logprob mismatches during rollout.
   - Rollout uses `MOE_PAD=active` (skip empty experts, round non-empty up to 128-multiples); training uses `TRAIN_PAD=floor` (non-empty `>=256`, 128-multiple, avoiding FC2 `dgrad` mismatch at 128-row groups on H200).
   - `fast_moe_pad.py` eliminates autograd and `sizes.tolist()` D2H sync overhead on the eval decode path while preserving `ROW_STATS` telemetry when enabled.

6. **Logprob & Output-Layer Training Acceleration (`determinism/resp_logprob.py`, `determinism/sparse_output.py`, `determinism/det_logprob.py`)**
   - **P0 (`resp_logprob.py`)**: Slices logits to response rows only and skips redundant TP=1 `_maybe_all_reduce`, cutting 2K+16 training latency from 2,472.4 ms to 450.1 ms.
   - **P1 (`sparse_output.py`)**: Executes `output_layer` only on 128-row tiles overlapping response logit positions (skipping 77%–91% of tiles), dropping 2K+16 training to 391.6 ms with 100% bit-exact parity vs `train-rows/floor`.
   - **P0+ (`det_logprob.py`)**: Batch-size-invariant Triton logprob + entropy kernel drops 2K+16 training to 379.5 ms and 2K+512 to 405.2 ms (~1.21× native Megatron).

7. **Dual-Cache Incremental & Piecewise CUDA-Graphed Rollout (`cache/compact_dsa.py`, `cache/kda_cache.py`, `cache/batched_cache_v2.py`, `cache/graph_decode.py`)**
   - **DSA**: Caches compressed KV, indexer keys, gates, and completed pool summaries; P2-a packs `B_local <= 128` live tokens into a single 128-row tile with a single batched TileLang `sparse_mla_fwd` launch.
   - **KDA**: Commits FP32 recurrent state strictly at 64-token chunk boundaries (`IS_VARLEN=True`, `safe_gate=False`) and replays only the bounded incomplete tail (`<64` rows) with short-conv history.
   - **P2-b (`graph_decode.py`)**: Captures 6 static body CUDA graphs (separate `body_pool`) plus per-`(layer, seg_len, has_state)` KDA replay/commit graphs (separate `kda_pool`), keeping dynamic EP MoE all-to-all and DSA attention eager between graph segments. During `_capture_graph`, FLA's 4-slot `@tensor_cache` is temporarily disabled (`FLA_DISABLE_TENSOR_CACHE=True`) and `maxsize=None`-cached `cu_seqlens` / `cu_seqlens_cpu` / `chunk_indices` are passed explicitly so graph replays remain valid across `optimizer.step()` updates.

## Known Architectural Assumptions

- `PiecewiseGraphDecoder` (`cache/graph_decode.py`) currently expects the verified 4-layer GLM-5.3-Flash layout (3 KDA layers + 1 DSA/MoE layer, `assert len(self.layers) == 4`) and fixed `B_local <= tile` (`tile=128`) synchronous decode batches.
- Generalizing piecewise graph segmentation to 45-layer checkpoints and dynamic continuous-batching EOS handling are planned follow-ups.
