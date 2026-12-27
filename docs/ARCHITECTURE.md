# Architecture & KL0 Design Notes

## Overview

```text
              Shared Megatron Weights (BF16, EP4)
                             │
              ┌──────────────┴──────────────┐
              │                             │
      Rollout Sampling (eval)       Slime Training (train)
      - CompactDSA KV Cache         - Full-sequence forward
      - KDA 64-row Boundary Cache   - Persistent CTA DSA bwd
      - MOE_PAD=active (>=128)      - TRAIN_PAD=floor (>=256)
      - Single-token decode         - Response-only LP_CHUNK=1
              │                             │
              └──────── Strict KL0 ─────────┘
             (0 bit diff in FP32 logprobs & logits)
```

## Root Causes Solved

1. **DSA Backward Nondeterminism (`ops/persistent_bwd.py`, `ops/persistent_dsa.py`)**
   - Stock TileLang Sparse MLA backward uses atomic accumulation into `dKV`, causing step-0 gradient divergence.
   - `persistent_bwd` assigns each persistent CTA a private FP32 accumulation plane (`width = min(ctas, s, workspace_cap)`), followed by fixed-order Triton reduction `_reduce_in_order`.
   - With `ctas=132, threads=512, workspace_mib=1200`, it is both bit-exact repeatable and ~2× faster than native Atomic at seqlen 4096.

2. **KDA Prefix-Length Dependence (`ops/causal_kda.py`)**
   - FLA's `safe_gate` fast path rescales using chunk-midpoint/tail cumulative gates that shift as sequence length grows, causing finite-precision drift on earlier positions.
   - Switching to FLA's token-parallel diagonal block path (`safe_gate=False`, compile-time `BK=128` specialization) eliminates prefix dependence at negligible cost (+3.9 ms/step).

3. **DSA Indexer Drift on Long Contexts (`ops/sparse_order.py`)**
   - Unaligned scoring GEMMs and unstable tie-breaking alter selected top-k indices between prefill and decode when pool count exceeds 512.
   - `sparse_order.py` enforces fixed 128×128 FP32 scoring tiles and `argsort(..., stable=True)`.

4. **Projection & Normalization Shape Dependence (`determinism/tiled.py`, `mhc_tiles.py`, `router_tiles.py`)**
   - Varying M-dimension across prefill vs. decode changes cuBLAS / RMSNorm / FP32 linear accumulation order.
   - Two-sided 128-row tiling aligns Attention Linears, Dense MLP, `output_layer`, FP32 mHC pre-projection, and FP32 MoE router gating.
   - `dynamic_rows.py` is retained as an alternative that pads only during decode to preserve untiled training trajectories when total response budget is known.

5. **MoE Expert Row Alignment (`determinism/fixed_moe.py`)**
   - Native unpadded `TEGroupedMLP` causes 229/243 logprob mismatches during rollout.
   - Rollout uses `MOE_PAD=active`: skips empty experts and rounds non-empty experts up to 128-multiples.
   - Training uses `TRAIN_PAD=floor`: skips empty experts and pads non-empty experts to `>=256` (128-multiple), avoiding FC2 `dgrad` divergence observed at 128-row groups on H200 while reducing expert compute by 68.4% and peak VRAM by 5.28 GiB/GPU.

6. **Logprob Reduction & Training Overhead (`determinism/resp_logprob.py`)**
   - Single-row `LP_CHUNK=1` aligns training `log_softmax` reduction geometry with 1-token decode.
   - Running `LP_CHUNK=1` over the entire prompt+padding+response sequence triggered 15,232 redundant `all_reduce` calls (even at TP=1) and ~2.02 s of Python/autograd overhead.
   - Slicing to valid response rows before `calculate_log_probs_and_entropy` drops training median latency from 2,472.4 ms to 450.1 ms (1.46× native Megatron 308.3 ms) with 64/64 bit-exact `grad_norm`.

7. **Dual-Cache Incremental Rollout (`cache/compact_dsa.py`, `cache/kda_cache.py`)**
   - **DSA**: Caches compressed KV, indexer keys, gates, and completed pool summaries; decodes 1 live token padded to 128 rows.
   - **KDA**: Direct step-by-step recurrence diverges from chunked forward due to rounding order; instead commits FP32 recurrent state strictly at 64-token chunk boundaries and replays only the bounded incomplete tail (`<64` rows) along with short-conv history.
