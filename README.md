# glm-kl0

Single-framework Megatron strict **KL0** (bit-exact train-inference alignment), **deterministic backward**, and **dual-cache incremental rollout** for **GLM-5.3-Flash** (KDA + DSA + MoE) on H200.

All operator patches and KL0 guards are implemented as standalone, non-invasive Python modules mounted at runtime — no upstream modifications to Megatron-LM, `slime`, FLA, or TileLang source trees are required.

## Verified Results (H200 × 4, 4-Layer Real HF Weights, BF16, EP4)

| Dimension | Verified Result | Reference |
|---|---|---|
| **Strict KL0 (Short & Long)** | 16 steps × 2K+16 (**1,024/1,024**), 3 steps × 2K+512 (**6,144/6,144**), and batched decode `R=512..1024, B=4..64` (**59,392/59,392**): **0** FP32 logprob mismatches, **max FP64 KL = 0.0** | [train_accel.md](docs/reports/train_accel.md), [e2e_bench.md](docs/reports/e2e_bench.md) |
| **Backward Determinism** | **64 / 64** per-rank training records bit-exact (main grads, updated params, Adam state) across independent runs & P0+P1 vs `floor` 16-step full audit | [train_rows.md](docs/reports/train_rows.md), [train_accel.md](docs/reports/train_accel.md) |
| **Variable-Length & Rank Swap** | 12 staggered requests (prompt 2,043–2,177, response 9–32), **243 / 243** KL0, 12/12 rank-swapped replays identical | [train_rows.md](docs/reports/train_rows.md) |
| **DSA Persistent CTA Backward** | 4096 synthetic input: **25.55 ms** vs. native nondeterministic Atomic **51.86 ms** (**~2× faster**, bit-exact repeatable) | [dsa_persistent_bwd.md](docs/reports/dsa_persistent_bwd.md) |
| **Batched Dual-Cache Rollout** | Single-seq cache **44.1 → 116.9 tok/s** (**2.65×**); `BatchedDualRollout` (`B_local≤128` in 1 tile) scales to **1,151.8 tok/s** at `R=512, B=64` (**~9.8×** vs sequential) with **0/59,392** KL0 diffs | [e2e_bench.md](docs/reports/e2e_bench.md) |
| **Train-Side P0 + P1 + Triton** | **2K+16**: `2,472.4 → 391.6 ms` (**6.31×**, P0+P1 100% bit-exact vs `floor`, 91.4% `output_layer` tiles skipped; **379.5 ms / 1.21× native** with Triton `det_logprob`). **2K+512**: `790.6 → 438.2 ms` (**1.80×**, **1.26× native**) | [train_accel.md](docs/reports/train_accel.md) |
| **E2E vs Megatron + SGLang** | On 4×H200 (`R=512, B=64`): Shared Megatron KL0 **975.9 tok/s** (`33.6s`) vs SGLang `TP=4` non-det + Native (`5.81s`, 0-sync, `5.78×`) and SGLang `TP=4 --det` + Native (`11.67s`, 0-sync, `2.88×`) | [e2e_bench.md](docs/reports/e2e_bench.md) |

## Repository Structure

```text
glm-kl0/
├── src/glm_kl0/
│   ├── config.py                  # Central KL0Config dataclass (env-configurable)
│   ├── __init__.py                # One-call runtime installer: install_kl0(model, cfg)
│   ├── ops/                       # Operator patches & deterministic kernels
│   │   ├── persistent_bwd.py      # TileLang Persistent CTA Sparse MLA backward kernel
│   │   ├── persistent_dsa.py      # PyTorch wrapper, index validation & workspace mgmt
│   │   ├── blocked_dsa.py         # Ordered Triton reduction + blocked DSA reference
│   │   ├── private_bwd.py         # Blocked DSA TileLang kernel (reference)
│   │   ├── causal_kda.py          # FLA KDA prefix-causal fix (head_dim=128 specialization)
│   │   └── sparse_order.py        # Fixed 128x128 FP32 DSA indexer scoring & stable argsort
│   ├── determinism/               # Numerical alignment guards & training optimizations
│   │   ├── fixed_moe.py           # Deterministic MoE bucketing (active / floor) + Pack/Unpack
│   │   ├── tiled.py               # 128-row tiled Linear / Dense MLP / output_layer
│   │   ├── mhc_tiles.py           # 128-row tiled FP32 mHC projection
│   │   ├── router_tiles.py        # 128-row tiled FP32 MoE router gating
│   │   ├── indexer_tiles.py       # 128-row tiled FP32 DSA indexer weights_proj & compress_gate
│   │   ├── resp_logprob.py        # P0: Response-only LP_CHUNK=1 logprob + TP=1 all_reduce skip
│   │   ├── sparse_output.py       # P1: Sparse active-tile output_layer (skips 77%-91% tiles)
│   │   ├── det_logprob.py         # P0+: Batch-size-invariant Triton logprob + entropy kernel
│   │   ├── dynamic_rows.py        # Optional decode-only row matching control
│   │   └── triton_pin.py          # Cross-node Triton autotune choice pinning
│   ├── cache/                     # Dual-cache Megatron incremental rollout
│   │   ├── dsa_cache.py           # DSA KV cache base
│   │   ├── compact_dsa.py         # Single-live-token CompactDSA decode
│   │   ├── batched_cache.py       # BatchedDualRollout (packs B_local<=128 into 1 decode tile)
│   │   ├── dsa_pools.py           # Incremental DSA index pool selection
│   │   ├── kda_cache.py           # KDA 64-token block-boundary state & short-conv cache
│   │   └── sampling.py            # Rollout context & shadow check helpers
│   ├── runtime/                   # Distributed training, flex rollout, online GRPO & ckpt
│   └── bench/                     # CUDA event / CUPTI profiling & KL0 ablation analysis
├── scripts/                       # Launch scripts for 4L HF KL0 & profiling
├── tests/                         # CPU unit tests + GPU operator verification
└── docs/                          # Architecture overview & milestone reports
```

## Quick Start

### 1. Local CPU Verification (No GPU Required)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 2. Programmatic Integration

```python
from glm_kl0 import KL0Config, install_kl0

cfg = KL0Config.from_env()
install_kl0(model, cfg)
```

### 3. Running Single-Framework KL0 on H200 (4 GPUs, EP4)

Inside a container with Megatron-LM, `slime`, FLA, and TileLang:

```bash
GPUS=4,5,6,7 PORT=39721 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/kl0-run-01 \
bash scripts/run_kl0.sh
```

## Current Scope & Known Boundaries

- Verified on single-node H200 (4 GPUs, EP4, TP/PP/CP=1, BF16) with 4-layer real HF weights (3 KDA + 1 DSA, 288 experts) and 8-layer random-init weights (checkpoint resume & cross-node Triton pin).
- `resp_logprob.py` (P0) + `sparse_output.py` (P1) passed full 16-step end-to-end parameter/gradient/Adam bit-exact audit vs `train-rows/floor`; `det_logprob.py` + `indexer_tiles.py` + `batched_cache.py` passed 6,144/6,144 (`R=512` single-seq) and 59,392/59,392 (`R=512..1024, B=4..64` batched) strict KL0 audits.
- Next milestones: vectorized `BatchedDsaLayer` + decode CUDA Graph (P2) to close remaining rollout gap vs SGLang, unknown-EOS handling, and full 45-layer validation.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design rationale.
