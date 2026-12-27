# glm-kl0

Single-framework Megatron strict **KL0** (bit-exact train-inference alignment), **deterministic backward**, and **dual-cache incremental rollout** for **GLM-5.3-Flash** (KDA + DSA + MoE) on H200.

All operator patches and KL0 guards are implemented as standalone, non-invasive Python modules mounted at runtime — no upstream modifications to Megatron-LM, `slime`, FLA, or TileLang source trees are required.

## Verified Results (H200 × 4, 4-Layer Real HF Weights, BF16, EP4)

| Dimension | Verified Result | Reference |
|---|---|---|
| **Strict KL0** | 16 steps × 4 reqs × 16 tokens (**1,024 / 1,024** positions): 0 FP32 logprob mismatches, 0 full-vocab logit mismatches, **max FP64 KL = 0.0** | [flex4_cache_perf.md](docs/reports/flex4_cache_perf.md) |
| **Backward Determinism** | **64 / 64** per-rank training records bit-exact (main grads, updated params, Adam state) across independent runs | [train_rows.md](docs/reports/train_rows.md) |
| **Variable-Length & Rank Swap** | 12 staggered requests (prompt 2,043–2,177, response 9–32), **243 / 243** KL0, 12/12 rank-swapped replays identical | [train_rows.md](docs/reports/train_rows.md) |
| **DSA Persistent CTA Backward** | 4096 synthetic input: **25.55 ms** vs. native nondeterministic Atomic **51.86 ms** (**~2× faster**, bit-exact repeatable) | [dsa_persistent_bwd.md](docs/reports/dsa_persistent_bwd.md) |
| **Dual-Cache Rollout Speedup** | Sampling throughput **44.11 → 116.94 token/s** (**2.65×**); decode P50 **89.98 → 30.67 ms** | [flex4_cache_perf.md](docs/reports/flex4_cache_perf.md) |
| **Train-Side MoE Bucketing** | `TRAIN_PAD=floor` (non-empty ≥256, 128-multiple): expert rows **-83.7%**, expert time **-68.4%**, peak VRAM **-5.28 GiB/GPU**, 64/64 exact | [train_rows.md](docs/reports/train_rows.md) |
| **Train-Side KL0 Cost & Fix** | Response-only `LP_CHUNK=1` cuts train step **2,472.4 → 450.1 ms** (**5.49×**, -81.8%, 64/64 `grad_norm` exact), leaving **+46.0% (1.46×)** intrinsic KL0 cost vs. native Megatron (**308.3 ms**) | [train_profile_and_cost.md](docs/reports/train_profile_and_cost.md) |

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
│   │   ├── resp_logprob.py        # Response-only LP_CHUNK=1 logprob wrapper
│   │   ├── dynamic_rows.py        # Optional decode-only row matching control
│   │   └── triton_pin.py          # Cross-node Triton autotune choice pinning
│   ├── cache/                     # Dual-cache Megatron incremental rollout
│   │   ├── dsa_cache.py           # DSA KV cache base
│   │   ├── compact_dsa.py         # Single-live-token CompactDSA decode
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
- `resp_logprob.py` passed 64/64 `grad_norm` bit-exact checks in fixed-token ablations; full 16-step end-to-end parameter/Adam state audit and unknown-EOS / long-response / full 45-layer validation remain future milestones.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design rationale.
