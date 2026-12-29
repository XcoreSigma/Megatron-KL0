# Megatron-KL0

**Bit-exact rollout and deterministic training for Megatron-LM**

Megatron-KL0 shares weights between rollout and training to keep sampled-token log probabilities bit-exact. It supports **GLM-5.3-Flash** (KDA + DSA + MoE) on H200 with dual-cache decoding and piecewise CUDA graphs.

All operator patches and KL0 guards are implemented as standalone, non-invasive Python modules mounted at runtime — no upstream modifications to Megatron-LM, `slime`, FLA, or TileLang source trees are required.

## Verified Results (H200 × 4, 4-Layer Real HF Weights, BF16, EP4)

| Dimension | Verified Result | Reference |
|---|---|---|
| **Strict KL0 (Short, Long & Large-Batch)** | 16 steps × 2K+16 (**1,024/1,024**), 3 steps × 2K+512 (**6,144/6,144**), P1 batched `R=512..1024` (**59,392/59,392**), and P2-b Piecewise CUDA Graph `R=16..1024, B=4..512` (**1,079,424/1,079,424** across both graph capture & post-`opt.step()` replay): **0** FP32 logprob mismatches, **max FP64 KL = 0.0** | [train_accel.md](docs/reports/train_accel.md), [e2e_bench.md](docs/reports/e2e_bench.md) |
| **Backward Determinism** | **64 / 64** per-rank training records bit-exact (main grads, updated params, Adam state) across independent runs & P0+P1 vs `floor` 16-step full audit | [train_rows.md](docs/reports/train_rows.md), [train_accel.md](docs/reports/train_accel.md) |
| **Variable-Length & Rank Swap** | 12 staggered requests (prompt 2,043–2,177, response 9–32), **243 / 243** KL0, 12/12 rank-swapped replays identical | [train_rows.md](docs/reports/train_rows.md) |
| **DSA Persistent CTA Backward** | 4096 synthetic input: **25.55 ms** vs. native nondeterministic Atomic **51.86 ms** (**~2× faster**, bit-exact repeatable) | [dsa_persistent_bwd.md](docs/reports/dsa_persistent_bwd.md) |
| **P2-b Piecewise CUDA Graph Rollout** | Triton fused mHC (6.5×) + Triton IEEE DSA indexer (52×) + batched TileLang SparseMLA (21.5×) + 6-segment body graphs + per-offset KDA graphs: `R=512, B=64` rollout **28.45 s → 4.90 s** (**5.8×**, `6,686 tok/s`); full 128-row tile `R=512, B=512` reaches **16,571.4 tok/s** rollout (**34,166 tok/s** decode) at **62.77 GiB** VRAM with **0/1,079,424** KL0 diffs | [e2e_bench.md](docs/reports/e2e_bench.md) |
| **Train-Side P0 + P1 + Triton** | **2K+16**: `2,472.4 → 391.6 ms` (**6.31×**, P0+P1 100% bit-exact vs `floor`, 91.4% `output_layer` tiles skipped; **379.5 ms / 1.21× native** with Triton `det_logprob`). **2K+512**: `790.6 → 405.2 ms` (**1.95×**, **1.21× native**) | [train_accel.md](docs/reports/train_accel.md) |
| **E2E vs Megatron + SGLang 0.5.21** | On 4×H200 (`R=512, B=64`): P2-b Shared Megatron KL0 **9.83–9.90 s** (`3,311–3,334 tok/s`) **beats** Megatron + SGLang `TP=4 --det` (`11.67 s`, `2,808.3 tok/s`, 0-sync) by **1.18× E2E / 1.65× Rollout** across all `B=4..64` cases while delivering strict KL=0; gap vs non-det FP8 SGLang `TP=4` (`5.81 s`, 0-sync) shrinks from **5.78× → 1.70×**; full-tile `B=512` reaches **4,776.1 tok/s E2E** (rollout only 28.8% of step) | [e2e_bench.md](docs/reports/e2e_bench.md) |

## Repository Structure

```text
Megatron-KL0/
├── src/glm_kl0/                   # Compatibility imports for the former package name
├── src/megatron_kl0/
│   ├── config.py                  # KL0Config dataclass, presets ("p2" | "compat"), parse_bool_env
│   ├── patch_registry.py          # Centralized monkeypatch registry & InstallReport.uninstall()
│   ├── installer.py               # Runtime patch orchestrator: install_kl0, install_dsa_backward
│   ├── __init__.py                # Thin public facade exporting KL0Config, install_kl0, ...
│   ├── audit/                     # Pure hashing & unified KL0 comparison/reduction
│   │   ├── hashing.py             # BLAKE3/SHA-256 tensor/param/grad/Adam digests
│   │   └── kl0.py                 # TrainingAuditObserver, compare_logprobs, reduce_kl0_stats
│   ├── integrations/              # Upstream adapters (GLM-5 / slime / Megatron-LM)
│   │   ├── glm5.py                # PooledIndexer / KDA / DSA / mHC / MoE adapters
│   │   ├── slime.py               # slime get_batch / logprob / loss adapters
│   │   └── megatron.py            # Megatron runtime init & DSA backward observer
│   ├── kernels/                   # Deterministic TileLang & Triton kernels
│   │   ├── persistent_bwd.py      # TileLang Persistent CTA Sparse MLA backward kernel
│   │   ├── persistent_dsa.py      # PyTorch wrapper, index validation & workspace mgmt
│   │   ├── blocked_dsa.py         # Ordered Triton reduction + blocked DSA reference
│   │   ├── private_bwd.py         # Blocked DSA TileLang kernel (reference)
│   │   ├── causal_kda.py          # FLA KDA prefix-causal fix (head_dim=128 specialization)
│   │   ├── sparse_order.py        # Fixed 128x128 FP32 DSA indexer scoring & stable argsort
│   │   ├── fast_dsa.py            # P2: Deterministic IEEE FP32 Triton DSA indexer (52x faster)
│   │   ├── fast_mhc.py            # P2: Fused Triton 20-iter Sinkhorn mhc_pre / mhc_post (6.5x)
│   │   └── det_logprob.py         # P0+: Batch-size-invariant Triton logprob + entropy kernel
│   ├── determinism/               # Numerical alignment policies & padding guards
│   │   ├── fixed_moe.py           # Deterministic MoE bucketing (active / floor) + Pack/Unpack
│   │   ├── fast_moe_pad.py        # P2: Zero-alloc, zero-D2H-sync eval path for TEGroupedMLP
│   │   ├── tiled.py               # 128-row tiled Linear / Dense MLP / output_layer + raw forward
│   │   ├── mhc_tiles.py           # 128-row tiled FP32 mHC projection
│   │   ├── router_tiles.py        # 128-row tiled FP32 MoE router gating
│   │   ├── indexer_tiles.py       # 128-row tiled FP32 DSA indexer weights_proj & compress_gate
│   │   ├── dynamic_rows.py        # Optional decode-only row matching control
│   │   ├── triton_pin.py          # Cross-node Triton autotune choice pinning
│   │   └── fla_autotune.py        # Cold-cache FLA Triton autotune NB-bucket pinning
│   ├── rollout/                   # Shared rollout execution, CUDA graphs & KV/state caches
│   │   ├── backends.py            # Unified rollout engine (piecewise_graph / batched_eager / seq)
│   │   ├── graph_decode.py        # P2-b: Persistent Piecewise CUDA-Graphed Decode Engine
│   │   ├── sampling.py            # Rollout context & shadow check helpers
│   │   ├── flex_rollout.py        # Variable-length / staggered rollout helpers
│   │   └── cache/                 # Dual-cache incremental rollout implementations
│   │       ├── dsa_cache.py       # DSA KV cache base & dynamic indexer/projection hooks
│   │       ├── compact_dsa.py     # Single-live-token CompactDSA decode
│   │       ├── batched_cache.py   # P1: BatchedDualRollout (B_local<=128 into 1 decode tile)
│   │       ├── batched_cache_v2.py# P2-a: Zero-alloc KDA + single-launch Triton/TileLang DSA
│   │       ├── dsa_pools.py       # Incremental DSA index pool selection
│   │       └── kda_cache.py       # KDA 64-token block-boundary state & short-conv cache
│   ├── training/                  # Training optimizations, shared step loop & trainer CLI (L6 + L9 CLI)
│   │   ├── resp_logprob.py        # P0: Response-only LP_CHUNK=1 logprob + TP=1 all_reduce skip
│   │   ├── sparse_output.py       # P1: Sparse active-tile output_layer (skips 77%-91% tiles)
│   │   ├── step.py                # Shared batch builder & Megatron train-step helper
│   │   ├── prompts.py             # Prompt loading & token pool utilities
│   │   ├── online_grpo.py         # Online GRPO proxy reward & group selection
│   │   ├── checkpoint.py          # Native torch_dist checkpoint save/resume
│   │   ├── runtime.py             # Training runtime bootstrap
│   │   └── trainer.py             # Top-level CLI orchestrator (python -m megatron_kl0.training.trainer)
│   ├── bench/                     # Profiling/analysis utilities (L8) & E2E CLI orchestrator (e2e.py, L9)
│   └── ops/, cache/, runtime/     # Single-identity backward-compatible legacy shims
├── scripts/                       # Launch scripts: run_e2e.sh, run_kl0.sh, run_profile.sh
├── tests/                         # Pure-Python CPU regression, AST DAG & GPU verification tests
└── docs/                          # Architecture overview & milestone reports
```

## Quick Start

### Installation and migration from glm-kl0

```bash
git clone https://github.com/XcoreSigma/Megatron-KL0.git
cd Megatron-KL0
python3 -m pip install -e .
```

The distribution is `megatron-kl0` and the Python package is `megatron_kl0`. If you previously installed the `glm-kl0` distribution, uninstall it before installing this checkout to avoid overlapping files. Existing clones can update their remote with `git remote set-url origin git@github.com:XcoreSigma/Megatron-KL0.git`.

Existing `glm_kl0` imports and `python -m glm_kl0.runtime.trainer` remain supported. Both package names share the same modules and patch state. The `KL0_*` variables, `KL0Config`, `install_kl0()`, and `GLM_KL0_E2E` log markers are unchanged.

### 1. Local CPU Verification (No GPU Required)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 2. Programmatic Integration (Presets & Clean Uninstall)

```python
from megatron_kl0 import KL0Config, install_kl0

# Default fastest strict KL0 ("p2") or historical operator stack ("compat"):
cfg = KL0Config.preset("p2")      # or KL0Config.preset("compat") / KL0Config.from_env()
report = install_kl0(model, cfg)  # dict-compatible InstallReport

# ... run rollout + training ...
report.uninstall()                # restores all patched attributes in LIFO order
```

### 3. Reproducing P2 End-to-End Rollout + Training & Strict KL0 on H200 (4 GPUs, EP4)

`scripts/run_e2e.sh` supports `ROLLOUT_BACKEND=piecewise_graph` (P2-b, default), `batched_eager` (P2-a), `seq`, and `native_train`, and verifies strict KL0 across both `rep=0` (capture) and `rep=1` (post-`opt.step()` replay):

```bash
# P2-b Piecewise CUDA Graph E2E sweep + strict KL0 check (R=16..512, B=4..64)
GPUS=4,5,6,7 PORT=39741 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-p2b-run \
ROLLOUT_BACKEND=piecewise_graph CASES=16:4,512:4,512:64 REPEATS=1 CHECK_KL0=1 \
bash scripts/run_e2e.sh

# P2-a Eager Batched Decode (or pass P2_GRAPH=0 without ROLLOUT_BACKEND)
GPUS=4,5,6,7 PORT=39742 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-p2a-run \
ROLLOUT_BACKEND=batched_eager CASES=512:4 REPEATS=1 CHECK_KL0=1 \
bash scripts/run_e2e.sh

# Historical compat preset (automatically resolves to seq dual-cache, PyTorch mHC/DSA/logprob)
GPUS=4,5,6,7 PORT=39743 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-compat-run \
KL0_PRESET=compat CASES=16:4 REPEATS=1 CHECK_KL0=1 \
bash scripts/run_e2e.sh

# Native Megatron training-only baseline (automatically defaults DET_MODE=0, LP_CHUNK=256)
GPUS=4,5,6,7 PORT=39744 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-native-run \
ROLLOUT_BACKEND=native_train CASES=16:4,512:4,512:64 REPEATS=1 \
bash scripts/run_e2e.sh
```

### 4. Single-Framework Trainer & Profiling Entrypoints

```bash
# Full audit trainer (supports ONLINE_GRPO=1, FLEX=1, CHECKPOINT=1, RESUME=<dir>, ROW_STATS=1)
GPUS=4,5,6,7 PORT=39721 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/kl0-run-01 \
STEPS=4 N=16 AUDIT=1 \
bash scripts/run_kl0.sh

# Training-step profiler (sets BENCH=1 AUDIT=0; DETAIL=none|cpu|gpu|both)
GPUS=4,5,6,7 PORT=39722 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/kl0-profile-01 \
STEPS=16 N=16 DETAIL=cpu \
bash scripts/run_profile.sh
```

## Verified Software Environment

| Component | Verified Version |
|---|---|
| Hardware | 4× NVIDIA H200 (141 GiB HBM3e, EP4, TP/PP/CP=1) |
| Python | 3.12.3 (CPU tests also run on 3.10+) |
| PyTorch / CUDA | `2.13.0+cu130` / CUDA `13.0` |
| Triton | `3.7.1` |
| FLA (`flash-linear-attention`) | `0.5.2` |
| TileLang | `0.1.12` |
| Transformer Engine | `2.18.0` |
| Transformers | `5.12.1` |
| `blake3` | `1.0.10` |
| Megatron-LM (`megatron-core`) | `0.20.0` (container base commit `a9e654dcfed7` with container-baked GLM-5/slime patches; unmodified by `Megatron-KL0`) |
| `slime` | `0.4.0` (unmodified on disk; mounted via `PYTHONPATH`) |

## Current Scope & Known Boundaries

- Verified on single-node H200 (4 GPUs, EP4, TP/PP/CP=1, BF16) with 4-layer real HF weights (3 KDA + 1 DSA, 288 experts) and 8-layer random-init weights (checkpoint resume & cross-node Triton pin).
- `PiecewiseGraphDecoder` (`rollout/graph_decode.py`) currently targets the verified 4-layer layout (3 KDA + 1 DSA/MoE) with synchronous fixed-length batched decode (`B_local <= 128`).
- `PIN_FLA_AUTOTUNE=1` is enabled by default in both `p2` and `compat` presets (`determinism/fla_autotune.py`) to pin 7 config-sensitive FLA Triton `Autotuner` targets across sequence-length `NB` buckets, ensuring strict KL0 on both fresh empty and warm Triton caches (`0/196,864` sampled-token FP32 logprob diffs across `checked_reps=[0, 1]` on H200). Setting `PIN_FLA_AUTOTUNE=0` disables this pinning and re-exposes cold-cache `NB=1` vs `NB>=3` reduction-order drift in both `piecewise_graph` and `batched_eager`.
- `resp_logprob.py` (P0) + `sparse_output.py` (P1) passed full 16-step end-to-end parameter/gradient/Adam bit-exact audit vs `train-rows/floor` ([train_accel.md](docs/reports/train_accel.md)); the `compat` (`seq`) self-check predates FLA pinning. The cold/warm cache checks above cover `p2`. A step-by-step gradient, parameter, and Adam comparison against historical `train-rows/floor` has not been repeated with pinning enabled. Historical `det_logprob.py` + `indexer_tiles.py` + P2-b `PiecewiseGraphDecoder` benchmarks passed **1,079,424/1,079,424** strict KL0 positions (`R=16..1024, B=4..512`, both capture and post-`opt.step()` replay).
- Next milestones: unknown-EOS continuous batching over `PiecewiseGraphDecoder`, multi-node / full 45-layer generalization, and FP8 deterministic decode investigation.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design rationale.
