# Megatron-KL0

**Unified training and inference for bit-exact on-policy RL**

Megatron-KL0 uses the same Megatron model instance to generate responses and
train on them. Each expert-parallel rank updates its weights in place, so the
next rollout needs no transfer to a separate inference engine.

This is a **homogeneous training and inference** architecture (训推同构).
Incremental decoding and full-sequence training still use different batch
shapes and caches. Megatron-KL0 aligns the numerical operations and checks
that the FP32 log probability of each sampled token matches the trainer’s
replay at the same policy version, before the optimizer step.

For **GLM-5.3-Flash** on H200, the engine supports KDA and DSA caches,
piecewise CUDA graphs and continuous batching. It installs runtime patches
without editing Megatron-LM, slime, FLA or TileLang. See the
[architecture notes](docs/ARCHITECTURE.md) for the execution model.

For slime workflows, [Slime-KL0](https://github.com/XcoreSigma/Slime-KL0)
connects this engine to the training loop. It can also audit a **heterogeneous**
deployment (训推异构) with SGLang inference and Megatron training.

## Verified Results

We tested a four-layer GLM-5.3-Flash model with real BF16 weights on four H200 GPUs using four-way expert parallelism. The rollout benchmarks used 2,048-token prompts.

| What we measured | Result | Report |
|---|---|---|
| Rollout and training agreement | Across 11 configurations, all **1,079,424** sampled-token log probabilities matched bit for bit in FP32, including after a weight update. | [Rollout benchmarks](docs/reports/e2e_bench.md) |
| Training reproducibility | Gradients, updated parameters, and Adam states matched the reference in all **64 records** across 16 steps and four GPUs. | [Training audit](docs/reports/train_accel.md) |
| Variable-length generation | All 243 token positions matched. Replaying the 12 requests on different GPUs reproduced all 12 results. | [Replay tests](docs/reports/train_rows.md) |
| Training speed | Computing log probabilities and projecting logits only for the response cut median step time from **2,472 ms to 392 ms** for 16-token responses. | [Training benchmarks](docs/reports/train_accel.md) |
| Rollout and training time | With 64 responses of 512 tokens each, a step took **9.90 s** with piecewise CUDA graphs and **11.67 s** with deterministic SGLang 0.5.21 plus Megatron training. The SGLang estimate excludes weight synchronization. | [End-to-end comparison](docs/reports/e2e_bench.md) |
| Throughput | With 512 responses of 512 tokens each, rollout reached **16,571 tokens/s**. Including training, throughput was **4,776 tokens/s** with 62.77 GiB peak GPU memory. | [Batch scaling](docs/reports/e2e_bench.md) |
| Continuous batching | On heavy-tailed 128-request workloads (budgets 64–512 tokens; 16,384 or 24,576 actual tokens), slot-based continuous batching with piecewise CUDA graphs was **1.29×–1.89×** faster than fixed-length 512-token full-padded static-wave estimates (2× `512:64` or 4× `512:32` single-wave medians, 65,536 padded tokens; not same-request per-wave runs) at matching slot memory (55.80–56.06 GiB). Across the five final runs (**184,852** checked positions, including **163,840** in the 128-request runs) and five additional controlled-EOS / NCCL-sync runs (**27,420** checked positions with **139** GPU EOS stops across pre- and post-update steps), all sampled-token log probabilities had **0 bit diffs**. | [Architecture notes](docs/ARCHITECTURE.md) |

In a separate [single-GPU sparse attention benchmark](docs/reports/dsa_persistent_bwd.md) with 4,096 synthetic tokens, the deterministic backward kernel took **25.55 ms** compared with **51.86 ms** for the native atomic kernel.

## Quick Start

### Installation

```bash
git clone https://github.com/XcoreSigma/Megatron-KL0.git
cd Megatron-KL0
python3 -m pip install -e .
```

The distribution is `megatron-kl0` (`0.2.0`) and the Python package is `megatron_kl0`. All top-level public API symbols (`KL0Config`, `RuntimeContext`, `KL0Engine`, `RolloutRequest`, `make_request_seed`, `reset_cpu_sync_group`) are importable on CPU with zero third-party dependencies.

### Run the CPU tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Use the `KL0Engine` API (`megatron-kl0 0.2.0`)

Pass the trainer’s existing runtime context to `KL0Engine`. Construction has no
side effects. `open()` installs patches and returns an `InstallReport`. You can
safely call `close()` more than once. Both generation methods restore the
model’s previous training mode. The application coordinates ranks, tracks
policy versions and handles failed sessions.

`engine.architecture` is `"homogeneous"` and `engine.mode` is `"single"`.
`ROLLOUT_BACKEND` selects a decoding algorithm within Megatron. Changing
the algorithm leaves the architecture and engine count unchanged.

```python
from megatron_kl0 import (
    KL0Config,
    KL0Engine,
    RolloutRequest,
    RuntimeContext,
    make_request_seed,
    reset_cpu_sync_group,
)

cfg = KL0Config.from_env()
engine = KL0Engine(ctx, cfg)
report = engine.open()
try:
    fixed = engine.generate(prompts, max_new_tokens=16, seed=42)
    reqs = [
        RolloutRequest(request_id=i, prompt=tuple(p), max_new_tokens=64, seed=make_request_seed(42, 0, i))
        for i, p in enumerate(prompts)
    ]
    cont = engine.generate_continuous(reqs, slot_capacity=len(reqs), per_request_rng=True)
finally:
    engine.close()
```

### Use an existing Megatron model directly

After initializing `model`, you can also wrap rollout and training directly with `install_kl0`. It restores the original functions when the block exits.

```python
from megatron_kl0 import KL0Config, install_kl0

cfg = KL0Config.from_env()
with install_kl0(model, cfg) as report:
    print(report.patched_sites)
    # Run rollout and training here.
```

### Compare rollout and training on four H200 GPUs

Use the [verified software environment](#verified-software-environment) and a four-layer GLM-5.3-Flash checkpoint. Replace the example paths and GPU IDs with your own. Each line of the prompt JSONL file should contain a `prompt` array with text in `prompt[0].content`. Choose a new `RUN_DIR` for every run.

Each `CASES` entry has the form `response_length:global_batch_size`. For example, `512:64` generates 64 responses of 512 tokens each. The benchmark compares sampled-token log probabilities on the first rollout and again after the optimizer updates the weights. With the default strict checks, any mismatch stops the run. Look for `"bit_diffs": 0` in `RUN_DIR/<backend>_summary.json` (or `RUN_DIR/<backend>_continuous_summary.json` when `CONTINUOUS_BATCH=1`).

```bash
# Batched decoding with piecewise CUDA graphs (default)
GPUS=4,5,6,7 PORT=39741 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-graph-run \
ROLLOUT_BACKEND=piecewise_graph CASES=16:4,512:4,512:64 REPEATS=1 CHECK_KL0=1 \
bash scripts/run_e2e.sh

# Continuous batching with dynamic slot refill, heterogeneous budgets, and EOS stopping
GPUS=4,5,6,7 PORT=39745 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-cb-run \
CONTINUOUS_BATCH=1 SLOT_CAPACITY=32 RESP_BUDGETS=64,64,64,64,64,64,128,512 \
EOS_TOKEN_IDS=auto PER_REQUEST_RNG=1 \
ROLLOUT_BACKEND=piecewise_graph CASES=512:128 REPEATS=3 CHECK_KL0=1 \
bash scripts/run_e2e.sh

# Batched decoding without CUDA graphs
GPUS=4,5,6,7 PORT=39742 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-eager-run \
ROLLOUT_BACKEND=batched_eager CASES=512:4 REPEATS=1 CHECK_KL0=1 \
bash scripts/run_e2e.sh

# Sequential decoding with the compatibility preset
GPUS=4,5,6,7 PORT=39743 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-compat-run \
KL0_PRESET=compat CASES=16:4 REPEATS=1 CHECK_KL0=1 \
bash scripts/run_e2e.sh

# Measure training alone, without rollout or log probability checks
GPUS=4,5,6,7 PORT=39744 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-native-run \
ROLLOUT_BACKEND=native_train CASES=16:4,512:4,512:64 REPEATS=1 \
bash scripts/run_e2e.sh
```

### MoE Dispatcher, Expert Forward Backends, and DeepGEMM JIT Cache

The default high-performance homogeneous preset (`KL0_PRESET=default`) enables
regular DeepEP dispatch/combine (`MOE_DISPATCHER=deepep`) and DeepGEMM BF16
expert forward (`MOE_EXPERT_GEMM=deepgemm`). Transformer Engine (TE)
handles the backward pass. The compatibility preset (`KL0_PRESET=compat`) and the
`native_train` baseline default to `MOE_DISPATCHER=alltoall` and
`MOE_EXPERT_GEMM=te`.

Both switches work independently and honor single-flag overrides:

- `MOE_DISPATCHER=deepep` selects regular DeepEP through Megatron's Flex
  dispatcher. The launch scripts pass the required pre-construction flags
  automatically. For an existing training driver, pass
  `megatron_dispatcher_args("deepep")` before constructing the model. The
  installer checks the live dispatcher and fails closed if `deep_ep` is missing
  or if the model was built with a different dispatcher. To switch to standard
  all-to-all without silent fallback, set `MOE_DISPATCHER=alltoall` (or
  `KL0_PRESET=compat`).
- `MOE_EXPERT_GEMM=deepgemm` requires SM90+ hardware and `deep_gemm`.
  Training and large prefill batches use contiguous grouped GEMM with
  128-row alignment. Eligible evaluation batches with up to 256 local routed
  rows use masked grouped GEMM in 64, 128 or 256-row buckets. This avoids
  copying expert counts to the host for padding. Check
  `eval.deepgemm_masked_forward` in the backend counters to verify use.
  Set `MEGATRON_KL0_DEEPGEMM_MASKED_MAX_TOKENS` to lower the threshold or
  `MEGATRON_KL0_DEEPGEMM_MASKED_EVAL=0` to use contiguous GEMM throughout.
  Use `MOE_EXPERT_GEMM=te` for `native_train` or when DeepGEMM is unavailable.
- **Direct DeepEP Masked MoE (`MEGATRON_KL0_DEEPGEMM_DIRECT_DEEPEP=1`, default)**:
  On eligible regular DeepEP eval batches (`n_valid <= 256`), bypasses
  `fused_indices_to_multihot` and TE `permute`/`unpermute` by scattering
  dispatched tokens directly into 3D masked DeepGEMM buffers, applying bit-exact
  FP32 SwiGLU / TE SwiGLU / GLM-5.3 `ClampedSwiGLU`, and unpermuting in
  descending local-expert order to match TE `moe_unpermute` bit-for-bit. Check
  `eval.deepgemm_direct_deepep` in `moe_backend_counts` to verify hits. Regular
  DeepEP is always retained (Low-Latency DeepEP is never used). Set
  `MEGATRON_KL0_DEEPGEMM_DIRECT_DEEPEP=0` to revert to 2D masked DeepGEMM.
- **Piecewise MoE static sub-graph & graphed DSA MLA (`MEGATRON_KL0_GRAPH_MOE_STATIC=1`, `MEGATRON_KL0_GRAPH_DSA_MLA=1`, defaults)**:
  In `PiecewiseGraphDecoder`, static-shape MoE sub-steps (`shared_experts_compute`,
  `route`, and post-combine `shared_expert_output` addition) and DSA MLA
  forward (via zero-allocation `append_token_decode`, `select_indices_into`,
  and `mla_decode_forward_into`) are captured inside the body CUDA graphs,
  leaving only dynamic EP dispatch, routed expert compute, and combine eager.
  Set either flag to `0` to disable independently.
- **Fingerprinted multi-subsystem JIT cache & leader precompile**:
  `configure_kl0_caches()` binds Triton (`TRITON_CACHE_DIR`), TileLang
  (`TILELANG_CACHE_DIR`, with `TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1`),
  DeepGEMM (`DG_JIT_CACHE_DIR` mirrored to `SGLANG_DG_CACHE_DIR`), CUDA PTX
  (`CUDA_CACHE_PATH`), Torch extensions (`TORCH_EXTENSIONS_DIR`), TorchInductor
  (`TORCHINDUCTOR_CACHE_DIR`), FlashInfer (`FLASHINFER_WORKSPACE_BASE`), and
  atomic KDA (`MEGATRON_KL0_KDA_CACHE_DIR`) under
  `<MEGATRON_KL0_CACHE_ROOT>/<fingerprint>/` keyed by stack versions, kernel
  source hashes, and canonical model signature, while guarding against
  transitive SGLang `~/.cache/sglang/*` hijacking. Use
  `MEGATRON_KL0_CACHE_MODE=reuse` (default) for cross-run reuse, or
  `MEGATRON_KL0_CACHE_MODE=isolated` for fail-closed cold-start audits (non-empty
  explicit roots are rejected). `MEGATRON_KL0_LEADER_PRECOMPILE=1` (default)
  compiles DeepGEMM grouped kernels on local rank 0 before a barrier and
  reports explicit `precompile_ms` and `barrier_ms` telemetry. Legacy
  `MEGATRON_KL0_DEEPGEMM_CACHE_MODE=isolated` remains supported.
- **Reproducibility note**: Keep the same dispatcher when reproducing a previous
  sampling trajectory. Switching between `alltoall` and `deepep` changes the
  expert dispatch/combine reduction order and can produce a different sampled
  token sequence while still maintaining 0 FP32 bit diffs between rollout and
  training within each run.

```bash
# Default 8-layer EP8 (automatically enables DeepEP flex regular + DeepGEMM BF16 forward)
NUM_LAYERS=8 NPROC=8 EP_SIZE=8 GPUS=0,1,2,3,4,5,6,7 PORT=39741 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-8layers-bf16 \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-default-deepep-deepgemm \
DG_JIT_CACHE_DIR=/local/shared-dg-jit-cache \
MEM_FRACTION=0.85 RAW_PROMPTS=1 CASES=512:64 REPEATS=3 CHECK_KL0=1 CHECK_KL0_ALL_REPS=1 STRICT_KL0=1 \
bash scripts/run_e2e.sh

# Explicit fallback to All-to-All + TE grouped GEMM (e.g., without deep_ep/deep_gemm or to match legacy trajectories)
NUM_LAYERS=8 NPROC=8 EP_SIZE=8 GPUS=0,1,2,3,4,5,6,7 PORT=39742 \
MOE_DISPATCHER=alltoall MOE_EXPERT_GEMM=te \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-8layers-bf16 \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/e2e-a2a-te \
MEM_FRACTION=0.85 RAW_PROMPTS=1 CASES=512:64 REPEATS=3 CHECK_KL0=1 CHECK_KL0_ALL_REPS=1 STRICT_KL0=1 \
bash scripts/run_e2e.sh
```

This example uses the original prompt lengths and checks every repetition,
including graph capture. See `moe_backend_counts` and `deepgemm_jit_cache` in
the summary for observed calls and cache configuration. To inspect individual
positions, set `SAVE_KL0_TENSORS=1`. These files include input and generated
token IDs.

### Train and profile

`STEPS` sets the number of training steps and `N` sets the number of tokens to generate per response. The trainer can also run online GRPO (`ONLINE_GRPO=1`), handle variable response lengths (`FLEX=1`), save checkpoints (`CHECKPOINT=1`), or resume from a checkpoint (`RESUME=<dir>`).

```bash
# Audit training and rollout agreement. Add ROW_STATS=1 for expert row counts.
GPUS=4,5,6,7 PORT=39721 \
HF_CHECKPOINT=/path/to/GLM-5.3-Flash-4layers \
PROMPT_DATA=/path/to/prompts.jsonl \
RUN_DIR=/local/kl0-run-01 \
STEPS=4 N=16 AUDIT=1 \
bash scripts/run_kl0.sh

# Profile training with auditing disabled. DETAIL accepts none, cpu, gpu, or both.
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
| Megatron-LM (`megatron-core`) | `0.20.0` (container base commit `a9e654dcfed7` with GLM-5/slime patches) |
| `slime` | `0.4.0` (loaded via `PYTHONPATH`) |
