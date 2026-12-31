# Unified training and inference in Megatron-KL0

## Overview

Megatron-KL0 uses **homogeneous training and inference** (训推同构).
Both paths run the Megatron implementation of the model. The current
single-engine deployment also shares a model instance on each rank.

```text
                    Shared Megatron model at version v
                       /                        \
            Incremental rollout             Full-sequence replay
            KDA and DSA caches              Same prompt and response
                       |                              |
                 Sampled scores                 Replayed scores
                       \                            /
                        FP32 bit comparison at v
```

The trainer captures its scores before updating the weights. The next
rollout reads the updated model in place. The two paths see different
sequence lengths and batch shapes. A change in
reduction order can alter a score even with identical weights. The alignment
strategies below address these differences. Full-vocabulary logits, FP64 KL
and reproducibility across independent runs require additional audits.

## Reading execution metadata

| Dimension | Shared Megatron path | What it describes |
| --- | --- | --- |
| Architecture | `homogeneous` | Megatron implements both training and inference. |
| Engine mode | `single` | Rollout and training use the same model instance on each rank. |
| Scheduling | Synchronous | The next rollout follows the optimizer update. |
| Numerical agreement | Measured per run | Compare scores at the same policy version and token positions. |

For example, two Megatron replicas would still be homogeneous, but would
need a way to synchronize weights. A **heterogeneous** pair (训推异构)
such as SGLang and Megatron uses different model implementations even
when both engines occupy the same GPUs. The slime adapter handles that
comparison outside this package.

The E2E summary and the trainer’s per-step JSON report `architecture` and
`mode`. In the E2E summary, `backend` names the decode strategy (`seq`,
`batched_eager` or `piecewise_graph`). The training-only `native_train`
baseline sets both architecture and mode to `null` because it has no rollout.

## Layered Package Architecture (Acyclic DAG)

`src/megatron_kl0/` is organized into an acyclic layered dependency graph enforced by AST tests (covering both absolute and relative imports, with zero layer exemptions) in `tests/test_architecture.py`:

```text
Layer 0 (Core):              config.py, patch_registry.py
Layer 1 (Audit):             audit/{hashing, kl0}.py
Layer 2 (Integrations):      integrations/{glm5, slime, megatron}.py
Layer 3 (Kernels):           kernels/{persistent_bwd, persistent_dsa, private_bwd,
                                      blocked_dsa, causal_kda, fast_dsa, sparse_order,
                                      fast_mhc, det_logprob, deepgemm_moe}.py
Layer 4 (Determinism):       determinism/{tiled, mhc_tiles, router_tiles, indexer_tiles,
                                          fixed_moe, fast_moe_pad, dynamic_rows, triton_pin,
                                          fla_autotune, moe_backends}.py
Layer 5 (Rollout):           rollout/{backends, continuous, graph_decode, sampling,
                                      flex_rollout}.py
                             rollout/cache/{dsa_cache, dsa_pools, compact_dsa, kda_cache,
                                            batched_cache, batched_cache_v2}.py
Layer 6 (Training Lib):      training/{sparse_output, resp_logprob, step, prompts,
                                       online_grpo, checkpoint, runtime}.py
Layer 7 (Installer):         installer.py
Layer 8 (Engine & Bench):    engine.py, bench/{timing, analyze_kl0, timeline}.py
Layer 9 (Facade):            __init__.py
Layer 10 (CLI Orchestration): training/trainer.py, bench/e2e.py
```

Key structural invariants:
- **Public engine boundary (`engine.py`, `megatron-kl0 0.2.0`)**: `KL0Engine(ctx, config)` is side-effect-free on construction, returns `InstallReport` from `open()`, supports idempotent `close()` (checking `report.uninstalled` and retaining the handle if rollback raises), and dispatches `generate(...)` / `generate_continuous(...)` through `config.rollout_backend` while restoring `model.training`. Application-layer concerns (weight version tracking, session taint, collective pre-flight barriers) stay outside `megatron_kl0`, and `megatron_kl0` never depends on `slime_kl0`.
- **Strict CLI orchestration boundary**: Top-level CLI entrypoints (`training/trainer.py`, `bench/e2e.py`) form Layer 10 and may orchestrate `installer` and `bench` utilities; no module in Layers 0–9 may import Layer 10.
- **Zero upward monkey-patching**:
  - `kernels/{fast_dsa, sparse_order}.py` patch only upstream `attention.pooled_indexer_topk`; `rollout/cache/dsa_cache.py` delegates dynamically via `integrations/glm5.get_pooled_indexer_topk()`.
  - `determinism/indexer_tiles.py` exposes pure tiling state (`get_active_tile()`, `tiled_fp32_linear`, `tiled_bf16_linear`) with zero dependency on `rollout/`; `rollout/cache/dsa_cache.project()` consults `indexer_tiles.get_active_tile()` directly, eliminating stale alias patching regardless of import order.
  - `determinism/tiled.py` owns `get_raw_forward(mod)` (re-exported by `training/sparse_output.py`), keeping `rollout/graph_decode.py` strictly below `training/`.
- **Shared execution & audit primitives**:
  - `rollout/backends.py` (`RolloutResult`, `decode_single_token_step`, `sample_single_sequence`, `rollout_sequential`, `rollout_batched`, `run_rollout`, plus continuous-batching exports from `rollout/continuous.py`) and `training/step.py` (`TrainStepResult`, `make_single_batch`, `make_multi_batch`, `run_train_step` with uniform or per-sequence variable `resp_len`) are shared by both `training/trainer.py` and `bench/e2e.py`.
  - `audit/kl0.py` (`TrainingAuditObserver` with pre-validation and atomic rollback, `compare_logprobs`, `compare_logits`, `reduce_kl0_stats`, `merge_kl0_rep_stats`, `bits_diff`) unifies KL0 verification across training and E2E benchmarks.

## Patch Lifecycle & Presets

- **Centralized Installer (`megatron_kl0.installer.install_kl0`, re-exported as `megatron_kl0.install_kl0`)**:
  - Mounts all enabled operator/determinism patches in-memory without touching upstream Megatron-LM, `slime`, FLA, or TileLang files on disk.
  - Returns an `InstallReport` (a `dict` subclass) backed by `PatchRegistry` (`src/megatron_kl0/patch_registry.py`), supporting atomic rollback on installation failure and LIFO restoration via `report.uninstall()` or context-manager usage (`with install_kl0(model, cfg) as report:`).
  - Automatically preserves any attached `sparse_mla.sparse_mla_bwd` call observer (`integrations/megatron.attach_dsa_bwd_observer`) via `_megatron_kl0_rebind`.
  - Standalone DSA backward installation is also available via `install_dsa_backward(cfg)` (e.g. for `native_train` baselines).
- **Two Explicit Presets (`KL0Config.preset` / `KL0_PRESET`)**:
  - `default`: High-performance strict KL0 (`fast_mhc=True`, `fast_dsa=True`, `fast_moe_pad=True`, `triton_det_logprob=True`, `piecewise_graph_decode=True`, `moe_mask_dummy=True`, `rollout_backend="piecewise_graph"`, `moe_dispatcher="deepep"`, `moe_expert_gemm="deepgemm"` with TE backward).
  - `compat`: Compatibility operator stack (`mhc_tiles`, `sparse_order`, `fixed_moe`, chunked `LP_CHUNK=1` logprob, sequential `CompactDSA` + `KdaRollout`, `moe_dispatcher="alltoall"`, `moe_expert_gemm="te"`). The training-only `native_train` baseline also defaults to `alltoall` + `te` and rejects `moe_expert_gemm="deepgemm"`.

## Root Causes Solved

1. **DSA Backward Nondeterminism (`kernels/persistent_bwd.py`, `kernels/persistent_dsa.py`)**
   - Stock TileLang Sparse MLA backward uses atomic accumulation into `dKV`, causing step-0 gradient divergence.
   - `persistent_bwd` assigns each persistent CTA a private FP32 accumulation plane (`width = min(ctas, s, workspace_cap)`), followed by fixed-order Triton reduction `_reduce_in_order`.
   - With `ctas=132, threads=512, workspace_mib=1200`, it is both bit-exact repeatable and ~2× faster than native Atomic at seqlen 4096.

2. **KDA Prefix-Length Dependence (`kernels/causal_kda.py`)**
   - FLA's `safe_gate` fast path rescales using chunk-midpoint/tail cumulative gates that shift as sequence length grows, causing finite-precision drift on earlier positions.
   - Switching to FLA's token-parallel diagonal block path (`safe_gate=False`, compile-time `BK=128` specialization) eliminates prefix dependence at negligible cost (+3.9 ms/step).

3. **DSA Indexer Drift on Long Contexts (`kernels/sparse_order.py`, `kernels/fast_dsa.py`, `determinism/indexer_tiles.py`)**
   - Unaligned scoring GEMMs and unstable tie-breaking alter selected top-k indices between prefill and decode when pool count exceeds 512.
   - `PooledIndexer.forward` also calls `F.linear` directly on `weights_proj` and `index_kpool_compress_gate`, bypassing `tiled.install`.
   - `indexer_tiles.py` enforces 128-row tiling on `weights_proj` and `index_kpool_compress_gate`; `fast_dsa.py` computes batch/length-invariant IEEE FP32 Triton scores (52× faster than PyTorch einsum) with `argsort(..., stable=True)`.

4. **Projection & Normalization Shape Dependence (`determinism/tiled.py`, `determinism/mhc_tiles.py`, `kernels/fast_mhc.py`, `determinism/router_tiles.py`)**
   - Varying M-dimension across prefill vs. decode changes cuBLAS / RMSNorm / FP32 linear accumulation order.
   - Two-sided 128-row tiling aligns Attention Linears, Dense MLP, `output_layer`, FP32 mHC pre-projection, and FP32 MoE router gating.
   - `fast_mhc.py` fuses the 20-iteration Sinkhorn loop and 4-stream combine/mix into single Triton launches (6.5× faster) with exact row independence across train and eval.
   - `dynamic_rows.py` is retained as an alternative that pads only during decode when total response budget is known.

5. **MoE Expert Row Alignment, Default MoE Backends, and DeepGEMM JIT Cache (`determinism/fixed_moe.py`, `determinism/fast_moe_pad.py`, `determinism/moe_backends.py`, `kernels/deepgemm_moe.py`, `config.py`)**
   - Native unpadded `TEGroupedMLP` causes logprob mismatches during rollout.
   - Rollout uses `MOE_PAD=active` (skip empty experts, round non-empty up to 128-multiples); training uses `TRAIN_PAD=floor` (non-empty `>=256`, 128-multiple, avoiding FC2 `dgrad` mismatch at 128-row groups on H200).
   - `fast_moe_pad.py` eliminates autograd and `sizes.tolist()` D2H sync overhead on the eval decode path while preserving `ROW_STATS` telemetry when enabled.
   - `moe_backends.py` enforces pre-construction dispatcher verification (`verify_moe_dispatcher`, defaulting to `MOE_DISPATCHER=deepep` MCore flex regular `_DeepepManager` for `default` and `MOE_DISPATCHER=alltoall` for `compat`/`native_train`, failing closed with actionable compatibility hints on missing `deep_ep` or mismatched built models) and provides reversible runtime telemetry (`MoEBackendObserver`). `batched_cache_v2.py` preserves and slices optional `padding_mask` across sequence/batch-first layouts for `MoEFlexTokenDispatcher`.
   - `deepgemm_moe.py` (`MOE_EXPERT_GEMM=deepgemm` by default for `default` preset; `te` for `compat` and `native_train`) checks SM90+ support and installs a scoped, ref-counted, rollback-safe forward adapter on the target model's `TEGroupedMLP.{linear_fc1,linear_fc2}` (backward always remains on native TE), with zero-copy forward/reverse-contiguous weight views (live optimizer updates visible; fresh uncached copy when non-contiguous), per-`(device, stream)` event-guarded ID staging rings (`ExpertIdBuilder`) for contiguous 128-row training/prefill forwards, and a small-batch eval masked path (`MEGATRON_KL0_DEEPGEMM_MASKED_EVAL=1`, static `{64, 128, 256}` buckets up to `MEGATRON_KL0_DEEPGEMM_MASKED_MAX_TOKENS=256`) using fused Triton 2D↔3D scatter/gather and `deep_gemm.m_grouped_bf16_gemm_nt_masked` to eliminate D2H `tolist()` syncs and 128-row decode padding waste while preserving exact FP32 bit agreement with `TRAIN_PAD=floor >= 256` training replay.
   - `configure_deepgemm_jit_cache()` (`config.py`) manages DeepGEMM's `DG_JIT_CACHE_DIR` before first JIT compilation, defaulting to reusable per-user caching (`MEGATRON_KL0_DEEPGEMM_CACHE_MODE=reuse`) with explicit `DG_JIT_CACHE_DIR` override and fail-closed `isolated` mode for cold-start measurements.

6. **Logprob & Output-Layer Training Acceleration (`training/resp_logprob.py`, `training/sparse_output.py`, `kernels/det_logprob.py`)**
   - **Response log probabilities (`resp_logprob.py`)**: Slices logits to response rows only and skips redundant TP=1 `_maybe_all_reduce`, cutting 2K+16 training latency from 2,472.4 ms to 450.1 ms.
   - **Sparse output projection (`sparse_output.py`)**: Executes `output_layer` only on 128-row tiles overlapping response logit positions (skipping 77%–91% of tiles), dropping 2K+16 training to 391.6 ms with 100% bit-exact parity vs `train-rows/floor`.
   - **Deterministic log probabilities (`det_logprob.py`)**: Batch-size-invariant Triton logprob + entropy kernel drops 2K+16 training to 379.5 ms and 2K+512 to 405.2 ms (~1.21× native Megatron).

7. **Dual-Cache Incremental & Piecewise CUDA-Graphed Rollout (`rollout/cache/compact_dsa.py`, `rollout/cache/kda_cache.py`, `rollout/cache/batched_cache_v2.py`, `rollout/graph_decode.py`)**
   - **DSA**: Caches compressed KV, indexer keys, gates, and completed pool summaries. Batched decoding packs `B_local <= 128` live tokens into a single 128-row tile with a single batched TileLang `sparse_mla_fwd` launch.
   - **KDA**: Commits FP32 recurrent state strictly at 64-token chunk boundaries (`IS_VARLEN=True`, `safe_gate=False`) and replays only the bounded incomplete tail (`<64` rows) with short-conv history.
   - **Piecewise CUDA graphs (`graph_decode.py`)**: Captures static body graphs according to the layer layout (6 for four layers, 14 for eight and 22 for twelve) (separate `body_pool`) plus per-`(layer, seg_len, has_state)` KDA replay/commit graphs (separate `kda_pool`), keeping dynamic EP MoE dispatch/routed-experts/combine and DSA attention eager between graph segments. When `MEGATRON_KL0_GRAPH_MOE_STATIC=1` (default) and the MoE layer has no latent projection or shared-expert overlap, `shared_experts_compute` and `route` are captured into `_op_moe_pre` and the `shared_expert_output` residual add into `_op_moe_post`, removing eager Python/launch overhead around every MoE layer. During `_capture_graph`, FLA's 4-slot `@tensor_cache` is temporarily disabled (`FLA_DISABLE_TENSOR_CACHE=True`) and `maxsize=None`-cached `cu_seqlens` / `cu_seqlens_cpu` / `chunk_indices` are passed explicitly so graph replays remain valid across `optimizer.step()` updates.

8. **Cold-Cache FLA Triton Autotune Drift Across Sequence-Length Buckets & Backward Reductions (`determinism/fla_autotune.py`)**
   - Upstream FLA `l2norm_fwd_kernel` / `layer_norm_gated_fwd_kernel` (and their `_bwd_kernel` counterparts) include sequence-length bucket `NB = triton.cdiv(T, 65536)` in Triton autotuner keys, where `>= 32 threads/row` configs change FP32 `tl.sum(..., axis=1)` reduction order by 1 BF16 ULP relative to `<= 16 threads/row` configs.
   - Additionally, `causal_conv1d_bwd_kernel` has 10 FP32 reduction classes across `(BD, num_warps)` affecting `conv1d.weight` gradients, and `chunk_local_cumsum_vector_kernel` (`chunk_kda_bwd` reverse cumsum of `dg`) has 2 FP32 classes (`BS=32` vs `BS=64`) causing Step-0 KDA gate gradient divergence under independent cold Triton caches.
   - `fla_autotune.py` (`PIN_FLA_AUTOTUNE=1`, enabled by default) pins all active FLA `l2norm`, `layer_norm_gated`, `causal_conv1d`, `chunk_local_cumsum`, and KDA/GLA Triton `Autotuner` targets to canonical H200 single-config fast paths (`len(at.configs) == 1`), eliminating `.autotune.json` disk/in-process races and cutting cold-cache Step-0 overhead.
   - `audit/hashing.py` (`optimizer_param_map`, `resolve_optimizer_diff_keys`) and `training/trainer.py` (`{rank}-opt_map.json`) map every optimizer audit key (`idx.group.param`) to its model parameter name and DistributedOptimizer shard range for strict full-trajectory dual-run auditing.

9. **Slot-Based Continuous Batching (`rollout/continuous.py`, `rollout/graph_decode.py`, `rollout/cache/batched_cache_v2.py`)**
   - Reuses all planned static body CUDA graphs (`plan_piecewise_segments`) at fixed slot capacity `B_local <= 128` while admitting requests with heterogeneous prompt lengths, staggered response budgets, and dynamic EOS early stopping as slots free up.
   - **3-tier KDA dispatch**: (1) `uniform_mod` reuses the exact `seg_len` KDA graph whenever all `B_local` slots are active and share `L % 64` and `has_state` (even with different total lengths); (2) bucketed causal graphed hetero KDA (`seg_bucket in {16, 32, 48, 64}`, `any_commit in {False, True}`) executes heterogeneous lengths inside a single CUDA graph while skipping final-state writeback on non-commit steps; (3) 4-way `(commit, has_state)` eager fallback handles `<64`-token prompts before their first chunk commit.
   - **Heterogeneous DSA & zero-stall pipelining**: `BatchedDualRolloutV2` and `PiecewiseGraphDecoder` scatter active-slot KV/index projections into preallocated buffers (`pos_buf[inactive] = 1`), stage small host metadata through a depth-16 pinned ring (`_PinnedRing`) guarded by per-slot CUDA events, and synchronize multi-rank EP `[need_prefill, active_slots]` lockstep rounds over a cached CPU Gloo group (`_get_cpu_sync_group`, lifecycle-bound to `dist.group.WORLD` identity with collective `WORLD` `ReduceOp.MIN` backend agreement and `MEGATRON_KL0_CPU_SYNC=0` NCCL fallback, never asymmetrically swallowing `new_group` failures). `make_request_seed` derives collision-free, rank- and slot-invariant per-request seeds from `(base_seed, step_idx, request_id)`.
   - **Variable-length training**: `make_multi_batch` and `run_train_step` (`training/step.py`) accept per-sequence `resp_len` lists so completed continuous-batching sequences train and verify strict KL0 directly without padding responses to a uniform maximum length.

## Known Architectural Assumptions

- `PiecewiseGraphDecoder` (`rollout/graph_decode.py`) validates arbitrary N-layer GLM-5.3-Flash schedules via `integrations/glm5.graph_layout` and `plan_piecewise_segments` (supporting `KDA+Dense`, `DSA+MoE`, and `KDA+MoE` layers across 4L / 8L / 12L / 16L / 45L checkpoints, with 4L producing the exact 6-segment `seg_0..seg_5` schedule), with slot capacity `B_local <= tile` (`tile=128`).
- Launch scripts (`scripts/model_args_glm53.sh`, `scripts/run_e2e.sh`, `scripts/run_kl0.sh`) support arbitrary `NUM_LAYERS`, single-node EP4/EP8, and multi-node `NNODES`/`NODE_RANK`/`MASTER_ADDR`/`EP_SIZE` execution (TP1 PP1 CP1).
