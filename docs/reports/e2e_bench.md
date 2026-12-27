# Stage 6 — Shared Megatron (KL0) P1 & P2 End-to-End Throughput vs. Megatron + SGLang 0.5.21

- **Hardware**: 4 × H200-141GB (`EP4 TP1 PP1 CP1` for Megatron; `TP=4` / `DP=4` for SGLang 0.5.21)
- **Model & Workload**: 4-layer real HF `GLM-5.3-Flash` (3×KDA + 1×DSA, 288 experts, vocab `154,880`), 2,048-token DAPO prompts, BF16 weights for Megatron KL0, FP8 + CUDA Graphs for SGLang Fast.

## 1. P2 Optimization Stack (Strict Bit-Exact KL0 Preserved)

1. **P2-a (Eager Vectorized Operators & Zero-Alloc Dual Cache)**:
   - `fast_mhc.py`: Fuses 20-iteration Sinkhorn + 4-stream `mhc_pre` / `mhc_post` in Triton (8 calls/step `8.47 ms → 1.30 ms`, **6.5×** faster; identical Triton forward in train & eval).
   - `fast_dsa.py`: Batch/length-invariant IEEE FP32 Triton `triton_indexer_scores` (`[32,128] @ [128,64]` per CTA) + batched stable top-k + single-launch TileLang `sparse_mla_fwd` (`B_local=16`: select `15.70 ms → 0.30 ms` **52×**, MLA `11.33 ms → 0.53 ms` **21.5×**).
   - `batched_cache_v2.py`: Contiguous pre-allocated KDA/DSA buffers, permanently cached `cu_seqlens_cpu`, and optional `MOE_MASK_DUMMY=1` (`[:B]` slicing before EP4 All-to-All).
2. **P2-b (Piecewise CUDA-Graphed Decode + Fast MoE Eval Pack)**:
   - `graph_decode.py`: Captures 6 static body graphs (`seg_0..5`) + per-offset `(layer, L%64, has_state)` direct `l2norm_fwd + chunk_kda_fwd` graphs across persistent fixed-address cache buffers; disables FLA's bounded (size=4) `@tensor_cache` during capture and passes explicit permanent `chunk_indices` to eliminate dangling graph pointers; graphs remain valid across rollouts and in-place `opt.step()` weight updates.
   - `fast_moe_pad.py`: Eliminates autograd `Pack/Unpack` and GPU→CPU `sizes.tolist()` sync in eval decode.

## 2. Strict KL0 Audit (`rep=0` Capture + `rep=1` Post-`opt.step()` Replay)

Across all 11 benchmark configurations (`R=16..1024, B=4..512`), **`1,079,424 / 1,079,424`** response positions matched with **`0` FP32 bit diffs** and **`max_abs_lp_diff = 0.0`**.

## 3. E2E Comparison (4 × H200, 2K Prompt, 3-Run Median, 0-Sync Lower Bound for SGLang)

| `(R, B)` | Gen Toks | P1 KL0 E2E (`tok/s`) | **P2-b KL0 Graph** Roll / Train / **E2E** (`tok/s`) | SG-TP4-Det + Nat Roll / **E2E (0-Sync)** (`tok/s`) | SG-TP4-Fast + Nat Roll / **E2E (0-Sync)** (`tok/s`) | P2-b vs SG-Det | P2-b vs SG-Fast |
|---|---:|---:|---:|---:|---:|---:|---:|
| `16:4` | 64 | 932.8 ms (68.6) | 163.1 / 358.3 / **521.4 ms** (122.7) | 262.6 / 597.8 ms (107.1) | 66.0 / 401.2 ms (159.5) | **1.15× faster** | 1.30× |
| `256:4` | 1,024 | 8,495.8 ms (120.5) | 1,647.4 / 372.9 / **2,020.3 ms** (506.8) | — | 684.5 / 1,008.9 ms (1,015.0) | — | 2.00× |
| `512:4` | 2,048 | 16,476.0 ms (124.3) | 3,298.9 / 405.2 / **3,704.1 ms** (552.9) | 6,983.1 / 7,318.5 ms (279.8) | 1,352.5 / 1,688.0 ms (1,213.3) | **1.98× faster** | 2.19× |
| `256:16` | 4,096 | 10,779.1 ms (380.0) | 1,934.7 / 1,190.3 / **3,125.1 ms** (1,310.7) | — | 838.1 / 1,740.9 ms (2,352.8) | — | 1.80× |
| `512:16` | 8,192 | 19,986.7 ms (409.9) | 3,610.2 / 1,312.9 / **4,923.1 ms** (1,664.0) | 7,171.5 / 8,132.6 ms (1,007.3) | 1,601.6 / 2,562.7 ms (3,196.6) | **1.65× faster** | 1.92× |
| `512:32` | 16,384 | 24,586.8 ms (666.4) | 4,046.4 / 2,525.8 / **6,572.2 ms** (2,492.9) | — | 1,863.7 / 3,667.2 ms (4,467.7) | — | 1.79× |
| **`512:64`** | **32,768** | 33,578.7 ms (975.9) | **4,942.8 / 4,953.0 / 9,895.7 ms** (**3,311.3**) | 8,176.4 / 11,668.3 ms (2,808.3) | 2,316.6 / 5,808.5 ms (5,641.4) | **1.18× faster** | **1.70×** |
| `1024:16` | 16,384 | 38,739.7 ms (422.9) | 6,977.6 / 1,595.3 / **8,572.9 ms** (1,911.1) | — | 3,064.6 / 4,152.5 ms (3,945.6) | — | 2.06× |

## 4. Full 128-Row Tile Saturation Scaling (`R=512, B=64..512`, Strict KL0)

| `(R, B)` | `B_local` | Tile Fill | Pre / Dec / **Roll** | Roll `tok/s` | Train | **E2E** | **E2E `tok/s`** | Roll Share | Peak VRAM | KL0 Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `512:64` | 16 | 12.5% | 1.01s / 3.92s / **4.94 s** | 6,629.5 | 4.95 s | **9.90 s** | 3,311.3 | 49.9% | 56.75 GiB | 0 / 65,536 |
| `512:128` | 32 | 25.0% | 2.05s / 4.62s / **6.70 s** | 9,786.7 | 9.82 s | **16.51 s** | 3,968.3 | 40.5% | 56.54 GiB | 0 / 131,072 |
| `512:256` | 64 | 50.0% | 4.09s / 6.35s / **10.49 s** | 12,499.7 | 19.51 s | **29.99 s** | 4,370.2 | 35.0% | 58.66 GiB | 0 / 262,144 |
| **`512:512`** | **128** | **100%** | 8.06s / 7.66s / **15.82 s** | **16,571.4** | 39.07 s | **54.89 s** | **4,776.1** | **28.8%** | **62.77 GiB** | **0 / 524,288** |
