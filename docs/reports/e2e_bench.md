# Stage 6 — 长回复 / 大 Batch 端到端吞吐对标：Shared Megatron (KL0) vs. Megatron + SGLang

- **日期**：2026-12-27
- **节点 / 容器**：`zjk04-h200-node006`（`cl-dsa-kv-20261225-1556`，镜像 `slime:h200-local`，`sglang 0.5.21`）
- **同硬件预算**：**4 × H200-141GB**，同 4-layer 实权重 `GLM-5.3-Flash`（3×KDA + 1×DSA，288 experts，vocab `154880`），同 2,048-token DAPO prompts（与 `sglang_bench.py` / `megatron_e2e.py` 一致）
- **远端日志目录**：`/local/e2e-bench-20261227/`（本地归档于 `results/`）

---

## 1. 参测配置说明

1. **Shared Megatron KL0（Batched Dual-Cache + P0/P1 + Triton `det_logprob` + `INDEXER_TILES=1`）**：
   - 4×H200 `EP4 TP1 PP1 CP1`，BF16 权重共享（零权重同步开销、零双引擎显存切换开销、严格 `train-inference KL = 0`）。
   - **批量解码优化（[batched_cache.py](../batched_cache.py)）**：将每张卡的 `B_local <= 128` 条并发序列打包进单个 128-row decode tile，一次性摊薄所有 dense/MoE/attention/`output_layer` GEMM 与 EP All-to-All 通信。
   - **串行对照（`kl0_seq_v2`）**：单条序列逐个 rollout（旧 `CompactDSA` + `KdaRollout`）。
2. **Megatron (Native non-det train) + SGLang 0.5.21（双引擎分离架构）**：
   - **SGLang `TP=4`（常规非确定性 FP8 + CUDA graphs，`disable_radix_cache=True`, `return_logprob=True`, `max_running_requests=64`）**：4 卡服务一个实例，吞吐上界。
   - **SGLang `DP=4`（实测 1 卡 `TP=1` 乘 4 副本的理想无 straggler 上界，即同 `B_global = 4 × B_local` 时延）**。
   - **SGLang `TP=4 --det`（`enable_deterministic_inference=True`）**：SGLang 开启自身确定性推理后的实测对照（注：仅保证推理侧确定性，**仍不保证与 Megatron 训练侧 KL=0**）。
   - **双引擎权重同步 / 休眠唤醒实测开销**（4-layer 实权重）：
     - `TP=4`：`release_memory_occupation = 13.99 ms`，`resume_memory_occupation = 1.64 ms`，`update_weights_from_disk = 1,272.58 ms`（注：实际在线 RL 采用 NCCL/IPC 内存广播，按 4-layer 实权重规模估算约 `150–400 ms`，而 80+ 层全量模型按比例放大；下表同时给出 **0ms Sync 下界（纯 Rollout + Native Train）** 与 **含磁盘同步（+1.27s）** 参考）。

---

## 2. 批量解码严零差审计（`kl0_batched_idxtiles`, `INDEXER_TILES=1`）

在叠加 [indexer_tiles.py](../../train-accel/indexer_tiles.py)（对 `PooledIndexer.weights_proj` 与 `index_kpool_compress_gate` 做 128-row 固定分块）后，**`BatchedDualRollout` 在所有长回复、大 batch 下全部达成 100% 比特级 KL=0**：

| 配置 `(R, B_global)` | 每卡并发 `B_local` | 审计 Token 总数 | `bit_diffs` | `max_abs_lp_diff` | 结论 |
|---|---:|---:|---:|---:|---|
| `R=512, B=4` | 1 | 2,048 | **0** | **0.0** | **100% Bit-Exact KL0** |
| `R=512, B=16` | 4 | 8,192 | **0** | **0.0** | **100% Bit-Exact KL0** |
| `R=512, B=64` | 16 | 32,768 | **0** | **0.0** | **100% Bit-Exact KL0** |
| `R=1024, B=16` | 4 | 16,384 | **0** | **0.0** | **100% Bit-Exact KL0** |
| **合计** | — | **59,392** | **0** | **0.0** | **零偏差通过** |

> 对比：未启用 `INDEXER_TILES=1` 的 `kl0_batched_v2` 在 `R=512/1024` 存在约 `0.05–0.10%` 孤立单点偏差（如 `31/32,768`）；启用 `INDEXER_TILES=1` 后全部归零，延迟开销仅 `+1.1%`（`28.45s → 28.68s`）。

---

## 3. 批量解码 vs. 串行解码（Megatron KL0 内部加速）

| `(R, B_global)` | 串行 KL0 Rollout (`kl0_seq_v2`) | 批量 KL0 Rollout (`kl0_batched_v2`) | Rollout 加速比 | E2E 加速比 |
|---|---:|---:|---:|---:|
| `R=16, B=4` (`B_local=1`) | 596.8 ms | 557.6 ms | 1.07× | 1.06× |
| `R=256, B=16` (`B_local=4`) | 35,135.8 ms | **9,534.5 ms** | **3.69×** | **3.38×** |
| `R=512, B=16` (`B_local=4`) | 69,544.4 ms | **18,634.4 ms** | **3.73×** | **3.55×** |
| `R=512, B=64` (`B_local=16`) | ~278 s (4×B16) | **28,450.4 ms** | **~9.8×** | **~8.4×** |

---

## 4. 完整端到端吞吐对标表（4 × H200，2K Prompt，3 次中位数）

| `(R, B)` | 生成 Token | **KL0 Batched** Roll / Train / **E2E** (`tok/s`) | **SG-TP4 + Nat** Roll / Train / **E2E (0-Sync)** (`tok/s`) | **SG-DP4 + Nat** Roll / **E2E (0-Sync)** (`tok/s`) | **SG-TP4-Det + Nat** Roll / **E2E (0-Sync)** (`tok/s`) | KL0 vs SG-TP4 (0-Sync) | KL0 vs SG-TP4-Det (0-Sync) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R=16, B=4` | 64 | 557.6 / 375.3 / **932.8 ms** (68.6) | 66.0 / 335.2 / **401.2 ms** (159.5) | 64.0 / **399.2 ms** (160.3) | 262.6 / **597.8 ms** (107.1) | 2.33× | **1.56×** |
| `R=256, B=4` | 1,024 | 8,109.1 / 386.6 / **8,495.8 ms** (120.5) | 684.5 / 324.3 / **1,008.9 ms** (1,015.0) | 730.6 / **1,055.0 ms** (970.6) | — | 8.42× | — |
| `R=512, B=4` | 2,048 | 16,061.4 / 414.6 / **16,476.0 ms** (124.3) | 1,352.5 / 335.4 / **1,688.0 ms** (1,213.3) | 1,447.3 / **1,782.8 ms** (1,148.7) | 6,983.1 / **7,318.5 ms** (279.8) | 9.76× | **2.25×** |
| `R=256, B=16` | 4,096 | 9,534.5 / 1,244.6 / **10,779.1 ms** (380.0) | 838.1 / 902.8 / **1,740.9 ms** (2,352.8) | 810.1 / **1,712.9 ms** (2,391.3) | — | 6.19× | — |
| `R=512, B=16` | 8,192 | 18,634.4 / 1,352.3 / **19,986.7 ms** (409.9) | 1,601.6 / 961.1 / **2,562.7 ms** (3,196.6) | 1,577.3 / **2,538.4 ms** (3,227.2) | 7,171.5 / **8,132.6 ms** (1,007.3) | 7.80× | **2.46×** |
| `R=512, B=32` | 16,384 | 21,980.7 / 2,606.0 / **24,586.8 ms** (666.4) | 1,863.7 / 1,803.5 / **3,667.2 ms** (4,467.7) | 1,746.9 / **3,550.4 ms** (4,614.7) | — | 6.70× | — |
| **`R=512, B=64`** | **32,768** | 28,450.4 / 5,128.3 / **33,578.7 ms** (**975.9**) | 2,316.6 / 3,491.9 / **5,808.5 ms** (5,641.4) | 2,028.3 / **5,520.1 ms** (5,936.1) | 8,176.4 / **11,668.3 ms** (2,808.3) | **5.78×** | **2.88×** |
| `R=1024, B=16` | 16,384 | 37,111.6 / 1,628.0 / **38,739.7 ms** (422.9) | 3,064.6 / 1,087.9 / **4,152.5 ms** (3,945.6) | 3,116.7 / **4,204.6 ms** (3,896.7) | — | 9.33× | — |

---

## 5. 深度结构性拆解与工程洞察

1. **训练侧差距已几乎抹平（1.21×–1.47×）**：
   - 在 `R=512, B=4` 下 KL0 训练步仅 `414.6 ms` vs Native `335.4 ms`（`1.24×`）；在 `R=512, B=64`（16 micro-batches/rank）下为 `5,128.3 ms` vs `3,491.9 ms`（`1.47×`），峰值显存仅 `55.54 GiB`（低于 Native `55.70 GiB`）。
2. **Rollout 解码是当前 E2E 差距的绝对主导（占 KL0 总耗时 85%–97%）**：
   - 相比非确定性 FP8 + CUDA Graphs 的 SGLang，KL0 Batched 在 `R=512, B=64` 下的 rollout 为 `28.45s` vs `2.32s`（`12.3×`），端到端差距收敛到 **`5.78×`**（若对比开启 `--det` 的 SGLang `TP=4`，端到端差距仅 **`2.88×`**，而 `R=16, B=4` 仅 **`1.56×`**，且叠加离线磁盘同步 +1.27s 后 `R=16, B=4` 下 KL0 `932.8 ms` 甚至**反超**双引擎 `1,674 ms`）。
3. **KL0 Batched Rollout 慢在何处（逐项拆解每 decode step ~53.1 ms @ B=64，~31.3 ms @ B=4）**：
   - **无 CUDA Graph，纯 Python Eager 调度**：每步 decode 在 4 层中逐层走 Megatron `m(...)` + `DataIterator` + `sm.get_batch` + 4 次 EP All-to-All + `BatchedDsaLayer` 中 `B_local` 次 Python `for` 循环调 `dsa_select` + `SparseMLA`（`B=64` 即 `16` 次串行 Python launch）。
   - **BF16 权重带宽 vs SGLang FP8**：KL0 当前以 BF16 执行 288-expert MoE + 全层线性投影（权重读取量 2× 于 FP8），且未做连续批处理（continuous batching）与 CUDA Graph 捕获。
   - **固定 `128`-row tile 填充开销在 `B_local=1..16` 下尚有 8×–128× 的空行冗余**：一旦把 `B_local` 推到 `64–128`（即 `B_global=256–512`），同一 128-row tile 的计算密度还会继续近似线性拉升，但前提是把 `BatchedDsaLayer` 内部的 `B_local` 次 `SparseMLA`/`dsa_select` 循环向量化为单次 batched kernel，并为 decode loop 引入 CUDA Graph。
4. **下一阶段缩小 E2E 差距的最高收益路线（P2）**：
   - **P2-a（向量化 `BatchedDsaLayer` + 去 `sm.get_batch` 胶水）**：将 `for b in range(B_local)` 的 `dsa_select` 与 `SparseMLA` 合并为单次 batched launch，并直接在 decode 循环复用预分配 `packed_seq_params` buffer（消除每步 ~10–20 ms host 开销）。
   - **P2-b（Megatron Decode CUDA Graph）**：单 128-row 固定形状 decode tile 天然是静态 shape，非常契合 CUDA Graph 捕获，可把 `B_local=16..64` 的单步延迟从 `30–50 ms` 压向 `5–10 ms` 级，把与 SGLang-Det 的 E2E 差距压到 `1×–1.5×` 区间。
