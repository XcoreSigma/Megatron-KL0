# Stage 6 — 训练端 KL0 加速（P0 / P1 / Triton `det_logprob` / `INDEXER_TILES`）实验报告

- **日期**：2026-12-27
- **节点 / 容器**：`H200-node`（`cl-dsa-kv-20261225-1556`，镜像 `slime:h200-local`，4×H200 EP4 TP1 PP1 CP1）
- **模型配置**：4-layer 实权重 `GLM-5.3-Flash`（3×KDA + 1×DSA，288 experts，vocab `154880`，`bf16` 训练，HF 权重来自 `/local/train-rows-20261226-0906/hf`）
- **远端日志目录**：`/local/train-accel-20261227/`（本地归档于 `results/`）

---

## 1. 核心优化项

1. **P0（[resp_logprob.py](../../src/megatron_kl0/determinism/resp_logprob.py)）**：
   - 将 `slime.backends.megatron_utils.loss.get_log_probs_and_entropy` 替换为**仅计算 active response rows**，跳过 prompt 与 padding 行（2K+16 场景下将 logprob 计算行数从 ~2,176 降到 16）。
   - 对 `slime.utils.ppo_utils._maybe_all_reduce` 在 `TP=1` 下跳过无意义 `dist.all_reduce` host-dispatch 开销。
2. **P1（[sparse_output.py](../../src/megatron_kl0/determinism/sparse_output.py)）**：
   - Hook `sm.get_batch` 与 `output_layer.forward`，在训练前向/反向中只执行覆盖 response logit 行 `[offset + total_len - resp_len - 1, offset + total_len - 1)` 的 128-row active tiles；对 2K+16 跳过 **91.4%（1,024 / 1,120）** tiles，对 2K+512 跳过 **77.4%（1,040 / 1,344）** tiles。
   - Eval / `CP>1` 自动透明退化为 dense 128-row tiling，无侵入修改上游代码。
3. **P0+ Triton `det_logprob`（[det_logprob.py](../../src/megatron_kl0/determinism/det_logprob.py)）**：
   - Batch-size-invariant 逐行固定 `BLOCK_V=4096` 归约树 Triton 前/反向核函数（1 次 launch 完成任意行数 `N`），消除 `LP_CHUNK=1` 在长回复（`R=512`）下的 `O(R)` Python/CUDA launch 开销，同时保持 `N=1`（采样）与 `N=512`（训练）逐比特一致。
4. **长回复 KL0 尾差根因修复 `INDEXER_TILES`（[indexer_tiles.py](../../src/megatron_kl0/determinism/indexer_tiles.py)）**：
   - 发现 `PooledIndexer.forward` 与 `dsa_cache.project` 直接调用 `F.linear(x.float(), self.weights_proj.weight.float())` 与 `F.linear(x, index_kpool_compress_gate)`，绕过了 `tiled.install(model, "attn")` 对 `nn.Linear.forward` 的 128-row 分块。
   - 当回复拉长（`R=512/1024`，总长跨过 2,560 行）时，FP32 `weights_proj` 在不同 M 下的 1-ULP 差异会偶发翻转 `pooled_indexer_topk` 的临界 tie，造成约 `1/2048` 孤立单点偏差。
   - 改为 128-row 固定分块后，所有单序与批量长回复（`R=512/1024, B=4..64`）全部达成 **100% 严零差**。

---

## 2. 严零差审计结果（Bit-Exact Audits）

| 审计运行 | 配置 | 步数 × 长度 | KL0 位置零差 | 对比基线 `train-rows/floor`（梯度/参数/Adam） | P1 `output_layer` 跳过率 |
|---|---|---|---:|---|---:|
| `p0_audit16_v4` vs `p01_audit16_v4` | P0 vs P0+P1 | 16 步 × 2K+16 | **1,024 / 1,024 (0 diff)** | 互比 `tok=0, lp=0, loss=0, grad=0, upd=0, adam=0` | 91.4% (256/280) |
| `p01_audit16_mirror` | P0+P1 (`MIRROR=1`) | 16 步 × 2K+16 | **1,024 / 1,024 (0 diff)** | **vs `floor` 严零差：`tok=0, lp=0, loss=0, grad=0, upd=0, adam=0`**（15,360 grad + 38,016 param） | 91.4% (1,024/1,120) |
| `p01_triton_long512` (对照) | P0+P1+Triton (无 `INDEXER_TILES`) | 3 步 × 2K+512 | 6,135 / 6,144 (9 孤立点) | 定位 `weights_proj` 未 128-row 分块 | 75.8% |
| **`p01_triton_long512_v2`** | **P0+P1+Triton + `INDEXER_TILES=1`** | **3 步 × 2K+512** | **6,144 / 6,144 (0 diff)** | **`different=0, logit_mismatches=0, max_logit_diff=0.0, max_abs=0.0`** | **75.8% (47/62)** |

> 单元测试（H200）：`CUDA_VISIBLE_DEVICES=4 python3 -m unittest test_accel.py -v` 6/6 通过（1.222s），验证 `det_logprob` `N=1` vs `N=64` 在 `V=154880` 上 `int32` 逐比特相等且 FP64 梯度检查误差 `< 1e-5`。

---

## 3. 固定 Token 训练吞吐对标（16 步，去前 4 步预热取 worst-rank 稳态中位数）

历史基线参考（同硬件同 2K+16 输入，见 `experiments/stage6/train-rows/`）：
- 原始 KL0（全序列 `LP_CHUNK=1` + `TRAIN_PAD=fixed`）：**`2,472.36 ms`**
- `train-rows/floor`（仅 `TRAIN_PAD=floor`）：**`2,472.36 ms`**（受限于全序列 `LP_CHUNK=1`）
- 早期 P0 预估基准：`450.06 ms`

本次 8 组同场实测（`results/bench_summary.csv`）：

| 运行名 | 序列长度 | 模式 | 稳态中位 `train_ms` | 稳态均值 `train_ms` | 峰值显存 | 相对 Native | 相对原 KL0 (2,472 ms) | 与 `floor` `grad_norm` 严零差 | P1 跳过率 |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `native_16` | 2K + 16 | Native non-det (`LP_CHUNK=256`) | **313.83 ms** | 317.99 ms | 55.37 GiB | 1.00× | — | 0/64 | — |
| `p0_lp1_16` | 2K + 16 | KL0 + P0 (`LP_CHUNK=1`) | **444.41 ms** | 451.23 ms | 55.13 GiB | 1.42× | **5.56× faster** | **64/64** | — |
| `p01_lp1_16_run` | 2K + 16 | KL0 + P0 + P1 (`sparse_output`) | **391.59 ms** | 394.00 ms | 55.12 GiB | **1.25×** | **6.31× faster** | **64/64** | **91.4%** |
| `p01_triton_16_run` | 2K + 16 | KL0 + P0 + P1 + Triton `det_logprob` | **379.46 ms** | 383.58 ms | 55.12 GiB | **1.21×** | **6.52× faster** | 独立自洽归约树 | **91.4%** |
| `native_512_run` | 2K + 512 | Native non-det (`LP_CHUNK=256`) | **348.13 ms** | 349.20 ms | 56.02 GiB | 1.00× | — | — | — |
| `p0_lp1_512_run` | 2K + 512 | KL0 + P0 (`LP_CHUNK=1` 逐行) | **790.58 ms** | 793.49 ms | 55.62 GiB | 2.27× | — | — | — |
| `p01_lp1_512_run` | 2K + 512 | KL0 + P0 + P1 (`LP_CHUNK=1` 逐行) | **739.39 ms** | 741.35 ms | 55.62 GiB | 2.12× | — | — | **77.4%** |
| **`p01_triton_512_run`** | **2K + 512** | **KL0 + P0 + P1 + Triton `det_logprob`** | **438.17 ms** | **445.08 ms** | **55.62 GiB** | **1.26×** | — | 6,144/6,144 实测严零差 | **77.4%** |

## 4. 关键结论

1. **短回复训练（2K+16）**：P0 + P1 把 KL0 训练步压到 **`391.59 ms`**（与 `floor` 100% 比特级一致，**6.31× 提速**，仅比非确定性 Native 慢 **24.8%**）；启用 Triton `det_logprob` 进一步降至 **`379.46 ms`**（仅慢 **20.9%**）。
2. **长回复训练（2K+512）**：原生 `LP_CHUNK=1` 逐行循环会随回复长度线性退化到 `790.58 ms`（`2.27×` Native）；**P0 + P1 + Triton `det_logprob`** 将其直接压回 **`438.17 ms`**（**1.80× 提速**，仅比 Native 慢 **25.9%**），彻底解决长回复训练侧扩展瓶颈。
3. **显存**：因 P1 跳过非活跃 `output_layer` tiles，KL0 峰值显存（`55.12–55.62 GiB`）反而比 Native（`55.37–56.02 GiB`）更低 `0.25–0.40 GiB`。
