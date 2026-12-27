# 训练端剩余耗时剖析与 KL0 性能开销实测 · 2026-12-27

2026-12-27（北京时间），H200-006（`zjk04-h200-node006`）容器 `cl-dsa-kv-20261225-1556`，GPU 4–7（0–3 卡及宿主机常驻服务全程 0% 利用率）。沿用 4 层真实 HF 权重（288 专家、BF16、EP4、TP/PP/CP=1）、固定优势、16 步（前 4 步预热，后 12 步统计）DAPO 约 2K 提示 + 16 token 回复负载。未改动历史目录 `/local/train-rows-20261226-0906` 及上游 Megatron/slime 仓库。

**核心结论**
1. **剩余 ~2.48 s 的真实构成**：`output_layer` 实际输出 `[2176, 1, 154880]` / `[2304, 1, 154880]`，`loss_logits` 实际输入 `[1, 2176, 154880]` / `[1, 2304, 154880]`（整段 prompt+padding+response 全量送入 `slime` 的 `get_log_probs_and_entropy`）。由于 KL0 启用了 `LP_CHUNK=1`，`_ChunkedLogProbEntropy` 在前向与反向各逐行循环 2,176/2,304 次，且 TP=1 时 `_maybe_all_reduce` 未跳过单卡 `dist.all_reduce`，单步触发 **15,232 次冗余 `all_reduce`**（前向 `2176×4=8704` + 反向 `2176×3=6528`；全步仅 4 次真实 `all_reduce`）与 **12.9 万–13.6 万次 CUDA kernel 发射**。在 `trace`（`DETAIL=cpu`）最慢 rank 上，`logprob`（893.79 ms）+ `bw.schedule`（1,018.89 ms，绝大部分为逐行 logprob 反向重算）+ `comm.all_reduce`（542.06 ms）三项合计 **2,454.73 ms（占 traced 总时长 80.84%）**；CUPTI 实测最慢 rank 全部 CUDA kernel 总执行时长仅 **640.37 ms**，其余约 1.9 s 为 Python/c10d/autograd 调度开销。
2. **原生 Megatron vs 当前 KL0 总开销**：同卡、同 4 层 HF 初态、同 64 条固定 rollout token 序列下，原生非确定性 Megatron 训练步（`native_base`）稳态中位数 **308.28 ms**（均值 **315.38 ms**，末次复测 `native_base2` 中位数 311.05 ms），当前全套 KL0 配置（`kl0_full`，64/64 `grad_norm` 与 `train-rows/floor` 逐位一致）稳态中位数 **2,472.36 ms**（均值 **2,477.75 ms**），总开销 **+2,164.08 ms（+702.0%，8.02×）**。
3. **实现副产物 vs KL0 固有开销**：上述 +2,164.08 ms 中，**+2,022.30 ms（93.4%）** 纯属“对 prompt+padding 全序列做 `LP_CHUNK=1`”的实现副产物。仅将 `get_log_probs_and_entropy` 改为先切片出 **16 个有效响应行**再做 `LP_CHUNK=1`（`kl0_resp_lp1_v2`），训练步立即从 **2,472.36 ms 降至 450.06 ms（提速 5.49×，-81.8%）**，峰值显存略降至 **55.13 GiB**，且 **64/64 个 rank-step 的 `grad_norm` 仍与 `kl0_full` / `train-rows/floor` 逐位一致**。剔除该副产物后，剩余 KL0 约束相对原生 Megatron 的真实训练开销为 **+141.78 ms（+46.0%，1.46×）**，其中几乎全部来自 **128 行投影切分（`TILED+MHC+ROUTER`，+151.70 ms）** 与 **稳定 DSA 索引（`STABLE_IX=1`，+19.85 ms）**，而 **`TRAIN_PAD=floor`（-10.62 ms）** 与 **Persistent CTA DSA 反向（-15.38 ms）** 均快于原生实现。

---

## 一、环境恢复与实验目录

- 登录方式：经集群跳板机严格主机密钥校验登录 H200-006 计算节点。
- 容器恢复：检查宿主机 8 卡空闲（常驻编码服务每卡 4,570–5,654 MiB、0% 利用率）、`docker top cl-dsa-kv-20261225-1556` 仅含 `sleep` 且 `AutoRemove=false`；因容器内出现既有 NVML 报错，执行 `docker restart -t 2 cl-dsa-kv-20261225-1556` 恢复 8 卡（`torch.cuda.device_count() == 8`，CUPTI 可用），`/local/train-rows-20261226-0906` 的 `records.sha256`、`deps.sha256` 和 `floor-source/sources.sha256` 校验通过。
- 实测 1 远端目录：`/local/train-profile-20261227`，本地归档：[results/](results/)。
- 实测 2 远端目录：`/local/kl0-cost-20261227`，本地脚本与归档：[kl0-cost/](kl0-cost/)、[kl0-cost/results/](kl0-cost/results/)。
- 实验结束后复查宿主机 8 卡显存恢复基线（4,570–5,654 MiB、0% 利用率），容器内仅余 `sleep`。

---

## 二、实测 1：训练端剩余耗时分段剖析（`train-profile`）

### 执行命令与校验

```bash
bash prepare.sh /local/train-rows-20261226-0906 /local/train-profile-20261227
cd /local/train-profile-20261227
bash monitor.sh trace &    GPUS=4,5,6,7 PORT=39721 DETAIL=cpu  bash profile.sh trace
bash monitor.sh tracegpu & GPUS=4,5,6,7 PORT=39722 DETAIL=both bash profile.sh tracegpu
```

- 归档校验：[trace.sha256](results/trace.sha256)、[tracegpu.sha256](results/tracegpu.sha256) 及对应 `-source/sources.sha256` 均通过。
- 数值回归：本机执行 `python3 verify_trace.py results/trace` 与 `python3 verify_trace.py results/tracegpu`，均通过全部 **64 个 rank-step** 的输入、初始 HF 权重、采样 token、FP32 logprob 与梯度范数校验（对照 `../train-rows/results/floor`）。
- 计时口径：去前 4 步预热，后 12 步中 6 步关闭事件（`plain`）、6 步开启区间记录（`traced`）：
  - `trace`（`DETAIL=cpu`，无 CUPTI 残留开销）：`plain` 中位数 **2,517.40 ms**（均值 2,571.10 ms），`traced` 中位数 **2,986.37 ms**（均值 3,060.97 ms，约 469 ms 为 15,317–16,213 对 CUDA 事件的记录开销），峰值显存 **55.23 GiB**。
  - `tracegpu`（`DETAIL=both`，第 3 步开启 CUPTI 采集 kernel，结束后存在约 615 ms 残留观测开销）：`plain` 中位数 3,132.92 ms，`traced` 中位数 3,628.93 ms；kernel 明细仅取第 3 步 CUPTI 统计，不与 `trace` 墙钟混用。

### 实际张量形状与分段耗时明细（`trace`，最慢 rank，6 步均值）

- `output_layer` 输出形状：`[2176, 1, 154880]`（序列补齐 2,176）或 `[2304, 1, 154880]`（序列补齐 2,304）。
- `loss_logits` 传入 `get_log_probs_and_entropy` 形状：`[1, 2176, 154880]` 或 `[1, 2304, 154880]`。

完整明细见 [trace_breakdown.csv](results/trace_breakdown.csv) 与 [trace_ranks.csv](results/trace_ranks.csv)。

| 阶段 / 细分区间 | 归属阶段 | 均值 (ms) | 中位数 (ms) | 占 traced 比例 | 说明 |
|---|---|---:|---:|---:|---|
| `bw.schedule` | backward | 1,018.89 | 996.61 | 33.55% | 绝大部分为 `_ChunkedLogProbEntropy.backward` 2,176/2,304 次逐行重算 |
| `logprob` | logprob | 893.79 | 807.30 | 29.43% | `get_log_probs_and_entropy` 前向逐行循环（不含已单列的 `all_reduce`） |
| `comm.all_reduce` | collective | 542.06 | 535.81 | 17.85% | 单步 15,236 次调用，其中 15,232 次为 TP=1 下的冗余 `_maybe_all_reduce` |
| `re.L3.mlp` | recompute | 135.82 | 147.12 | 4.47% | 含 2,176 长度 rank 早到后等待 2,304 长度 rank EP `all_to_all` 同步的空等 |
| `bw.output_layer` | backward | 52.22 | 52.19 | 1.72% | 128 行切分输出头反向（17–18 个 chunk 依次 dW 累加） |
| `opt.step` | optimizer | 51.68 | 51.68 | 1.70% | FusedAdam 更新 |
| `finalize_grads` | finalize_grads | 48.20 | 47.69 | 1.59% | 梯度归约与范数计算 |
| `fw.dsa_index` | forward | 29.53 | 29.14 | 0.97% | `STABLE_IX=1` 128×128 FP32 `torch.einsum` 稳定索引 |
| `bw.L0/1/2.mlp` 合计 | backward | 40.13 | — | 1.32% | 3 层稠密 MLP 反向各约 13.38 ms |
| `bw.L0/1/2.kda` 合计 | backward | 35.02 | — | 1.15% | 3 层 KDA 反向各约 11.67 ms |
| `bw.persistent_dsa` | backward | 9.56 | 9.56 | 0.31% | Persistent CTA 确定性 DSA 反向 |
| `bw.L3.mlp.experts` | backward | 9.37 | 9.39 | 0.31% | `TRAIN_PAD=floor` 专家反向 |
| 其余全部区间合计 | — | 170.40 | — | 5.61% | 前向其余层（~69.8 ms）、其余重算/反向/清零等 |

### CPU 剖析与 CUPTI Kernel 佐证

- **`trace/0-cpu.json`（第 2 步 `cProfile`）**：
  - `vocab_parallel_softmax` 被调用 **4,352 次**（`2176×2`，inclusive 1,171.49 ms）；
  - `distributed_c10d.all_reduce` 被调用 **15,236 次**（self 469.36 ms）；`_maybe_all_reduce` 被调用 **8,710 次**（self 374.87 ms）；
  - `ppo_utils.py:470 backward` 与 `torch.autograd.grad` 各调用 **2,176 次**（inclusive 388.06 ms）。
  - 核对 `/root/slime/slime/backends/megatron_utils/loss.py:555-615` 与 `/root/slime/slime/utils/ppo_utils.py:346`：`get_log_probs_and_entropy` 先在全序列 `[T, V]` 上运行 `calculate_log_probs_and_entropy` 再切片提取 16 个响应位置；`_maybe_all_reduce` 未判断 `world_size > 1`，导致 TP=1 仍进入 Python `c10d` 包装层。
- **`tracegpu/{0..3}-kernels.json`（第 3 步 CUPTI）**：
  - 最慢 rank（rank 2，序列长度 2,304）：单步共发射 **136,021 次** CUDA kernel，累计 GPU kernel 执行时间仅 **640.37 ms**（前 5 位为 GEMM `nvjet_sm90_tss_128x256` 53.13 ms、BF16 add 37.66 ms、`max` reduce 4,608 次共 36.80 ms、FP32 mul 27.75 ms、`sum` reduce 5,131 次共 24.39 ms）。
  - 较快 rank（rank 0/1，序列长度 2,176）：`ncclDevKernel_AllGather_RING_LL` 占 190.8–200.3 ms，印证快 rank 因少 128 次 `LP_CHUNK=1` 循环而提前到达同步点等待。

---

## 三、实测 2：原生 Megatron 基线对照与 KL0 分项消融（`kl0-cost`）

### 实验设计

- **严格同输入**：在 `/local/kl0-cost-20261227` 中，全部 16 组配置均直接加载 `train-rows/floor/{0..3}-kl{0..15}.json` 中完全相同的 64 条 rollout token 序列（校验 `tokens_sha256` 与 4-rank 初始 HF 参数摘要 16/16 组全同），避免采样分叉引入序列长度或路由差异。
- **计时口径**：关闭事件插桩、诊断哈希和全词表比对；每步执行 `dist.barrier(); torch.cuda.synchronize()` 后记时 `sm.train_one_step` 至 `torch.cuda.synchronize()`；去掉前 4 步预热，按后 12 步每步最慢 rank 统计均值、中位数与峰值显存（`max_memory_allocated`）。
- **原生基线配置（`native_base`）**：`DET_MODE=0`（移除 `--deterministic-mode`，`NVTE_ALLOW_NONDETERMINISTIC_ALGO=1`，取消 `CUBLAS_WORKSPACE_CONFIG` / `CUDA_DEVICE_MAX_CONNECTIONS` / `NCCL_ALGO` / `NCCL_NVLS_ENABLE`，恢复 `allow_bf16_reduced_precision_reduction=True`；保留单机 `--network none` 所需的 `NCCL_IB_DISABLE=1`、`NCCL_SOCKET_IFNAME=lo`、`GLOO_SOCKET_IFNAME=lo`、`NCCL_CUMEM_ENABLE=0`）、`LP_CHUNK=256`、`CAUSAL_DIAG=0`（原生 FLA `safe_gate=True`）、关闭 `TILED`/`MHC_TILES`/`ROUTER_TILES`/`STABLE_IX`、`TRAIN_PAD=native`（原生 `TEGroupedMLP`，无补齐）、`DSA_BACKEND=atomic`（原生 TileLang 算子）。
- **失败记录保留**：首版 `kl0_resp_lp1` 因 `resp_logprob.py` 漏返 `(torch.empty((0,)), res)` 首项空张量退出，原始日志保留在 [kl0_resp_lp1.log](kl0-cost/results/kl0_resp_lp1.log)，修正后使用新作业名 `kl0_resp_lp1_v2` 完成。

### 16 组实测汇总（GPU 4–7，后 12 步最慢 rank）

完整逐运行汇总见 [summary.csv](kl0-cost/results/summary.csv)，逐步数据见 [steps.csv](kl0-cost/results/steps.csv)，归档校验清单见 [records.sha256](kl0-cost/results/records.sha256)（全部通过；全部 16 组 `gpu.log` 中 0–3 卡最高利用率均为 0.0%）。

| 作业名 | 配置说明 | 均值 (ms) | 中位数 (ms) | 相对原生中位差 (ms) | 倍率 (中位) | 峰值显存 (GiB) | `grad_norm` 逐位一致 |
|---|---|---:|---:|---:|---:|---:|---:|
| `native_base` | 原生非确定性 Megatron 基线（首次） | 315.38 | **308.28** | 0.00 | 1.00× | 55.37 | 0/64 |
| `native_base2` | 原生基线（全套末次复测，检验漂移） | 318.05 | 311.05 | +2.77 | 1.01× | 55.37 | 0/64 |
| `kl0_full` | **当前推荐全套 KL0 训练配置** | 2,477.75 | **2,472.36** | **+2,164.08** | **8.02×** | 55.22 | **64/64** |
| `kl0_lp256` | 全套 KL0 仅改 `LP_CHUNK=256` | 457.41 | **452.25** | **+143.97** | **1.47×** | 55.37 | 24/64 |
| `kl0_resp_lp1_v2` | **全套 KL0 仅对 16 响应行做 `LP_CHUNK=1`** | 450.94 | **450.06** | **+141.78** | **1.46×** | **55.13** | **64/64** |
| `add_lp1` | 原生 + `LP_CHUNK=1`（全序列逐行） | 2,435.19 | 2,455.39 | **+2,147.11** | 7.96× | 55.22 | 0/64 |
| `add_tiles` | 原生 + 全部 128 行投影切分（`TILED+MHC+ROUTER`） | 469.00 | 459.98 | **+151.70** | 1.49× | 55.37 | 0/64 |
| ↳ `add_tiled_mlp` | 原生 + 仅稠密 `MLP` 128 行切分 | 368.06 | 362.98 | +54.70 | 1.18× | 55.37 | 0/64 |
| ↳ `add_tiled_out` | 原生 + 仅 `output_layer` 128 行切分 | 366.71 | 361.44 | +53.16 | 1.17× | 55.37 | 0/64 |
| ↳ `add_tiled_attn` | 原生 + 仅注意力 `Linear` 128 行切分 | 354.98 | 350.77 | +42.49 | 1.14× | 55.37 | 0/64 |
| ↳ `add_mhc_rtr` | 原生 + 仅 `mHC + Router` 128 行切分 | 322.61 | 319.81 | +11.53 | 1.04× | 55.37 | 0/64 |
| `add_stable_ix` | 原生 + `STABLE_IX=1`（稳定 DSA 索引） | 333.20 | 328.13 | **+19.85** | 1.06× | 55.37 | 0/64 |
| `add_kda` | 原生 + `CAUSAL_DIAG=1`（KDA 因果对角块） | 316.79 | 312.21 | **+3.93** | 1.01× | 55.37 | 0/64 |
| `add_det_env` | 原生 + 确定性环境与开关（`DET_MODE=1`, `NO_BF16_RED=1`） | 316.83 | 312.12 | **+3.84** | 1.01× | 55.37 | 0/64 |
| `add_moe_floor` | 原生 + `TRAIN_PAD=floor`（MoE 256 行下限） | 302.39 | 297.66 | **-10.62** | 0.97× | 55.37 | 0/64 |
| `add_pcta` | 原生 + `DSA_BACKEND=persistent`（Persistent CTA 反向） | 297.79 | 292.90 | **-15.38** | 0.95× | 55.37 | 0/64 |

### 加法自洽性与关键洞察

- **自洽校验**：除 `LP_CHUNK=1` 外的 6 项单项增量之和为 `+151.70 + 19.85 + 3.93 + 3.84 - 10.62 - 15.38 = +153.32 ms`，与全套实测 `kl0_lp256 - native_base = +143.97 ms`、`kl0_resp_lp1_v2 - native_base = +141.78 ms` 高度吻合；4 项切分子项之和 `54.70 + 53.16 + 42.49 + 11.53 = +161.88 ms`，与合项 `add_tiles = +151.70 ms` 一致。首末两次 `native_base` 仅差 2.77 ms（0.9%），排除温漂与共租干扰。
- **为什么 `TRAIN_PAD=floor` 与 `Persistent CTA` 为负开销**：`TRAIN_PAD=floor` 将非空专家行补齐到 128 的倍数（至少 256 行），使 Hopper SM90 `TEGroupedMLP` GEMM 瓦片对齐优于原生不规则行数，净快 10.62 ms；Persistent CTA 确定性 DSA 反向避免原子争用，较原生 TileLang Atomic 净快 15.38 ms。
- **为什么 `LP_CHUNK=1` 在 `kl0_resp_lp1_v2` 几乎零额外成本**：训练步每条序列只有 16 个响应 token 参与策略梯度，其余 2,160–2,288 个 prompt/padding 行的上游梯度恒为 0。先切片出 16 行再以 `chunk_size=1` 计算，计算量与 `all_reduce` 调用次数均缩小 **136–144 倍**，因此 `kl0_resp_lp1_v2`（450.06 ms）甚至略快于全序列 `kl0_lp256`（452.25 ms）且峰值显存少 0.24 GiB。

---

## 四、适用边界与下一步优化建议

### 适用边界
- 本结论基于 H200-006 单机 4 卡（EP4、TP/PP/CP=1）、4 层真实 HF 子集（3 层 KDA + 1 层 DSA/MoE）、BF16、2K 提示 + 16 token 短回复、固定优势。
- `kl0_resp_lp1_v2` 本轮已验证 64/64 `grad_norm` 逐位一致，但尚未做全量参数/Adam/全词表 logits 独立重放审计，亦未覆盖 `response_length` 增长至数百/数千或 `CP > 1` / `TP > 1` 场景。
- 45 层全量模型中，Transformer 层数增至 11.25× 而 `output_layer` 与 `logprob` 层数不变，全序列 `LP_CHUNK=1` 仍会引入固定的 ~2 s 级 CPU 瓶颈，而 128 行切分中稠密 MLP / 注意力 `Linear` 的比例将随层数放大。

### 优化优先级建议
1. **P0（立即可得，训练步 2,472 → 450 ms，-81.8%）**：在训练端 `get_log_probs_and_entropy` 中，对 `CP=1`（及推广到 CP）仅对有效 response 行执行 `LP_CHUNK=1` 计算，并在 `_maybe_all_reduce` 增加 `world_size > 1` 判断跳过 TP=1 的冗余 `dist.all_reduce`。落地前需在 `train-rows` 标准审计下完成 16 步全量梯度、参数、Adam 状态及长回复（如 512 token）回归。
2. **P1（再降 ~53 ms，450 → ~397 ms）**：`output_layer` 仅用于计算 16 个响应位置的 logits（6/70 个 128 行块），训练前向与反向跳过非响应块的 `output_layer` 投影（或仅对包含响应位置的 128 行块执行 `output_layer`，零填充其余块梯度），同时可大幅节省 `[T, 154880]` logits 显存。
3. **P2（针对剩余 ~97 ms 稠密 MLP + 注意力 `Linear` 128 行切分与 ~20 ms `STABLE_IX`）**：
   - 将 `STABLE_IX` 的 Python 128×128 `einsum` 循环融合为单个 Triton/CUDA kernel（预计可收回大部分 +19.85 ms）；
   - 评估训练/采样统一改用更大固定切块（如 256/512 行或按固定 split-K 确定性 GEMM 替代 Python `split(128)` + `torch.cat`）以消除 17–18 次小 GEMM 发射与拼接开销，需同步复测全长度严格 KL0。

---

## 附：2026-12-26 历史离线复核记录（保留）

2026-12-26 离线复核 `/local/train-rows-20261226-0906` 的 `ab.log` / `ba.log`（[steps.csv](results/steps.csv)、[history.csv](results/history.csv)、[head_estimate.csv](results/head_estimate.csv)）：256 行下限 12 步均值 2,546.09 ms，专家 18.39 ms（0.72%），优化器 51.75 ms（2.03%），其余估算 2,475.96 ms（97.25%）。上述估算现已由本轮实测 1 与实测 2 完整归因。
