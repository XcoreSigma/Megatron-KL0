# 第六阶段 · GLM-5.3-Flash 共享 Megatron

2026-12-25 至 26 日（北京时间），H200-node，容器 `cl-dsa-kv-20261225-1556`。容器日志使用 UTC。代码和复跑命令见 README (`README.md`)。

## 真实权重来源

Ceph 的可用 HF 子集位于 `/mnt/ceph/workspace/yht/h200-local-glm53/models/GLM-5.3-Flash-4layers`。清单 revision 为 `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`。只读复制到容器本地的独立实验目录，7 个分片逐个通过 SHA-256。对照索引核对文件名、张量名、偏移和末尾，2,199 个张量的有效载荷为 12,376,962,016 字节。其中 880 个 F8_E4M3、903 个 F32、416 个 BF16。4 个 rank 读取的非缩放张量并集等于全部 1,319 个非缩放键，覆盖 288 个专家。Slime 的 SafetensorReader 在 CPU 按 128×128 分块和 880 个逆缩放系数把 FP8 矩阵还原为 BF16，再由 Megatron 训练。只使用文本输入。

- 扫描脚本 (`real4/search.py`) 在 006 主机从 /mnt/ceph 根目录读取 Ceph 递归字节数，检查 20,975 个子目录的体量，进入 1,230 个目录（根目录或至少 10 亿字节），不跟随符号链接。没有找到可直接加载的完整 45 层或前 8 层 HF / Megatron 权重。小目录、外部链接、拆散存放和其他挂载不在结论范围内。
- `/mnt/ceph/modelhub/internal-models/GLM-5.3-Flash-noweights` 的 62 个 safetensors 与索引是 LFS 指针，实际目录约 20 MB，分片声明合计 328,337,455,672 字节。
- `/mnt/ceph/workspace/lsy/models/GLM-5.3-Flash-prefix3-20261112` 存有 4 个源分片和一份源索引。该索引与 noweights 索引指针的哈希不同。按这份索引估算，现有 4 层的键和分片归属完全匹配，前 8 层需要 15 个源分片，缺 46、47、54–59。yht 的 cache 只有 7 个完整源分片，47 仅有 .part。不可混用未经验证的不同版本。见 索引检查脚本 (`real4/inspect_hf.py`)。

## 共用验收方法

BF16，EP4，TP/PP/CP 均为 1，训练与采样共享模型。使用因果 KDA、稳定 DSA 排序、Persistent CTA 反向、单行 logprob，缓存版启用 DSA KV、KDA 块边界状态、边界元数据复用与专家 128 行向上分桶。无缓存版每个 token 重算全前缀，专家固定行数。每轮选组前重新采样，训练前清空缓存。

每步从 DAPO 取两道不同题目，前置例题后左截到 2,051 token，保留完整目标题。每题采 4 条 16-token 回复，用解码文本到标签的负字符编辑距离作为代理奖励，按组内方差择大，平局取前组。以组内样本标准差加 1e-6 归一化优势。该实验检查采样和训练的一致性，不衡量数学正确率。

每条 4 步轨迹产生 32 条候选，进入 slime train_one_step 的 16 条共 256 个位置。仅对入选位置核对 FP32 logprob 和全词表 logits 的位模式并计算 FP64 KL。未入选组的 token、logprob 和 logits 摘要用于组间复跑比对。按 rank 核对 loss、梯度范数、更新前主梯度、更新后参数及 Adam 状态摘要。所有运行均开启诊断和哈希，不能据此估计吞吐。

## 8 层随机初始化 · 断点恢复

容器 `/local/stage6-20261225-2355`。32 个专家，训练固定 6,144 行，6 层 KDA 和 2 层 DSA。GPU 0–3 连续运行 reference 和无缓存 control。GPU 4–7 的 split 完成两步，同步写原生 Megatron torch_dist，再由新进程 resume 恢复并完成后两步。

- 选中组依次为 1、3、5、6。三条完整轨迹各 256 个位置通过严格 KL0。每一组的 16 份逐 rank 训练记录及 16 份候选记录均逐字节一致。每 rank 核对 272 份梯度和 325 个参数。
- 恢复点为 step 2，已消费 8 条训练样本，下一候选组 4。4 个 rank 保存与恢复的参数、Adam、调度器、Python / NumPy / Torch CPU / CUDA / Megatron RNG 状态一致。缓存版的逐组缓存统计也一致。保存时有 args 命名空间跨 rank 不同的警告，实测恢复审计未发现差异。
- 约 91 GiB 的 4 个分布式分片只保留在上述目录的 `split/checkpoint/iter_0000002`。这是随机初始化实验的中途状态。复核见 汇总 (`results/summary.csv`)、202 项校验清单 (`results/records.sha256`)、恢复日志 (`results/resume.log`)。

## 4 层 HF · 真实权重出现的两处失配

容器 `/local/stage6-real4-20261226-0004`。3 层 KDA，第 4 层 DSA 与 288 专家 MoE，训练端每专家 2,048 行。本次的两个投影指 mHC 混合系数和 MoE 路由的 FP32 线性投影。对照详见 运行命令 (`real4/README.md`) 和 逐组汇总 (`real4/results/summary.csv`)。

| 作业 | 缓存与投影 | 不同 logprob / 256 | 不同 logit 元素 | 最大 KL |
|---|---|---:|---:|---:|
| control | 无缓存，原投影 | 0 | 0 | 0 |
| real | 双缓存，原投影 | 240 | 27,044,416 | 0.020564 |
| mhcontrol | 无缓存，mHC 切块 | 0 | 0 | 0 |
| mhc | 双缓存，mHC 切块 | 81 | 1,623,484 | 0.000309 |
| rcontrol | 无缓存，两个投影切块 | 0 | 0 | 0 |
| routed | 双缓存，两个投影切块 | 0 | 0 | 0 |
| matched | 双缓存，仅 decode 对齐两个投影的行数 | 0 | 0 | 0 |

**定位证据**　real 的 16 条入选回复在首个位置都对齐，其余 240 个位置失配。稳定索引下，首个增量 token 在第 0 层已经出现差异。只把 mHC 中的 FP32 线性投影切为 128 行，首个增量 token 对齐，更多位置仍有失配。首步对同一组 token 回放并检查各层输出，4 个 rank 的第 3 层 MoE 路由输出在 15 个 decode 位置都有差异，分别传播到 4、2、5、6 个位置的 logits。再对路由投影按 128 行切块，所有采集的同形状层输出与 logits 对齐。routed 最初的诊断将 KDA o_norm 的展平头维当作序列，故该字段作废。rcontrol 诊断按每 token 64 个头还原后重测。见 修正前后逐层记录 (`real4/results/rcontrol/0-pre_router.json`) 和 投影对齐后 (`real4/results/rcontrol/0-post_router.json`)。

**两个结论要分开使用**

1. 要保留原训练轨迹，使用 [matched](../../src/megatron_kl0/determinism/dynamic_rows.py)。只在 decode 给两处投影补到训练所用的 2,176 行，取回原行数，其他模块继续增量计算。与 control 的入选组均为 0、3、4、7。所有 16 份候选和 16 份训练 JSON 逐字节一致。
2. 要让投影形状独立于上下文长度，可继续评估 [mHC](../../src/megatron_kl0/determinism/mhc_tiles.py) 与 [路由](../../src/megatron_kl0/determinism/router_tiles.py) 在采样和训练中都按 128 行切块的路径。它改变了训练数值轨迹，入选组为 0、3、5、7。与同样切块的无缓存 rcontrol 比较，16 份候选及 16 份训练 JSON 均逐字节相同。

每 rank 每步审计 240 份梯度和 594 个参数，以及各 rank 的 Adam 状态。不同数值路径的比较说明，仅凭采样结果看似相同无法认定 KL0。上述结果不外推到 8/45 层真实模型、其他行数、长回复或多节点。4 层上的吞吐收益、真实权重断点恢复、原始奖励与独立推理引擎待测。

7 个作业均完成退出，原始日志、JSON 与环境记录的 461 项校验清单 (`real4/results/records.sha256`) 已在本机复核。推荐以 matched 作为当前 2,176 行的真实权重基线，以 routed 作为变长与性能候选。下一步用不同训练补齐长度、请求重排和长回复验证，再关闭诊断进行同组交错计时。

## 2026-12-26 后续实测

[4 层真实权重的变长请求与性能报告](flex4_cache_perf.md)覆盖了跨补齐边界、换卡重采样、按预算对齐两处投影和跳过空专家。保留原版 128 行分桶及完全不补齐的反例。该轮为固定优势，和上面的在线代理奖励实验分开统计。

## 2026-12-26 训练端专家补齐

[训练端报告](train_rows.md)记录了固定 2,048 行、128 和 256 行下限的差异。4 层真实 HF 的 16 步审计中，训练分桶采用非空最少 256 行，采样保持非空最少 128 行，梯度、训练状态及采样与原基线一致。峰值显存每卡节省 5.28 GiB，专家局部加速明显，整步未见稳定收益。
