# 循环 Transformer 的两轮分工与分层设计

[任务一至三合稿（22 页 PDF）](q9.pdf) · [LaTeX 源码](q9.tex) · [任务三代码与记录](../experiment%203/) · [任务二训练代码](../experiments/kv_supplement/DLOPT9/training/) · [正式训练记录](../experiments/kv_reuse_5000/runs.csv)

第 4 页和第 5 页的同号标记可互相跳转。图中黑点分出两条计算路径，两路各取完整的 Y。表中五列分别说明层序与参数、归一化增益、次轮 KV 来源、可见范围和输出投影。任务二 10 组共训练 22 次，任务三 6 组共训练 18 次。两批中的 replay 和 R 采用同一结构，分别训练。表内 PPL 按行内种子取算术平均。

**参数共享怎样改变学习，KV 共享又怎样改变读取？** 独立八层、分轮重算和逐层回放的后段减前段遮挡损失依次为 0.10908、0.00112、0.04079 nat/目标。循环重算的两段承担了接近的平均读取代价。两轮仍在训练中产生不同的梯度，共享要求它们同步调整。复用 KV 让第二轮可以用新的查询读取首轮记录，也让预测误差沿缓存返回首轮。

[单步对照和复算方法](sharing/)使用另行训练 1,000 步的模型，专门测量同步调整的限制。同样的起点和总步长下，早期循环重算模型的同步组保留了分别调整组 74.2% 的同批损失降幅。把目标单独换成增大前后段的读取差，保留比例为 70.1%。这两项使用不同方向。第 11 页还测量了只降低预测损失时读取重心的实际移动。

下表回到正式训练的 5,000 步模型，用种子 9 的 256 篇故事检验回放的预测优势依赖哪一轮读取。

| 在相同故事上比较 | 重算 CE 减回放 CE | 故事配对 95% 区间 |
|---|---:|---:|
| 正常读取 | 0.02360 | [0.00695, 0.04080] |
| 只遮首轮 | 0.03988 | [0.02196, 0.05770] |
| 只遮次轮 | 0.00021 | [−0.01694, 0.01757] |
| 只遮第 7 次 | 0.00619 | [−0.01097, 0.02362] |
| 只遮第 8 次 | 0.03360 | [0.01662, 0.05145] |

单位为 nat/目标。正值表示回放的平均损失更低。图 6 从模型内部看各轮遮挡的代价，图 12 从模型之间看预测优势。两图使用同一批预测。对每篇故事，重算与回放的优势在遮挡后减少多少，恰等于回放的遮挡代价减去重算的遮挡代价。按故事逐一计算这个差值再重抽，单遮次轮时优势减少 0.02339，配对区间为 [0.01468, 0.03218]。

**怎样把两轮分工变成能验证的设计？** 同一个逐层回放模型中，A、B 单次遮挡造成的平均 CE 增量为 0.001706，C、D 为 0.027004。反过来，A、B 的两轮输出投影梯度差异更大。我们据此比较短窗和分轮投影放在何处。保持预算不变，短窗放 A、B 的三个种子全胜。独立投影放 A、B 的单步优势明确，完整训练只在一个种子上胜出。任务三用同时重训的 R 作参照，PPL 为 4.3956，表 2 旧基线为 4.3969。

## 从正文回到原始记录

| 页码 | 证据 | 对应材料 |
|---|---|---|
| 1 | 目录、实验范围与三次独立预实验 | [早期训练记录](../experiments/comparison.csv) |
| 2–3 | 六篇论文怎样区分增加深度、保存历史和再次读取 | [文献比较与全文入口](../experiments/kv_supplement/literature.md) |
| 4、6 | 词表、八头注意力、SwiGLU、两条残差和第七次查询 | [自研模型实现](../experiments/kv_supplement/DLOPT9/training/net.py) · [图的源码](q9.tex) |
| 5 | 16 组、15 种结构的配置及 40 次正式训练 | [任务二逐次终评](../experiments/kv_reuse_5000/runs.csv) · [任务三逐次终评](../experiment%203/runs.csv) |
| 7 | 参数量、有效调用次数与 KV 来源的受控比较 | [训练曲线](../experiments/kv_reuse_5000/seed9/train.csv) · [三种子终评](allocation/quality.csv) · [测速](../experiments/kv_reuse_5000/benchmark/benchmarks.csv) |
| 8 | 两段各自受阻时的损失 | [正式逐故事记录](../experiments/kv_reuse_5000/seed9/interventions.csv) · [配对脚本](reading.py) |
| 9–10 | 同层两轮的梯度如何分化，同步调整的一阶代价 | [固定 8 篇和终步 64 篇复算](sharing/analyze.py) |
| 11 | 保持起点和步长，拆开与共用输出投影 | [实验口径与逐批数据](sharing/) · [双目标干预](sharing/step.py) · [损失下降后的读取差](sharing/follow.py) |
| 12 | 固定缓存时的跨位置依赖与 256 篇配对区间 | [前向实现](../experiments/kv_supplement/DLOPT9/training/net.py) · [故事配对统计](stage/contrast.py) |
| 13 | 联合遮挡和固定首轮、切换次轮读法 | [联合遮挡](stage/) · [两套 1,000 步权重](stage/reroute.csv) |
| 14 | 次轮误差沿缓存返回首轮的哪些参数 | [终步 64 篇梯度分解](paths/) |
| 15 | 第 7、8 次读取如何影响回放优势 | [正式逐故事记录](../experiments/kv_reuse_5000/seed9/interventions.csv) · [配对脚本](reading.py) |
| 16 | 同一回放权重上的逐层遮挡和梯度 | [原始干预](../experiments/kv_reuse_5000/seed9/interventions.csv) · [选层依据](../experiment%203/code/evidence/) |
| 17–18 | 六组设计与三个种子的 18 次完整训练 | [训练设计](../experiment%203/code/DESIGN.md) · [六组均值](../experiment%203/by_arm.csv) · [配对差](../experiment%203/pairs.csv) |
| 19–20 | 单步最大降幅与各个种子的重训结果 | [推导与计算](../experiment%203/analysis/geometry.py) · [分层结果](../experiment%203/analysis/first_order.csv) · [终评配对](../experiment%203/pairs.csv) |
| 21 | 阶段均值和换验证文本的比较 | [训练过程](../experiment%203/analysis/monitor_phases.csv) · [终点](../experiment%203/analysis/endpoints.csv) · [逐块胜负](../experiment%203/analysis/block_wins.csv) |
| 22 | 实验口径、参考文献、待确认的成员分工 | [论文与资料](../experiments/kv_supplement/literature.md) |

## 复算与编译

在仓库根目录，用 Python 3.10 或更新版和 NumPy 运行以下命令。读表即可完成，不需要模型权重。

```bash
python experiments/kv_reuse_5000/verify.py
python report/reading.py --out results/reading
python report/stage/contrast.py --formal-only --out results/stage
python report/sharing/analyze.py --out results/sharing
python report/paths/gradient_paths.py --out results/paths
python report/allocation.py --out results/allocation
```

- 第 12 页用 `results/stage/formal.csv` 中 `yoco-loop_norm` 和 `replay-loop_norm` 的 `gap`、`absolute` 两项。先在故事内算后段减前段及其绝对值，再在模型间配对。第 20 页两条二次曲线是数学示例。
- `sensitivity.csv` 中 `ce128` 是正常预测的平均损失。各个遮挡字段是相对于正常值的增量。表 6 的“前段受阻时再遮后段”使用 `conditional_late = all8 - first4`。
- `paired.csv` 的 `advantage` 是重算减复用，`drop_in_advantage` 是正常优势减遮挡后的优势。脚本检查前后差与优势变化的逐篇等式。
- `frozen.csv` 复用 [stage/contrast.py](stage/contrast.py) 的切换实验统计。图 10 使用 `loop_replay-loop_loop` 和 `yoco_replay-yoco_loop` 的 `front`、`back`。正文的完整终评与早期切换实验分开报告。
- `angles64.csv` 的 `first_turn_deg` 对应表 7。图 7 和表 4 见 `history.csv`，表 3 见 `end64.csv`。其他分层统计保留在 [allocation/](allocation/)。

任务三的 [独立验证说明](../experiment%203/) 包含原始清单、权重获取和复算步骤。需在含有 `experiment 3` 的完整检出中执行。表 9 列出逐种子 PPL 和 CE、PPL 各自的算术平均。表 10 在相同种子内计算 CE 差，再汇总。表 12 与表 10 使用左组减右组，图 15 为直接显示优势采用右组减左组。

在 `report/` 下运行两次 `xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error q9.tex`。图表均内嵌在源码中，缺少宋体或微软雅黑时使用 Fandol。成员分工留待组员确认。

<a id="plan"></a>

<details>
<summary>此前的分层结果与实验设计</summary>

[17 页版本与当时的设计记录](https://github.com/david-yang-2008/looped-and-YOCO-transformer/tree/c693150bf136790e2f12dfc8e11d96d0fb6ab830/report)包含分层窗口与输出投影的选层依据及方案。任务一、二的 [11 页版本](https://github.com/david-yang-2008/looped-and-YOCO-transformer/blob/0f0bded3a0bf9dab682621b2452b5aad676f6f7d/report/q9.pdf) 和 [任务三的四页稿](../experiment%203/paper/bridge.pdf) 仍可单独查阅。

</details>

<details>
<summary>其他实验与补测入口（沿用历史稿图表编号）</summary>

[历史版 25 页长稿](https://github.com/david-yang-2008/looped-and-YOCO-transformer/blob/e402fc8b9d6abec14e2cbcc142c6f273c773b52a/report/q9.pdf)保留了阶段干预、梯度路径、前馈实验与早期模型对照。下面的表号对应这份历史稿。

## 从报告查到原始证据

| 研究问题 | 复核入口 |
|---|---|
| 文献、写入位置、参数量和训练协议 | [六篇文献](../experiments/kv_supplement/literature.md) · [模型](../experiments/kv_supplement/DLOPT9/training/net.py) · [语料](../experiments/kv_supplement/DLOPT9/training/prepare_data.py) · [基线训练](../experiments/kv_supplement/DLOPT9/training/train.py) · [补充训练](../experiments/kv_supplement/train_ext.py) |
| 终评、吞吐、显存和梯度裁剪 | [多种子比较](../experiments/kv_reuse_5000/summary/) · [单卡测速](../experiments/kv_reuse_5000/benchmark/) · [稳定性](../experiments/kv_reuse_5000/probes/stability/) |
| 表 4、5、5a 至 5c 的训练时点和梯度路径 | [固定 8 篇](../experiments/kv_reuse_5000/seed9/gradients.csv) · [终步 64 篇梯度与 256 篇表示](../experiments/kv_reuse_5000/probes/representations/) · [转角推导与复算](paths/) |
| 表 6、6a、6b 的前后差、稳健性与第 8 减第 4 次拆分 | [正式逐篇原表](../experiments/kv_reuse_5000/seed9/interventions.csv) · [配对统计与字段](stage/) |
| 表 7 的窗口对照，表 7a 至 7d 的读法与路径验证 | [窗口](../experiments/kv_reuse_5000/windows/) · [另取 256 篇复验](early/) · [固定权重切换读法](stage/) |
| 表 8、8a 的输出投影与前馈门值，遮挡后的模型差 | [注意力与写回](../experiments/kv_reuse_5000/probes/attention/) · [三种子前馈干预](../experiments/ffn_gate/) · [配对复算](recompute.py) |
| 早期探索中的掩码、远词和 Lucy 个例 | [九张脱敏小表和复算说明](pilot/) |

终评用 192 个连续验证块。机制探针另按故事配对，每篇计分末 32 个目标。三个种子重复使用同一批故事，不能当成 768 篇独立样本。

## 在仓库根目录复算

以下命令读取现有数据，无需 GPU、网络或模型权重。建议 Python 3.10 以上、NumPy 1.26 以上、pandas 2 以上。前两条仅用标准库。请用新的输出目录，避免覆盖已生成的同名统计表。

```bash
python experiments/kv_reuse_5000/verify.py
python report/paths/gradient_paths.py --out results/q9/paths
python report/recompute.py --out results/q9/main
python report/stage/contrast.py --out results/q9/stage
python report/pilot/verify.py
```

- [gradient_paths.py](paths/gradient_paths.py) 输出 `history8.csv`、`angles64.csv`。[contrast.py](stage/contrast.py) 输出 `formal.csv`、`early.csv`、`switched.csv`、`patched.csv`。仅核对正式数据可加 `--formal-only`。
- [recompute.py](recompute.py) 的 `grad8_cosine.csv`、`grad64_kappa_pct.csv`、`paired_layers.csv` 分别复算跨轮余弦、合并梯度平方范数相对正交基准的变化、表示相似度。`paired_5000.csv` 复算分轮与相邻调用的干预差。`paired.csv` 另算遮挡后的模型差、窗口和前馈恢复。
- 正式逐篇比较按故事哈希排序。`contrast.py` 和 `paired_5000.csv` 使用 Python 随机数生成器配对重抽 5,000 次。`paired.csv` 使用 NumPy 重抽 10,000 次。两者均取种子 966、2.5% 和 97.5% 分位数。原字段 `ce128` 是末 32 个目标的正常 CE。`masked_last4` 是遮后四次后的模型间 CE 差，`change_last4` 是该差值相对正常条件的变化。

## 补充建议落实情况

| 编号 | 已完成 | 尚缺或需注意 |
|---|---|---|
| A1、A2 | 核对学习率、优化器、初始化、注意力、分词器和 22 组数据哈希 | 历史分词库安装版本未公开，0.23.3 为复现说明指定版 |
| A3 | 区分 BF16 训练、FP32 推理与理论容量，提供 [BF16 测速入口](BF16.md) | BF16 推理实测需要七份原始权重和 GPU |
| A4 | 已有 H4、H8 有效秩，提供[八次调用测量](PROBES.md) | 另六处正式值待测 |
| A5 | 补入分轮重算的四对梯度，复算缓存路径转角 | 64 篇的重算对照为共用增益的 Loop，[分轮重算](PROBES.md)仍待补 |
| A6 | 同 8 篇比较 50、250、1,000、2,500、5,000 步 | 仅终步有 64 篇路径分解 |
| A7 | 补表示相似度、遮挡对照和早期切换读法 | 正式权重[单换 K、单换 V 及联合替换](PROBES.md)待测 |
| A8 | 核对首位置注意力与只遮前八个位置的代价 | 取样窗口首位可能在故事中间 |
| A9 | [早期远词复核](pilot/)覆盖 893 个目标、七种来源 | [正式权重复验](RETRIEVAL.md)待测，T 组另取样 |
| A10 | 核对种子 19 全部 192 块和 256 篇，另核种子 9 的故事配对 | 种子 9 没有逐块明细 |

[正式训练与补测环境](../experiments/kv_supplement/)另需 PyTorch。以下命令只用合成小模型自检。真实权重、语料和优化器状态未上传。

```bash
python -B report/benchmark_bf16.py --self-test
python -B report/probes_extra.py --self-test
python -B report/retrieval.py --self-test
```

</details>
