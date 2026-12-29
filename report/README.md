# 循环 Transformer 如何分两轮读取前文？

[任务一与任务二（8 页 PDF）](q9.pdf) · [LaTeX 源码](q9.tex) · [训练代码](../experiments/kv_supplement/DLOPT9/training/) · [正式训练记录](../experiments/kv_reuse_5000/runs.csv)

第二轮沿用首轮的键值，仍然能用新查询重新查阅前文。在同一批故事里，回放领先重算的平均幅度随遮挡位置改变。只遮第二轮时，原有优势几乎消失。

| 在相同故事上比较 | 重算 CE 减回放 CE | 故事配对 95% 区间 |
|---|---:|---:|
| 正常读取 | 0.02360 | [0.00695, 0.04080] |
| 只遮首轮 | 0.03988 | [0.02196, 0.05770] |
| 只遮次轮 | 0.00021 | [−0.01694, 0.01757] |
| 只遮第 7 次 | 0.00619 | [−0.01097, 0.02362] |
| 只遮第 8 次 | 0.03360 | [0.01662, 0.05145] |

单位为 nat/目标。正值表示回放的平均损失更低。图 3 从模型内部看各轮遮挡的代价，图 4 从模型之间看预测优势。两图使用同一批预测。对每篇故事，重算与回放的优势在遮挡后减少多少，恰等于回放的遮挡代价减去重算的遮挡代价。按故事逐一计算这个差值再重抽，单遮次轮时优势减少 0.02339，配对区间为 [0.01468, 0.03218]。

## 从正文回到原始记录

| 页码 | 证据 | 对应材料 |
|---|---|---|
| 1–2 | 六篇论文怎样区分增加深度、保存历史和再次读取 | [文献比较与全文入口](../experiments/kv_supplement/literature.md) |
| 3 | 参数量、有效调用次数与 KV 来源的受控比较 | [训练曲线](../experiments/kv_reuse_5000/seed9/train.csv) · [三种子终评](allocation/quality.csv) · [测速](../experiments/kv_reuse_5000/benchmark/benchmarks.csv) |
| 4–5 | 单遮首轮、次轮或指定层，检验回放优势 | [5,000 步 · 种子 9 · 256 篇](../experiments/kv_reuse_5000/seed9/interventions.csv) · [配对脚本](reading.py) |
| 6 | 先遮首轮再遮次轮。另以两套独立的早期权重冻结首轮，只改第二轮的读法 | [联合遮挡](stage/) · [1,000 步 · 另一批 64 篇](stage/reroute.csv) |
| 7 | C 层两轮的表示与梯度如何分化，第二轮误差沿缓存返回首轮的哪些参数 | [固定 8 篇轨迹](allocation/trajectory8.csv) · [终步 64 篇梯度分解](paths/) |

## 复算与编译

在仓库根目录，用 Python 3.10 或更新版和 NumPy 运行以下命令。读表即可完成，不需要模型权重。

```bash
python experiments/kv_reuse_5000/verify.py
python report/reading.py --out results/reading
python report/paths/gradient_paths.py --out results/paths
python report/allocation.py --out results/allocation
```

- `sensitivity.csv` 中 `ce128` 是正常预测的平均损失。各个遮挡字段是相对于正常值的增量。表 3 的“前段受阻时再遮后段”使用 `conditional_late = all8 - first4`。
- `paired.csv` 的 `advantage` 是重算减复用，`drop_in_advantage` 是正常优势减遮挡后的优势。脚本检查前后差与优势变化的逐篇等式。
- `frozen.csv` 复用 [stage/contrast.py](stage/contrast.py) 的切换实验统计。图 5 使用 `loop_replay-loop_loop` 和 `yoco_replay-yoco_loop` 的 `front`、`back`。正文的完整终评与早期切换实验分开报告。
- `angles64.csv` 的 `first_turn_deg` 对应表 4。两轮 C 的输出投影梯度与隐藏状态余弦见 `trajectory8.csv`。其他分层统计保留在 [allocation/](allocation/)。

在 `report/` 下运行两次 `xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error q9.tex`。图表均内嵌在源码中，缺少宋体或微软雅黑时使用 Fandol。成员分工留待组员确认。

<a id="plan"></a>

<details>
<summary>此前的分层结果与实验设计</summary>

[17 页版本与当时的设计记录](https://github.com/david-yang-2008/looped-and-YOCO-transformer/tree/c693150bf136790e2f12dfc8e11d96d0fb6ab830/report)包含分层窗口与输出投影的选层依据及方案。本版只覆盖任务一、二。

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
