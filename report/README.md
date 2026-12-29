# 第 9 题 · 循环 Transformer 中的参数共享与跨轮 KV 复用

[正式报告（17 页）](q9.pdf) · [LaTeX 源码](q9.tex) · [训练代码](../experiments/kv_supplement/DLOPT9/training/) · [22 组终评](../experiments/kv_reuse_5000/runs.csv)

## 任务二（b） · 循环和 KV 共享如何改变读取与学习？

**第 8–9 页 · 信息传递。** 给模型同一篇故事，比较遮前四次或遮后四次对前文的直接读取所造成的损失。每个数字是种子 9、5,000 步的 256 篇均值，单位为 nat/目标。差值按未舍入值逐篇计算。

| 架构 | 遮前段 E | 遮后段 L | 前后差 L − E | 先遮前段，再遮后段的额外代价 J − E − L |
|---|---:|---:|---:|---:|
| 独立八层 | 0.03316 | 0.14224 | 0.10908 | 0.01838 |
| 分轮重算 | 0.06758 | 0.06870 | 0.00112 | 0.06401 |
| 统一读末层 | 0.05171 | 0.09103 | 0.03933 | 0.06283 |
| 逐层回放 | 0.05130 | 0.09209 | 0.04079 | 0.06571 |

J 为八次都遮时的损失增量。循环重算使前后两段的平均代价接近，复用又将读取重心后移。三种循环模型都表现出首轮受阻后对次轮读取的额外依赖。标准八层比循环模型多约 1,678 万参数。三种循环模型的参数量、有效深度和归一化方式相同。[原始逐篇表](../experiments/kv_reuse_5000/seed9/interventions.csv) · [统计与字段](stage/)

**固定首轮，单独改变第二轮。** 第 9 页表 5a 用另行训练 1,000 步的两套权重和另一批 64 篇。把同一受扰的首轮末状态传给次轮，次轮各次的 KV 保持在各自读法的正常值。切换为统一读末层后，扰动造成的平均损失增量分别下降 24.0%、29.1%。[切换读法](stage/reroute.csv) · [分别传入受扰状态和 KV](stage/patch_kv.csv)

**第 10–11 页 · 训练动力学。** 独立八层可分别更新，循环让同一物理层的两份梯度相加。训练中即使两次读相同的 KV，梯度方向仍逐渐分开。KV 复用还改变反馈路径。只切断第二轮经缓存回传的梯度，首轮 D 的键、值投影会改变，查询、输出投影和前馈网络的转角都为零。D 直接从 C 的输出写下 KV，这三个分支都不参与写入。[五个时间点](../experiments/kv_reuse_5000/seed9/gradients.csv) · [反向路径与转角复算](paths/)

## 第 12–14 页 · 为什么还要追到单层？

两种复用的前后差接近。与重算相比，单遮第 8 次的代价在末层共享中增加 0.00850，在回放中反而减少 0.01000。表 7a 由此转向逐层检验。下表串联任务二（a）的基线选择和任务二（b）的分层结果。

| 正文 | 实测结果 | 设计依据与数据 |
|---|---|---|
| 第 6 页，表 2a | 5,000 步、三个种子，终评困惑度均值依次为分轮重算 4.4403、统一读末层 4.4262、逐层回放 4.3969。回放三次均胜出。 | 选 Replay 为基线，各层可独立裁剪历史。[逐种子结果](allocation/quality.csv) |
| 第 12 页，图 A | 遮挡远前缀后，C、D 比 A、B 平均多损失 0.01626、0.03434 nat/目标（首轮、次轮）。只比较 C 和 A、B 的差值，两轮仍为正。 | 优先保留 C、D 的完整历史。[逐层与配对统计](allocation/prefix.csv) |
| 第 13 页，图 B | 首轮与次轮的注意力输出投影梯度范数比，从 A 到 D 为 7.65、5.30、2.45、1.62。合梯度相对首轮的偏转角依次为 7.3°、10.2°、19.1°、23.2°。 | 先检验给 A、B 独立的第二轮输出投影。[64 篇合并梯度](allocation/gradient64.csv) · [32 个小批次](allocation/batch_checks.csv) |
| 第 14 页，表 9 和 9a | 固定 8 篇追踪训练，B、C 的范数比从第 50 步的 1.05、1.05 分化到第 5,000 步的 5.21、2.49。改换 KV 来源后，分界强度也变化。 | 比较相同层位的三个模型。[五个训练时点](allocation/trajectory8.csv) |

<a id="plan"></a>

## 第 15–16 页 · 任务三的六组对照，待训练

每组计划在相同设备上分别用种子 9、19、29 从零训练 5,000 步，按同种子配对比较终评交叉熵（CE，越低越好）。R 为同机重训的 Replay。短窗含当前词元，两轮都用最近 64 个位置，解码时裁剪对应物理层的缓存。分轮输出投影从首轮矩阵复制初值，此后分别学习。组名 C、D 与物理层名分列。

| 比较 | 固定什么 | 检验什么 |
|---|---|---|
| W 对组 C | 同为两层短窗、所有投影共享 | W 缩 A、B，组 C 缩 C、D。W 更好才支持优先给 C、D 完整历史。 |
| WS 对组 D | 都缩 A、B，增加相同数量的参数 | WS 将两份新投影给 A、B，组 D 给 C、D。比较投影放在哪里更好。 |
| WS 对 W，S 对 R | 各自固定窗口 | 分别测量缩窗和全局条件下拆分 A、B 输出投影的收益。 |
| W 对 R，WS 对 R | 使用同机基线 | 前者测缩窗的代价，后者报告整套方案的精度与成本。 |

[六组结构预算](allocation/proposed_costs.csv)按单序列、512 词元、BF16 计算。WS 相对 R 的 KV 从 4 MiB 降至 2.25 MiB，新增 524,288 个参数占 1 MiB，权重和 KV 合计净省 0.75 MiB。实际显存与速度需实测。[已有窗口实验](../experiments/kv_reuse_5000/windows/)只限制第二轮读取首轮 D 的范围，不能当作这里六组模型的成绩。

## 复算与读表

在仓库根目录用 Python 3.10 或更新版运行。第二、四条命令需要 NumPy。这些命令读取已公开的表格，无需下载权重。

```bash
python experiments/kv_reuse_5000/verify.py
python report/stage/contrast.py --out results/q9/stage
python report/paths/gradient_paths.py --out results/q9/paths
python report/allocation.py --out results/allocation
```

- **图 3 和表 4–5a** 使用 `formal.csv`、`switched.csv` 和 `patched.csv`。在 `patch_kv.csv` 按权重和读法分四组，逐篇比较 `abs(h_only) > abs(kv_only)`，各组分别为 59、59、59、61 篇。
- **图 4 与表 6–7** 使用 `history8.csv` 与 `angles64.csv`。前者取固定 8 篇的输出投影组 o，后者取 64 篇的 `first_turn_deg`。表 7a 的前缀注意力取 [逐故事记录](../experiments/kv_reuse_5000/probes/attention/attention_by_story.csv) 中 `far` 的算术平均，写回变化取 `projected_change` 的几何平均。
- **图 A** 使用种子 9、终步的 [256 篇配对干预](../experiments/kv_reuse_5000/seed9/interventions.csv)与[逐故事预测分布](../experiments/kv_reuse_5000/probes/attention/attention_by_story.csv)。在 160 词元中，只阻止末 32 个查询读取前 96 个位置。A1 表示首轮 A，A2 表示次轮 A。对各次单独遮挡的效应取平均。两轮合并后，C、D 组的分布变化（KL）在 256/256 篇上更大，正确词的损失增量（CE）在 200/256 篇上更大。区间由同一组故事配对重抽 5,000 次得到，随机种子 966。
- **图 B** 读取[分轮梯度](../experiments/kv_reuse_5000/probes/representations/)。先跨 64 篇平均每轮的梯度，再取范数、余弦和偏转角。分组 o、q、ffn 分别表示输出投影、查询投影、前馈网络。偏转角比较的是优化器处理前的向量。32 个双故事小批次来自相同的 64 篇。
- **表 9 和 9a** 使用[固定 8 篇的梯度](../experiments/kv_reuse_5000/seed9/gradients.csv)和[隐藏状态](../experiments/kv_reuse_5000/seed9/fixed8.csv)。分层实验均取种子 9。第 6 页的整体模型比较覆盖三个训练种子。

## 编译 PDF

在 `report/` 下执行两次 `xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error q9.tex`。图形内嵌在源码中，优先使用宋体和微软雅黑，缺少时回退至 Fandol。更换字体后请检查分页。成员贡献由组员在提交前确认。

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
