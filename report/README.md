# 第 9 题 · 循环 Transformer 中的参数共享与跨轮 KV 复用

[前两问 PDF](q9.pdf) · [LaTeX 源码](q9.tex) · [正式训练代码](../experiments/kv_supplement/DLOPT9/training/) · [22 组终评](../experiments/kv_reuse_5000/runs.csv)

本稿覆盖任务一和任务二（a、b）。正式分析以 [5,000 步实验归档](../experiments/kv_reuse_5000/)为主。另用独立训练的 1,000 步权重检查结论的适用范围。分工待组员确认，第三问为选做。

## 三个主要发现

1. **只改第二轮，就能减轻首轮受扰的后果。** 在两套冻结的早期权重上，给第二轮相同的受扰隐藏状态，逐次固定各读法的正常 KV。将重算改为统一读取首轮末层，平均额外损失分别降低 24.0% 和 29.1%。见正文图 6 与[交叉干预](stage/)。
2. **循环让两轮分担读取，复用把重心移向第二轮。** 在正式种子 9 的 256 篇故事上，第一轮正常时，遮第二轮的代价为 0.06870 nat/目标。先挡住第一轮，第二轮的代价升至 0.13271。两轮分别受阻的平均代价之差，重算时为 0.00112，末层共享和逐层回放时分别为 0.03933 和 0.04079。见[表 6 至表 7d](stage/)。
3. **第二轮沿缓存直接参与训练首轮的键值投影。** 统一读首轮 D 时，去掉缓存反传，D 的键、值投影梯度分别转过 40.4° 和 34.7°，输出投影的梯度转过 0°。D 先生成键值，再做输出投影。见[梯度路径](paths/)。

同为四个物理块调用两轮、分轮归一化、训练 163,840,000 个目标，逐层回放（Replay）相对重算（Loop_norm）少存一半 KV，三个种子的终评困惑度低 0.86%–1.07%。RTX 4090 上用 FP32 推理、批量 64 时，解码峰值降 46.65%，整段峰值降 9.58%。这里比较各自的七轮中位数。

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

## 编译 PDF

在 `report/` 下执行两次 `xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error q9.tex`。图形内嵌在源码中，优先使用宋体和微软雅黑，缺少时回退至 Fandol。更换字体后请检查分页。
