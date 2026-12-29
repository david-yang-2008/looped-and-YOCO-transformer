# 第 9 题 · 循环 Transformer 中的参数共享与跨轮 KV 复用

[前两问修订稿 PDF](q9.pdf) · [可编辑的 LaTeX](q9.tex) · [正式训练代码](../experiments/kv_supplement/DLOPT9/training/) · [22 组终评](../experiments/kv_reuse_5000/runs.csv) · [三种子 FFN 实验](../experiments/ffn_gate/)

本稿基于 [b6d1111 的实验归档](https://github.com/david-yang-2008/looped-and-YOCO-transformer/tree/b6d11110da69258c64e55bd3a59151bea3e103a8/experiments)，覆盖任务一和任务二（a、b）。**第 1–15 页是正式分析，第 16–19 页是早期探索，第 20 页列来源并留出分工栏。** 原有实验报告、补充报告和实验记录均保留。分工需由组员确认，第三问留作选做。

## 三个问题

1. **同样训练 163,840,000 个目标，回放能省多少？** 第 2–7 页区分物理参数、调用次数与缓存组数。先控制分轮归一化，再比较三种读取。Replay 比分轮重算少存一半 KV，三种子终评 PPL 低 0.86%–1.07%。RTX 4090、FP32 推理、批量 64 下，解码峰值降 46.65%，整段峰值降 9.58%。这里取两列各自中位数的比。
2. **梯度略为反向，会不会严重抵消？** 第 8–9 页用相同 8 篇故事比较四对输出投影。统一读末层的前三块余弦绝对值都小于 0.02。另用 64 篇计算两轮梯度合并的交叉项，前三块平方范数相对正交基准最多减少约 1.41%。64 篇归档里的重算模型共用增益。
3. **第二轮的哪次读取改变了预测？** 第 10–14 页从整轮遮挡追到输出投影和前馈分支。种子 9 上，遮第二轮对前缀的直接读取，Replay 相对重算的 CE 差从 −0.02360 变为 −0.00021，相对末层共享的差从 −0.00817 变为 −0.00711。三个种子上，恢复本层门值都未明显缩小末层共享第 8 和第 5 次的损失差。这些干预未完全解释 Replay 相对末层共享的终评优势。

上面的遮挡结果按故事配对，只描述指定权重在 256 篇故事上的表现。独立终评另用 192 个连续验证块。每个种子重用同一组故事。三个种子没有提供 768 篇独立样本。

## 按页核对

| 页 | 内容 | 原始记录或对应代码 |
|---|---|---|
| 2–3 | 六篇文献、KV 写入点与循环扩展 | [文献定位及原文链接](../experiments/kv_supplement/literature.md) · [net.py](../experiments/kv_supplement/DLOPT9/training/net.py) |
| 4–5 | 七个主配置、优化器与分轮增益对照 | [train.py](../experiments/kv_supplement/DLOPT9/training/train.py) · [train_ext.py](../experiments/kv_supplement/train_ext.py) · [prepare_data.py](../experiments/kv_supplement/DLOPT9/training/prepare_data.py) |
| 6–7 | 终评、训练曲线、三档批量测速、裁剪 | [训练](../experiments/kv_reuse_5000/summary/) · [测速](../experiments/kv_reuse_5000/benchmark/) · [稳定性](../experiments/kv_reuse_5000/probes/stability/) |
| 8–9 | 8 篇训练轨迹、64 篇分轮梯度、256 篇表示 | [基线探针](../experiments/kv_reuse_5000/seed9/) · [扩大样本](../experiments/kv_reuse_5000/probes/representations/) |
| 10–12 | 逐故事遮挡、回放与两个参照的差值、窗口 | [interventions.csv](../experiments/kv_reuse_5000/seed9/interventions.csv) · [窗口明细](../experiments/kv_reuse_5000/windows/) |
| 13–14 | 内容方向、输出投影增益、门值与内容分别恢复 | [几何分解](../experiments/kv_reuse_5000/probes/attention/) · [三种子数据](../experiments/ffn_gate/) |
| 15–19 | 正式复验留空项与独立 1,000 步探索 | [早期脱敏小表及复算说明](pilot/) |

## 在仓库根目录复算

第一条只用标准库。后两条建议 Python 3.10 以上、NumPy 1.26 或更新、pandas 2 或更新，无需 GPU、网络和模型权重。

```bash
python experiments/kv_reuse_5000/verify.py
python report/recompute.py --out results/q9
python report/pilot/verify.py
```

[recompute.py](recompute.py) 读取 CSV 和配置，不执行训练。省略 `--out` 只打印结果。指定新目录可保存复算表，已有同名 CSV 会更新。

- `grad8_cosine.csv`、`grad64_kappa_pct.csv`、`paired_layers.csv` 分别对应同批梯度、合并时平方范数的百分比变化、两轮表征相似度。余弦对均值梯度计算。
- `paired_5000.csv` 用 Python 随机数生成器复现原表 6、7 的 5,000 次配对重抽。`paired.csv` 用 NumPy default_rng 重抽 10,000 次，给出图 3a 的补充对照及 FFN 恢复复算。均按故事哈希排序，种子 966，百分位区间 2.5% 至 97.5%。重抽次数和实现不同，区间端点会有小幅差别。
- 图 3a 在每篇故事内先算模型差。原始列 `ce128` 是末 **32** 个目标的正常 CE，其余遮挡列是增量。`masked_last4` 是第二轮遮挡后的两模型 CE 差，`change_last4` 是这个差相对正常条件移动了多少。原始列的含义见 [probes.py](../experiments/kv_supplement/DLOPT9/training/probes.py)。

## 建议逐项落实情况

| 编号 | 本次处理 | 仍需的条件 |
|---|---|---|
| A1、A2 | 对照正式源码，补学习率、初始化、优化器、注意力和分词器。复算检查 22 组语料与分词器哈希 | 历史分词库安装版本未保留，0.23.3 为复现说明指定版 |
| A3 | 区分已有的 BF16 训练、FP32 推理与理论容量。增加 [BF16 测速入口](BF16.md) | 原始 7 份终步权重和可用的 BF16 GPU |
| A4 | 已有 H4 与 H8 有效秩。提供 [八次调用测量](PROBES.md) | 其余六处的正式值需原权重 |
| A5 | 从原始梯度表补入分轮重算四对梯度，并分开 8 篇和 64 篇。增加 [扩大样本的入口](PROBES.md) | 64 篇分轮重算仍缺 |
| A6 | 固定 8 篇，比较第 50、250、1,000、2,500、5,000 步 | 更细的时间变化需相应中间检查点 |
| A7 | 补 K、V 和隐藏状态余弦、读法间遮挡对照。提供[逐次替换脚本](PROBES.md) | 正式模型的 K、V 单独和联合替换待测 |
| A8 | 核对首位置权重及仅遮前八个位置的代价 | 截取窗口的开头和整篇开头应分开解释 |
| A9 | [早期脱敏结果](pilot/)与[正式复验入口](RETRIEVAL.md)分列，早期权重已在 CPU 上复核 893 个目标 × 7 种来源 | 正式权重尚未复验，早期 T 组与正式机制探针样本分开 |
| A10 | 复算种子 19 全部 192 块与 256 篇故事，另核对种子 9 故事配对 | 种子 9 无逐块明细，不能从终评均值恢复 |

补测脚本可使用小模型自检。自检仅验证实现。正式权重、原始语料和优化器状态均未上传。训练入口和完整依赖见[正式复现实验说明](../experiments/kv_supplement/)。

```bash
python -B report/benchmark_bf16.py --self-test
python -B report/probes_extra.py --self-test
python -B report/retrieval.py --self-test
```

## 编译

在 `report/` 目录用 XeLaTeX 连续编译两次。图形均在源码中，字体优先使用宋体与微软雅黑，另有 Fandol 回退设置。不同字体下请检查分页。

```bash
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error q9.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error q9.tex
```
