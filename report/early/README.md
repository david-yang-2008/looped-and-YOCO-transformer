# 在另一批故事上，前四次与后四次调用谁更依赖开头？

这是单独训练的 1,000 步预实验模型，种子 9。三份权重均按文件 SHA256、训练步数、模型名、语料与分词器信息核验。它们和正式 5,000 步训练来自不同运行，无法当作同一条训练曲线的两个时点。本目录只含复验代码和匿名数值。

## 先复算已有结果

在仓库根目录用装有 NumPy 的 Python 执行下列命令，重建 `results/summary_new.csv`。

```bash
python report/early/summarize.py
```

每个 `new_*.csv` 有 256 行，按同一故事顺序编号。每行的 `ce` 是正常预测的平均交叉熵。`first4`、`last4` 分别为只遮第 1–4 次或只遮第 5–8 次后的损失增量，单位为 nat/目标词元。令 Δ = last4 − first4。正值表示这次干预下遮后四次的损失增加更多，负值表示遮前四次增加更多。`summary_new.csv` 中 `positive` 统计严格大于零的故事数。模型名中间有减号时，先对同一故事做左减右，再汇总。

区间按故事配对重抽 10,000 次，NumPy 随机种子 966，取均值分布的 2.5% 和 97.5% 分位数。每篇故事有相同数量的计分目标。区间只反映这批故事的抽样不确定性，不覆盖重新训练或模型筛选的差异。多项比较未作校正。

## 如何从外部权重重跑

```bash
python report/early/audit.py --weights WEIGHTS --validation CORPUS/validation.bin --out NEW_RESULTS
python report/early/summarize.py --results NEW_RESULTS
```

需要 PyTorch 和 NumPy，以及组内早期 CPU 评测包的 `standard_best.pt`、`loop_best.pt`、`yoco_best.pt` 和原始验证流。请指定新的输出目录。脚本使用 [net.LM](../../experiments/kv_supplement/DLOPT9/training/net.py) 严格加载权重，以 FP32 在 CPU 上运行。每一份权重的哈希见 [audit.py](audit.py)。模型配置如下。

| 文件标识 | 八次调用的物理层 | 第二轮归一化参数 | 后四次的 KV |
| --- | --- | --- | --- |
| std8 | A B C D E F G H | 各层独有 | 各自计算 |
| loop | A B C D A B C D | 与首轮对应层相同 | 各自重算 |
| yoco | A B C D A B C D | 与首轮分开 | 都读取首轮 D |

loop 与 yoco 同时改变了归一化参数共享方式和 KV 来源，因而它们的差距无法只归给 KV 复用。std8 有更多物理参数。

## 样本和遮挡

调用[原始探针](../../experiments/kv_supplement/DLOPT9/training/probes.py)的 `_examples(valid, 512)`，跳过验证开头的困惑度评估区段和跨界故事。前 256 篇须逐项匹配正式探针的故事哈希与顺序。取后 256 篇做本次默认复验，检查全部 512 篇的整篇哈希和末尾窗口均不重复。非重叠仅指这两组探针的故事和窗口。

每篇取 EOS 前 160 个词元。输入位置 0–158，以查询 127–158 预测 128–159。只把指定调用中这 32 个查询到键位置 0–95 的注意力边遮掉，保留因果约束。早先 127 个查询不变。脚本复用这些位置的键值，重新计算受影响查询及后续调用。遮首轮时，yoco 后四次会读取经干预后重新产生的首轮 D 键值。每种模型的首个样本都和正式 `blocks` 接口的全序列输出比对。

遮挡能反映对**直接读取**的敏感性。先前调用或最近位置仍可能携带开头信息，因而数据不能说明某轮独占全部历史信息。

## 变换遮挡范围

`sensitivity_*.csv` 取新 256 篇的前 64 篇，对同一批故事分别遮开头 64 或 112 个位置，保留计分位置。其余规则保持一致。原生读法的末层共享减循环重算，前后差分别增加 0.01926 和 0.02745。这里只验证早期模型。以下第一行从已保存的数值复算，后两行使用原权重重跑。

```bash
python report/early/summarize.py --split sensitivity
python report/early/audit.py --weights WEIGHTS --validation CORPUS/validation.bin --out NEW_CUTS --sets sensitivity
python report/early/summarize.py --results NEW_CUTS --split sensitivity
```
