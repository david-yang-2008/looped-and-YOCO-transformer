# 共享参数怎样限制两轮的调整

[报告](../q9.pdf)第 9–11 页只改变注意力的输出投影 W_O。模型的最终交叉熵记为 L，S（报告中记作 S_read）为只遮后四次的交叉熵减去只遮前四次的交叉熵。S 增大表示直接读取的相对依赖向后移。起点为负时，向后移可以使两段的差距缩小。

## 用仓库中的记录复算

从仓库根目录运行，使用 Python 3.10 或更新版、NumPy。输出写入指定目录，同名汇总表会被覆盖。

```bash
python report/sharing/analyze.py --out results/sharing
```

| 输出 | 读法 |
|---|---|
| history.csv | 图 7、表 4。固定 8 篇故事，5 个训练时点。星号代表先把 A 到 D 的矩阵拼起来，再计算梯度统计。 |
| end64.csv、ordering.csv | 表 3、图 8。先计算 64 篇的平均损失梯度，另统计 32 个双故事批次中的排序。 |
| steps.csv | 图 9、表 5。每批从同一起点分别调整或同步调整。先平均变化量再求比值，slope_ratio 为一阶预测。 |
| ce_follow.csv、ce_paired.csv | 仅沿正常损失下降的方向改动后，重新计算 S。配对差为同步减分别，比较的是 S 的有符号变化。 |

正式训练取种子 9 的 [fixed8.csv](../../experiments/kv_reuse_5000/seed9/fixed8.csv)、[gradients.csv](../../experiments/kv_reuse_5000/seed9/gradients.csv) 和[终步分解](../../experiments/kv_reuse_5000/probes/representations/)。固定 8 篇是 64 篇的子集。图 7 的 loop_norm 为两轮各自保留 RMSNorm 增益的重算模型，表 3 的 loop 两轮共用增益。表 4 同时列出两者。余弦由两次调用对同一个损失的原始梯度计算。

## 同一步长怎样定义

展开后的八份输出投影在起点两两相同。把首轮四个梯度依次拼成 g₁，第二轮同样得到 g₂。令 G 为二者的拼接，P 为两份相同的 (g₁+g₂)/2 的拼接。分别调整取 G 的单位方向，同步调整取 P 的单位方向。两种方法在八次调用展开后的空间里都移动相同的欧氏长度 ε。把这个空间中的参数还原为矩阵，等价于让八个矩阵的 Frobenius 范数平方之和为 ε²。这样计量的是八次调用的总改动量。

对同一损失，一阶保留比例 R 等于 ‖P‖ / ‖G‖。同步更新缺少的方向是两轮的相反改动。若 a、b 为两次梯度范数，c 为余弦，则 1−R² 等于 [(a−b)²/2 + ab(1−c)]/(a²+b²)。两个加项分别记录范数和方向差异。合并梯度与某一轮的角度由内积计算。以上几何关系发生在 AdamW 动量、二阶矩及梯度裁剪之前。

## 重新运行单步干预

下列命令只在具备原始早期权重和验证流时使用。仓库中已附匿名的逐批结果 [loop.csv](loop.csv)、[yoco.csv](yoco.csv) 和 [follow.csv](follow.csv)，复算正文无需下载权重。模型和验证流的 SHA-256 由[早期切换实验](../stage/reroute.py)核对。使用 CPU、FP32 和 PyTorch，权重目录含 loop_best.pt、yoco_best.pt，均为种子 9 的独立 1,000 步预实验。请为逐批结果使用新文件名。

```bash
python report/sharing/step.py --weights WEIGHTS --validation CORPUS/validation.bin --model loop --out results/raw/loop.csv
python report/sharing/step.py --weights WEIGHTS --validation CORPUS/validation.bin --model yoco --out results/raw/yoco.csv
python report/sharing/follow.py --weights WEIGHTS --validation CORPUS/validation.bin --out results/raw/follow.csv
python report/sharing/analyze.py --inputs results/raw --out results/check
```

使用与 [reroute.csv](../stage/reroute.csv) 相同的 64 篇故事，即按既有抽样顺序从零计数的 256 至 319。每 4 篇一批，每篇只对末尾 32 个目标计分。每批固定其他参数，只改 4 对 W_O。先核对复制前后第一批的损失及两次梯度之和，然后逐批核对未改动时的损失和 S 与归档。两种独立的诊断分别沿 L 的负梯度和 S 的正梯度，取 ε=0.004、0.008。每次改动后在本批重新前向，下一次从原值出发。follow.py 重放 loop 的 L 下降实验，取 ε=0.008，同时测量 S，不沿 S 的梯度优化。程序核对该步的损失确实与第一次实验一致。

逐批区间以批为单位配对重抽 10,000 次，NumPy 种子 966，取均值分布的 2.5% 和 97.5% 分位数。两个模型、两档步长使用同一批故事。这些测量描述当前位置的局部敏感性。每批的计算方向和评估使用同一批样本，未续训模型，无法从中估计长期的困惑度变化。
