# 前四次和后四次调用，谁更依赖直接读取前文？

同一篇故事分别做两次遮挡。只在最后 32 个查询位置，禁止指定调用直接注意到窗口最早的 96 个词元。每次都用遮挡后的交叉熵减正常值，单位为 nat/目标。记前四次的增量为 `front`，后四次的增量为 `back`，**前后差 `gap = back − front`**。正值表示遮住后四次的代价更高。未被遮挡的位置仍可能间接传递前文。

## 从已发布数据复算

在仓库根目录运行，依赖 Python 和 NumPy。完整命令会在指定目录写入四张统计表，覆盖同名文件。只核对正式结果时加 `--formal-only`。

```bash
python report/stage/contrast.py --out results/q9/stage
```

| 输出 | 输入与适用范围 |
|---|---|
| `formal.csv` | [5,000 步遮挡](../../experiments/kv_reuse_5000/seed9/interventions.csv)和[逐层注意力](../../experiments/kv_reuse_5000/seed9/layers.csv)，种子 9，256 篇。以故事哈希配对。 |
| `early.csv` | [早期模型的另一批 256 篇](../early/results/)，读取 `new_*.csv`，按同一篇编号配对。 |
| `switched.csv` | [早期权重切换读法](reroute.csv)，取上述新样本前 64 篇，两份权重各试三种读法，共 384 行。脚本会核对原生读法与早期原表。 |
| `patched.csv` | [交叉干预](patch_kv.csv)，同一批 64 篇与两份早期权重，分别使用重算和统一读 D，共 256 行。脚本逐项核对正常 CE 与遮前四次的代价。 |

[contrast.py](contrast.py) 中，组名带减号表示先在同一篇内做左减右。每次把同一批故事作为完整配对重抽，使用 Python 随机种子 966，5,000 次，取均值的 2.5% 和 97.5% 分位数。`npos` 是严格大于零的篇数，`trimmed` 是两端各删约 10% 后的均值，`loo_min`、`loo_max` 是每次删去一篇的均值范围。区间不覆盖重新训练的不确定性。[早期独立汇总](../early/summarize.py)另用 NumPy 重抽 10,000 次，区间端点会略有差别。

## 表 6、6a、6b 怎样读

5,000 步时，重算、末层共享、逐层回放、标准八层的平均前后差分别为 +0.00112、+0.03933、+0.04079、+0.10908。逐篇要求复用模型严格高于重算且低于标准八层时，末层共享仅有 107/256 篇满足，逐层回放为 111/256 篇。均值上的次序不能直接套到每篇故事。

令 `L1` 到 `L8` 分别表示只遮第 1 至 8 次调用的损失增量。逐篇拆分为

```text
edge   = L8 − L4
other  = (L5 + L6 + L7) − (L1 + L2 + L3)
nonadd = (back − L5 − L6 − L7 − L8) − (front − L1 − L2 − L3 − L4)
gap    = edge + other + nonadd
```

例如末层共享的三项均值为 +0.02960、−0.00514、+0.01486。第 8 减第 4 次是较大的一项，同时遮一整轮还会改变后续调用，不能用单次增量之和代替实测。`nonadd` 只记录两轮中这种偏差之差。

## 表 7a、7b 怎样检查解释

1,000 步独立训练的早期模型在另一批故事上，标准八层、普通循环、末层共享的前后差为 +0.04180、−0.03818、−0.02286。末层共享出现负值，说明“读同一份 KV 就必然更依赖后四次”不成立。权重、样本及归一化方式均需区分，不能据此认定同一模型训练中发生了翻转。

在 `switched.csv` 中，`loop_yoco` 表示普通循环权重临时改成读首轮 D，`yoco_replay` 表示末层共享权重临时改成逐层回放。`loop`、`yoco`、`replay` 三种读法分别为重算、统一读 D、读取首轮对应块。切换时保留训练得到的权重和归一化方式。结合正常损失 `ce` 判断临时改线的影响，不能将其当作按该读法训练后的结果。

在这 64 篇上，把重算切换为统一读 D，两份权重的前后差均上移（+0.01389、+0.02016），但未遮挡的 CE 一个上升、一个下降（+0.09655、−0.14746）。**改变模型依赖哪一轮，与改善正常预测是两个可以分别检验的问题。**

## 表 7c、7d 怎样检验“后四次补回了前面的损失”

在正式 256 篇故事上，`formal.csv` 中的 `decomp_interaction` 等于遮全部八次的代价减去两段分别遮挡的代价之和。独立八层为 0.01838，分轮重算、末层共享、逐层回放为 0.06401、0.06283、0.06571。后两者较重算的变化区间都包含零。它描述交叉熵的非加性，也会受输出非线性影响，不能直接解释成补回了多少信息。

另用 [patch_kv.py](patch_kv.py) 在早期 64 篇上记录正常和只遮首轮两次前向的中间量。冻结权重和归一化设置。对各读法都保留其自身的正常参考值。输入末 32 个位置的第 4 次输出，逐次指定第 5 至 8 次可读的全部 K、V，重新计算查询、残差和前馈。以该权重、该读法的正常 CE 为基准。

| 字段 | 第 4 次输出 | 后四次各自的 KV |
| --- | --- | --- |
| `both` | 来自受遮计算 | 来自受遮计算 |
| `h_only` | 来自受遮计算 | 来自正常计算 |
| `kv_only` | 来自正常计算 | 来自受遮计算 |

`residual = both − h_only − kv_only`，`restore_kv = both − h_only`，`restore_h = both − kv_only`。程序逐批核对两路输入来自同一次计算时能复原对应的 CE，并核对前 127 个位置的 KV 不变。只变 KV 的操作改变的是末 32 个位置受首轮遮挡影响后的内容。重算模型中后四次 KV 依赖输入状态，固定它们会主动阻断下游变化。表中差值不能解释为两个独立分量的唯一贡献。

## 复核图 6 的平均降幅与逐篇计数

只用 `patch_kv.csv` 的 `h_only` 列，按训练权重分别对照同一篇故事的两种运行读法。降幅等于 1 减去两种读法的平均代价之比。分母是同权重按重算运行时的平均额外损失。以下代码可从仓库根目录运行。

```python
import csv
from statistics import mean

with open("report/stage/patch_kv.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
for weights in ("loop", "yoco"):
    base, shared = [
        {int(r["id"]): float(r["h_only"]) for r in rows
         if r["weights"] == weights and r["route"] == route}
        for route in ("loop", "yoco")
    ]
    assert base.keys() == shared.keys() and len(base) == 64
    reduction = 1 - mean(shared.values()) / mean(base.values())
    lower = sum(shared[i] < base[i] for i in base)
    print(weights, f"{reduction:.1%}", f"{lower}/64")
# loop 24.0% 45/64
# yoco 29.1% 50/64
```

图 6 比较的是首轮扰动带来的增量。表 7b 另列正常预测的 CE。在表 7c 中，前段受阻后再遮后段的代价等于 `formal.csv` 同一模型的 `all8` 均值减 `front` 均值。

## 有原权重时从头重跑早期干预

另需 PyTorch、原验证流和组内早期 CPU 包的 `standard_best.pt`、`loop_best.pt`、`yoco_best.pt`。用实际路径替换示例参数。三个推理脚本均在 CPU 上以 FP32 运行，校验输入哈希，并对首个样本比较简化计算和全序列结果。

```bash
python report/early/audit.py --weights WEIGHTS --validation CORPUS/validation.bin --out results/q9/raw
python report/early/summarize.py --results results/q9/raw
python report/stage/reroute.py --weights WEIGHTS --validation CORPUS/validation.bin --out results/q9/reroute.csv
python report/stage/patch_kv.py --weights WEIGHTS --validation CORPUS/validation.bin --out results/q9/patch_kv.csv
```

[audit.py](../early/audit.py) 的 `--out` 是目录，[reroute.py](reroute.py) 和 [patch_kv.py](patch_kv.py) 的 `--out` 是新文件。以上命令单独保存重跑结果。[contrast.py](contrast.py) 默认读取仓库中的原表，不会自动切换到新生成的数据。
