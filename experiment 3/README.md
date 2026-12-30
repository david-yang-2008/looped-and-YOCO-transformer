# 任务三 · 循环 Transformer 的长历史和独立投影分别应给哪些层？

[合稿 PDF](paper/bridge.pdf) · [LaTeX 源码](paper/bridge.tex) · [理论与实验分析](analysis/interpretation.md) · [任务二、三写作建议](analysis/writing.md) · [在线结果看板](https://david-yang-2008.github.io/looped-and-YOCO-transformer/experiment%203/) · [离线 HTML](实验三结果.html) · [训练记录和模型权重](runs/)

**三种子、六组、18 次完整重训。** 在等缓存、等参数下，把两层短窗放在 A、B 而把完整历史留给 C、D，三次都更好。固定 AB 短窗后，分别给 AB 或 CD 增加独立的第二轮输出投影，三次都优于不增加投影。两种投影位置直接比较，AB 只赢一次。

**来自任务二的两个预测有不同的适用范围。** 屏蔽远前缀直接检验读取通路的价值，可以提出缩窗位置预测。共享投影的梯度差给出固定权重附近的改进方向。事后沿用任务二的等步长公式复算，在 W 终点只放开 AB 能保留全放开最大一阶降损的 97.14%，只放开 CD 为 77.97%。这个排序在三个种子上都成立，却没有稳定预测重新训练 5,000 步后的胜负。[推导与反例](analysis/interpretation.md) · [复算表](analysis/first_order.csv)

## 设计与终评

物理层 ABCD 运行两轮，第二轮按层使用首轮写入的 KV。RMSNorm 分轮独立。短窗含当前词元，共 64 个位置，对该层两轮都生效。分轮只给选中层的第二次调用增加独立 $W_O$，初值逐值复制。Q、FFN 等其余共享规则不变。训练前约定见[设计记录](code/DESIGN.md)和[讨论稿](plan/任务三方案与任务二写作要点.pdf)，历史背景见[任务二报告](../report/q9.pdf)。

| 组 | 短窗层 | 分轮投影层 | 参数量 | 持久 KV，MiB | 终评 CE | 终评 PPL |
|---|---|---|---:|---:|---:|---:|
| R | 无 | 无 | 33,169,920 | 4.00 | 1.48059 | 4.3956 |
| W | AB | 无 | 33,169,920 | 2.25 | 1.46234 | 4.3161 |
| C | CD | 无 | 33,169,920 | 2.25 | 1.50480 | 4.5033 |
| S | 无 | AB | 33,694,208 | 4.00 | 1.47174 | 4.3568 |
| WS | AB | AB | 33,694,208 | 2.25 | 1.45321 | 4.2768 |
| D | AB | CD | 33,694,208 | 2.25 | 1.45387 | 4.2796 |

每组的 CE、PPL 分别为种子 9、19、29 的算术均值。每次 163,840,000 个训练目标。终点评分使用固定 192 个验证块，共 98,304 个目标。监控的 64 个块另计。可选 F 未训练。

| 原定问题 | 对照 | 配对 ΔCE 均值 ± 样本标准差 | 左侧 CE 更低 |
|---|---|---:|---:|
| 等资源交换短窗位置 | W−C | −0.042460 ± 0.001116 | 3/3 |
| 等资源交换分轮位置 | WS−D | −0.000656 ± 0.003132 | 1/3 |
| 在 AB 缩窗下增加 AB 投影 | WS−W | −0.009131 ± 0.002986 | 3/3 |
| AB 上的两个改动有无协同 | (WS−W)−(S−R) | −0.000284 ± 0.003517 | 1/3 为负 |
| 联合设计相对基线 | WS−R | −0.027374 ± 0.004429 | 3/3 |

WS 相对 R 的配对 PPL 平均降低 **2.70%**，单序列、512 词元、BF16 的持久 KV 减少 **43.75%**，参数增加 **1.58%**。若保持参数量不变，W 的配对 PPL 也降低了 **1.81%**。各次训练中位吞吐的均值从 R 的 13.43 万降至 WS 的 11.05 万词元/秒。本轮没有测量解码延迟。三种子用于描述性比较，不足以证明两个分轮位置等价。

![窗口和投影位置两项对照，训练阶段及配对终评](analysis/trajectory.svg)

## 文件与复现

| 需要的内容 | 入口 |
|---|---|
| 曲线、资源、终评与逐种子结果 | [自包含结果页，下载后可直接打开](实验三结果.html) · [结果说明](实验三结果说明.md) · [原看板及生成工具](dashboard/) |
| 原始数据与统计 | [18 份运行目录](runs/) · [逐次结果](runs.csv) · [逐组均值](by_arm.csv) · [配对差](pairs.csv) · [主要对照汇总](summary.csv) |
| 事后核对 | [按阶段的监控差](analysis/monitor_phases.csv) · [监控与终评](analysis/endpoints.csv) · [留一种子](analysis/leave_one_out.csv) · [分块胜数](analysis/block_wins.csv) · [梯度分解](analysis/gradient_layers.csv) |
| 训练前材料与实现 | [原方案 PDF 和 TeX](plan/) · [架构图](code/architecture.html) · [任务二原表快照](code/evidence/) · [模型](code/model.py) · [训练](code/train.py) · [汇总](code/report.py) |
| 归档与校验 | [最终结果包](task3_results.zip) · [云端原始结果包](results.zip) · [文件清单](sha256.csv) · [回收校验](verification/summary.json) · [交付文件 SHA-256](SHA256SUMS.txt) |

### 只看报告或重算表格

下面的命令在 `experiment 3` 目录内运行。仅复算表格使用 Python 标准库即可，无需下载权重。

```bash
python verify.py
python analysis/diagnostics.py
python analysis/geometry.py
```

`verify.py` 逐一核对实验文件和原交付 ZIP，缺少大文件时会列出待下载的模型。`diagnostics.py` 从原始日志复算对照表和 SVG。`geometry.py` 只用已记录的梯度做一阶推导，表中的 AC、AD、BC、BD 代表假想的分层自由度，没有额外训练这些方案。

### 下载及加载权重

所有 18 份终步权重位于 `runs/组名_s种子/weights.pt`，使用 Git LFS 保存，共约 2.41 GB。已克隆仓库且安装 Git LFS 时，可在**仓库根目录**按需执行其一。

```bash
git lfs pull --include="experiment 3/runs/WS_s9/weights.pt"
git lfs pull --include="experiment 3/runs/*/weights.pt"
```

加载示例在 `experiment 3/code` 下执行，使用 PyTorch 2.5。

```python
import torch
from model import Model

ckpt = torch.load("../runs/WS_s9/weights.pt", map_location="cpu", weights_only=True)
assert ckpt["step"] == 5000
model = Model(ckpt["config"]["arm"])
model.load_state_dict(ckpt["model"], strict=True)
model.eval()
```

从 `experiment 3` 运行 `python verify.py --load` 可在 CPU 上严格加载全部模型。为避免重复存储，仓库直接保存每份权重。执行 `python verify.py --zip task3_weights.zip` 可重建与原交付包逐字节一致的 ZIP，脚本会自动核对 SHA-256。额外需要约 2.41 GB 空间。

### 测试和重训

训练环境为单卡 RTX 4090、Python 3.12、PyTorch 2.5.0+cu124、NumPy、BF16。`code` 中执行 `python -B -m unittest -v test_model test_pipeline` 即可在 CPU 上做小模型和汇总测试。两个原始 ZIP 不包含训练语料。重训时使用[任务二语料准备程序](../experiments/kv_supplement/DLOPT9/training/prepare_data.py)和同目录的分词器得到原始二进制语料。保留 `code/data/meta.json` 作为归档记录，另建一个**空的工作目录**复制训练代码，避免覆盖原始实验结果。以下为从 `experiment 3` 发起的 Linux 示例。

```bash
mkdir task3-retrain
cp code/*.py task3-retrain/
cd task3-retrain
python prepare.py /path/to/task2/data
python run.py check
```

`prepare.py` 检查原语料指纹后截取训练前缀。正式训练由 [run.py](code/run.py) 的 `start --plan full` 启动，另需按实际情况传入 `--rate`、`--hours`、`--used-min`。脚本只管理训练队列。此次归档的训练已结束。`dashboard/publish.py` 与 `dashboard/offline.py` 的输入路径已指向仓库内的回收记录，后者可重建原离线 HTML。`dashboard/audit_download.py --weights` 提供额外的逐项回收检查。

训练前设计、最终实测与事后复算分开保留。原实验沿用任务二的验证流，未声称新盲测或普遍最优。
