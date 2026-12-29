# 循环 Transformer 与 KV 复用 · 补充实验

[九页补充报告](artifacts/补充报告.pdf) · [LaTeX 源文件](artifacts/补充报告.tex) · [文献对照初稿](literature.md) · [22 组实验数据](../kv_reuse_5000/) · [FFN 门控检验](../ffn_gate/)

四层 Transformer 循环两次，第二轮可以重算 KV、统一读取首轮末层，或逐层回放首轮对应层。在本次 TinyStories 实验的三个种子上，逐层回放的终评交叉熵均低于分轮归一化的重算和统一读取。报告还比较了梯度裁剪、前缀遮挡、缓存占用与单卡测速。各比较的样本单位、适用范围和文献复核事项见报告正文。

## 从数据复核报告

以下命令在 `experiments/kv_supplement/` 下执行。保留相邻的 `kv_reuse_5000/`。核对数据、恢复分析目录和生成 LaTeX 只用 Python 3.9 以上的标准库，无需联网或加载模型。

```bash
python ../kv_reuse_5000/verify.py
python prepare_results.py
python make_supplement.py --root .
```

[prepare_results.py](prepare_results.py) 按已发布的 SHA-256 清单校验并复制数据。种子 9 的表格放进 `DLOPT9/data/`，探针、计时、复训和配对结果放进 `artifacts/`。已有同名文件且内容不同时，脚本会停止。仓库保留绘图所需的汇总和矢量图，省略机器标识、原始语料片段和部署信息。

如需从测量表和汇总文件重新绘图，在副本中先运行 `python report.py`，再运行 `python make_supplement.py --root .`。绘图用 NumPy 2.0.0 和 Matplotlib 3.9.0，会改写图表与汇总文件。

直接编译仓库里的 LaTeX 可以跳过 Python 步骤。使用 XeLaTeX，字体为 SimSun、Microsoft YaHei、Times New Roman 和 Consolas。

```bash
cd artifacts
xelatex -interaction=nonstopmode -halt-on-error 补充报告.tex
xelatex -interaction=nonstopmode -halt-on-error 补充报告.tex
```

## 实验代码

| 实验 | 源码 | 对应记录 |
|---|---|---|
| 种子 9 的十组模型、训练及数据预处理 | [DLOPT9/training](DLOPT9/training/) | [基线数据](../kv_reuse_5000/seed9/) |
| 梯度裁剪、重复段和换批对照 | [stability.py](stability.py) · [baseline_checks.py](baseline_checks.py) · [audit_controls.py](audit_controls.py) | [稳定性](../kv_reuse_5000/probes/stability/) · [20 组对照](../kv_reuse_5000/summary/controls.csv) |
| 前缀遮挡、Value 分解、激活和梯度 | [probes_ext.py](probes_ext.py) · [geometry.py](geometry.py) | [机制探针](../kv_reuse_5000/probes/) |
| 单卡交替测速 | [benchmark_ext.py](benchmark_ext.py) | [计时明细](../kv_reuse_5000/benchmark/) |
| 种子 19、29 复训和窗口配对 | [train_ext.py](train_ext.py) · [pair_ext.py](pair_ext.py) | [训练记录](../kv_reuse_5000/runs/) · [窗口配对](../kv_reuse_5000/windows/) |

### 运行 CPU 测试

在本目录安装好 PyTorch 和 NumPy 后运行。测试用合成输入检查模型、缓存、断点恢复、配对和测速流程。

```bash
python DLOPT9/training/test_net.py
python DLOPT9/training/test_pipeline.py
python test_train_bench.py
```

### 重新训练或运行探针

使用单独的工作副本，避免将新结果混入公开记录。原实验使用 PyTorch 2.5.1、CUDA 12.1 和支持 BF16 的 GPU。先参考[基线训练说明](DLOPT9/training/README.md)准备语料和种子 9 权重。下列示例从本目录读取 `corpus/{train.bin,validation.bin,meta.json}` 和 `weights/<模型>.pt` 或 `weights/<模型>_s9/last.pt`。公开仓库只保留[新增模型的校验清单](terminal_models/manifest.json)，不含语料、权重或优化器状态。

```bash
python prepare_results.py --seed9-only
python train_ext.py --model replay --seed 19 --data corpus --out runs/P1-replay_s19
python probes_ext.py --part p02 --weights weights --data corpus --out runs/P0-2
python probes_ext.py --part p03 --weights weights --data corpus --out runs/P0-3
python benchmark_ext.py --weights weights --data corpus --out runs/P0-4
```

训练、窗口配对和测速可用 `STOP` 文件请求暂停。可选环境变量 `KV_STOP_AT` 使用 ISO 8601 时间，建议包含时区。未设置时不沿用原服务器的到期时间。
