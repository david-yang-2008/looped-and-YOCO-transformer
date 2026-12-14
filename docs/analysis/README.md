# 8 次调用基线的 CPU 评测和复核

[结果与统计口径](../experiments/cpu_eval/README.md) · [训练损失](../experiments/training_loss.csv) · [验证 PPL](../experiments/validation_ppl.csv) · [模型对照](../experiments/comparison.csv)

## 不加载模型，直接复核汇总表

在仓库根目录执行。此步骤只依赖 Python 和 NumPy，读取三份原始训练日志、逐窗口测量和逐故事数据，默认写入新的 recomputed 目录。无需下载权重或语料。

```bash
python analysis/summarize_cpu.py --out recomputed
```

| 输出 | 取值方式 |
|---|---|
| training_loss.csv | 按 step 和 tokens 对齐 standard.csv、loop.csv 和 yoco.csv 中的 train_ce，保留 1,000 步原值，不平滑。 |
| validation_ppl.csv | 从相同日志的 val_ppl 取出 41 个共同记录点，无插值。 |
| comparison.csv | 从日志提取最终验证值，另列 CPU 验证、KV 存储、推理吞吐、上下文收益与生成重复率。 |
| cpu_eval/ | 重新生成逐故事、逐层、配对区间、生成计数及计时汇总。 |

训练数据量一致，每组 32,768,000 个 token。模型名 yoco 在此指 Loop+YOCO，不含后续 13 层或蒸馏实验。所有 stories 以原文 SHA-256 标识。故事预览与日志验证流的取样不同，不要按行号连接数据。三组共享同一批 77 篇故事，比较解码策略时采用所有组合共同满长的 62 篇。

## 从权重运行 CPU 评测

需要原始模型包中的三个 `*_best.pt`、模型代码及 tokenizer.json，另需验证流 validation.bin 与预览响应 val.json。权重与原始语料不在本仓库的这次提交中。请使用可信模型包，替换下方示例路径。第二条命令的输出目录应当不存在。

```bash
python analysis/replay_cpu.py --package "CPU分享包" --validation "validation.bin" --stories "val.json" --check-only
python analysis/replay_cpu.py --package "CPU分享包" --validation "validation.bin" --stories "val.json" --out "new_results"
```

| 脚本 | 作用 |
|---|---|
| [kv_cache_analysis.py](kv_cache_analysis.py) | 复算 16 个验证窗口，对 5 个长度检查缓存字节数、末位 logits 和 top-1，另用固定真值续文计时。 |
| [hidden_states.py](hidden_states.py) | 捕获 8 次调用，重建注意力，记录余弦相似度、相对更新量和 11 种远端遮挡干预。 |
| [gradient_analysis.py](gradient_analysis.py) | 冻结模型，对 H0 至 H8 的隐状态求损失梯度，按位置汇总，并与干预基线交叉核验。 |
| [q9_eval.py](q9_eval.py) | 生成贪心结果及三组 top-p 结果。上下文 CE 统一采用 hidden_states.py 的干预基线。 |
| [summarize_cpu.py](summarize_cpu.py) | 逐篇配对、校验 924 条生成记录、重算 Rep-4、对故事做 10,000 次配对 bootstrap。 |
| [replay_cpu.py](replay_cpu.py) | 校验输入哈希并依次运行各步骤。 |

记录环境为 Windows、Intel Core i7-1355U、Python 3.13.7、PyTorch 2.15.0+cpu、NumPy 2.5.5、tokenizers 0.23.3。前向和计时为 FP32、4 线程，梯度为 2 线程。计时会受硬件和后台负载影响。

[原始验证语料](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt) 经 [prepare_data.py](../models/prepare_data.py) 逐篇分词、加 EOS，存为小端 uint16。另取 [TinyStories 验证预览](https://datasets-server.huggingface.co/first-rows?dataset=roneneldan%2FTinyStories&config=default&split=validation) 前 100 篇。在线响应若有更新，需使用与此次评测一致的原始文件。校验按文件字节执行，请保留原始换行符。

[权重和验证流哈希](../experiments/cpu_eval/cpu/checkpoints.json) · [生成参数和实际源码哈希](../experiments/cpu_eval/cpu/decode_runs.json) · [预览响应哈希](../experiments/cpu_eval/layers/standard/gradient/gradient_summary.json)
