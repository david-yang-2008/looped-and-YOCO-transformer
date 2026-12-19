# 数据目录与统计口径

[返回实验首页](README.md) · [全部运行](runs.csv) · [全部图表](figures/)

## 每行代表什么

| 路径 | 行或文件的单位 | 连接方式 |
|---|---|---|
| [runs.csv](runs.csv) | 每个模型与训练种子一行，共 22 行 | 用 `variant, seed` 标识运行。`trace` 是逐步日志相对于本目录的路径。 |
| [seed9/](seed9/) | 10 组首轮训练，共 50,000 步 | [train.csv](seed9/train.csv) 先按 `variant` 筛选，再按 `step` 排序。[experiments.csv](seed9/experiments.csv) 含训练配置、数据哈希和终评。 |
| [runs/](runs/) | 12 组新增训练，各 5,000 步 | 目录名为 `模型_s种子`。每组有 `metrics.csv`、`blocks.csv` 和 `summary.json`。核心组另有两次干预记录，窗口组另有 `stories.csv`。 |
| [summary/](summary/) | 五个核心模型、六个配对比较及训练过程统计 | `model` 与 `variant` 对应。`contrast` 取左减右，负的 CE、PPL 差有利于左侧。 |
| [probes/](probes/) | 梯度事件、各层注意力与表示诊断 | `layer` 通常指调用序号。`physical` 是共享参数的物理层。相同故事用相同哈希标识。 |
| [benchmark/](benchmark/) | 7 个模型 × 7 轮 × 3 个推理批量 | 按 `model, round, batch` 定位单次测量。`position` 是当轮执行顺序。 |
| [windows/](windows/) | 种子 19 的窗口位置对照 | 按 `block` 或 `story` 配对。`delta_ce` 固定为 `local_last − local_first`。 |

### 训练和评估

- TinyStories，TinyLlama 32k 分词器，宽度 512，8 头，前馈宽度 2,048。AdamW 学习率 0.0003，权重衰减 0.01，梯度裁剪阈值 1.0，BF16 混合精度。
- 每步 4 条序列 × 16 次累积 × 512 个目标，共 32,768 个训练目标。每组训练 163,840,000 个目标，数据顺序固定。种子 9 覆盖全部 10 个模型，19 覆盖五个核心模型和两个窗口模型，29 覆盖五个核心模型。
- `std4`、`std8` 为四层、八层独立基线。四个物理层重复两轮时，`yoco` 和 `yoco_tied` 在第二轮读取第 4 次调用写入的 KV，`replay` 依次读取第 1 至 4 次调用写入的 KV。这里的 YOCO 变体将首轮末层输入归一化后投影成共享 KV，结果适用于本项目这一实现。
- `kv_mib_fp32` 按单条 512 位置序列、FP32 和实际 KV 组数计算。新增运行的参数量、调用深度、KV 组数与缓存容量沿用对应首轮模型的结构记录。
- `train_ce` 为当步训练交叉熵，`grad_norm` 为裁剪前全局梯度范数。空白监控值表示该步未评估。训练过程使用验证块 0–63，终评使用 64–255 共 192 块、98,304 个目标。以第 5,000 步的 `final_ce` 和 `final_ppl = exp(final_ce)` 为准。`best_ppl` 来自监控集。
- CE 单位为 nat/目标。终评直接累积与逐块均值之间可能有浮点舍入差异。种子 9 现有归档保留了终评汇总，未提供逐块终评明细。跨种子的 `sd` 以样本数减一为分母。
- [训练曲线](summary/paired_curves.csv) 每 500 步形成一个不重叠区间，`end_step` 为区间末步。训练均差使用区间全部更新，监控均差使用固定的五个百步评估点。[后期对比](summary/paired_late.csv) 单列最后 25 个监控点中差值为负的次数。

### 三类机制探针

1. **稳定性。** [原批次统计](probes/stability/) 比较第 1,129、2,001 步与前后各 50 步。`repetition_by_step.csv` 扫描周期 1、2 的连续重复段，长度允许跨 512 词元的输入边界。新增核心组在更新前用副本做梯度对照，`run_prev/next` 替换重复段，`sham_prev/next` 替换等长普通段，分别取前、后相邻批次同一位置的内容。正式训练继续使用原批次。[20 行明细](summary/controls.csv) 共享两个事件，不能当作 20 篇独立文本。
2. **前缀读取。** [attention_by_story.csv](probes/attention/attention_by_story.csv) 使用种子 9 的终步权重，4 个模型各 8 次调用、256 篇故事。每篇取末尾 160 个词元，前 159 个作输入，只评估最后 32 个查询。`first1/4/8` 为窗口前端的注意力占比，真实故事开头另见 [story_starts.csv](probes/attention/story_starts.csv)。`far` 对应第 0–95 个键，`contrib_prefix` 是加权 Value 模长之和的占比，`delta_ce` 为单次调用遮挡前缀后减原始 CE。[geometry.json](probes/attention/geometry.json) 用故事间几何均值分解输出投影相对残差的变化。该变化倍数不能直接换算成 CE 倍数。
3. **表示与梯度。** [activations.csv](probes/representations/activations.csv) 默认取末 32 个查询，后缀 `_all` 取全部 159 个输入位置，异常值按绝对值超过对应词元 RMS 的 6 倍计。[谱](probes/representations/spectra.csv) 对 256 × 159 个位置合并计算，有效秩是归一化奇异值分布的熵取指数。[gradients.csv](probes/representations/gradients.csv) 用终步的 64 篇故事，先对梯度求平均，再计算两轮余弦和首轮与次轮范数之比。首轮存档的 [时序梯度](seed9/gradients.csv) 固定使用 8 篇故事。

### 测速与窗口复验

[测速配置](benchmark/config.json) 固定同一张 RTX 4090。推理为 FP32，预填充 384 个位置，逐步输入 128 个真实词元。批量为 1、16、64。计时前热身并同步 CUDA，按 7 轮报告中位数和中位绝对偏差。训练吞吐为 BF16，每个模型每轮测一次，在三个推理批量行中重复出现。单模型训练计时样本量为 7。首轮汇总里的速度来自不同设备和协议。

`prefill_ms` 以毫秒计，`decode_tok_s` 以全批次每秒生成的词元数计。`decode_peak_mib` 只看解码阶段，`peak_mib` 涵盖预填充与解码。显存取 PyTorch 分配峰值。首页的变化率以组中位数之比计算，[paired.csv](benchmark/paired.csv) 另列同轮比值的中位数。没有直接测量显存带宽。

窗口模型第二轮用 W 表示最近 64 个位置，G 表示全部可见历史。`local_last` 对应 WWWG，`local_first` 对应 GWWW，`local_all` 对应 WWWW。配对故事区间按哈希排序后，用固定随机种子 966 有放回重抽 5,000 次，每次保留 256 对，取均差的 2.5% 和 97.5% 分位数。训练种子和重采样种子用途不同。

### 数据范围

保留原始测量精度，发布版去掉了机器标识、任务时间戳、词元文本、重复段词元序列和故事首词元编号。训练日志与评估明细只含数值、模型名称和配对标识等字段。数据与权重摘要可用于对照本地副本，原始文件不全在仓库中。发布文件以 [SHA256SUMS](SHA256SUMS) 为准。
