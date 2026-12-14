# YOCO-13 · 循环深度与稠密知识蒸馏

在相同的新增训练 token 预算下，把 Loop-YOCO 从 8 层加深到 13 层能否降低验证困惑度？在固定 13 层结构后，自训 Standard 和外部 Stories110M 两位教师各自能带来多少变化？

![YOCO-13 结构图](../YOCO-13.png)

## 模型与损失

- [GrownYOCO](probe_depth.py) 从 [8 层 Loop-YOCO](../../models/looped_yoco.py) 的第 1,000 步权重出发。4 个共享块依次执行三轮，末尾增加一个独立的自注意力块。隐藏维度 512，8 头，FFN 2048，共 37,369,349 个参数。
- 第 5 至 12 层各自计算 Q，读取首轮第 4 层已经旋转过的 K 和对应的 V。第 13 层独立计算 Q、K、V。增量解码保留 5 组 KV。
- 第三轮的归一化参数从第二轮复制，末层从第 4 层复制，复制后独立训练。新增的 5 层分别按 `x + g × (F(x) − x)` 更新。续训时每个门值从 0.01 开始，置零可检验初始输出是否完全恢复到 8 层模型。
- 蒸馏对每个位置的全部 32,000 个词计算概率。冻结教师，默认损失为 `(1−α) CE + α T² KL(p_teacher ‖ p_student)`，其中 `p = softmax(logits / T)`，α = 0.5，T = 1。无教师组只用真实标签的交叉熵。外部教师在输入和输出两端交换边界 ID 1 和 2。

## 先在 CPU 上自检

从仓库根目录执行以下命令。推荐 Python 3.11 或 3.12，安装与机器匹配的 [PyTorch](https://pytorch.org/get-started/locally/)（建议 2.6 或更新版本）和 NumPy。自检使用随机权重和合成 token，无需下载数据或模型。

```bash
python -m pip install "numpy>=1.26,<3"
python "advanced models/yoco13/test_yoco13.py"
```

[自检](test_yoco13.py) 覆盖参数量、零门控等价性、缓存解码与完整前向的一致性、分块蒸馏损失和梯度。自检中的 T = 2 用于验证温度缩放公式。

## 准备续训材料

沿用仓库中的 [基础模型实现](../../models/models.py) 和 [TinyStories 数据处理脚本](../../models/prepare_data.py)。默认相对路径如下。

| 文件 | 用途 |
| --- | --- |
| `models/tokenizer.json` | [固定版本的分词器](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/fe8a4ea1ffedaf415f4da2f062534de366a451e6/tokenizer.json) |
| `models/data/{meta.json,train.bin,validation.bin}` | 与起点权重匹配的预处理数据，可用 `--data-dir` 指定其他目录 |
| `models/runs_shared68/yoco/best.pt` | 所有组共同的学生起点，可用 `--student` 指定 |
| `models/runs_shared68/standard/best.pt` | 自训教师组需要，可用 `--standard` 指定 |
| `models/runs_shared68/loop/best.pt` | 仅四模型对比脚本需要 |
| `advanced models/yoco13/stories110M.bin` | [Karpathy 的外部教师](https://huggingface.co/karpathy/tinyllamas/blob/main/stories110M.bin)，可用 `--weights` 指定 |

脚本校验起点步数、已用 token 数及相关文件哈希。外部教师 SHA-256 为 `515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24`。仅下载所选实验需要的权重。

<details>
<summary>没有第一阶段材料时，如何重建起点</summary>

先将上表的分词器保存为 `models/tokenizer.json`。在配置好 CUDA 和两张可用 GPU 的 Linux 环境中，从仓库根目录运行以下命令。已有相同数据或权重的步骤可以跳过。

```bash
python -m pip install tokenizers==0.23.3
python models/prepare_data.py
python -m torch.distributed.run --nproc_per_node=2 models/looped_yoco.py --out models/runs_shared68 --batch 1 --accum 32 --seq 512 --steps 1000 --eval-every 25 --eval-batches 8 --log-every 1
```

需要其他模型时，将最后一条命令中的入口换为 `models/standard_transformer.py` 或 `models/looped_transformer.py`。重训所得权重可能与原实验不同。若最佳验证步早于 1,000，续训请显式传入第 1,000 步的 `last.pt`。两个 CPU 检查脚本也支持在独立目录中放置第 1,000 步的 `yoco_best.pt`、`standard_best.pt`、`loop_best.pt` 并指定 `--checkpoints`。

</details>

## 续训与对照

[训练入口](train_pilot.py) 使用一个进程和一张 GPU。先以无教师组跑两步检查数据和权重。改用 CPU 时追加 `--device cpu`。

```bash
python "advanced models/yoco13/train_pilot.py" --depth 13 --teacher none
```

四组分别从同一个 8 层检查点开始。下表给出实验设计，结果以各次运行的验证记录为准。

| 组别 | 有效深度 | 教师 | 主要比较 |
| --- | ---: | --- | --- |
| A | 8 | 无 | 继续训练的基线 |
| D | 13 | 无 | D 与 A 比较加深及新增参数的综合影响 |
| E | 13 | Standard | E 与 D 比较自训教师的作用 |
| F | 13 | Stories110M | F 与 D 比较外部教师的作用，F 与 E 比较教师选择 |

每步累积 64 条长度为 512 的序列，200 步新增 6,553,600 个训练目标，从偏移 32,768,000 开始。默认 AdamW 学习率为 0.00003，随机种子为 9。以下命令复现 F 组配置。运行其他组时按表更换 `--depth` 和 `--teacher`，教师取值为 `none`、`standard` 或 `stories110M`。

```bash
python "advanced models/yoco13/train_pilot.py" --depth 13 --teacher stories110M --steps 200 --accum 64 --eval-blocks 64 --alpha 0.5 --temperature 1 --save
```

每次执行在脚本旁的 `runs_yoco13/` 新建目录，写入 `config.json` 和 `metrics.jsonl`。加 `--save` 时另存最终学生权重 `student.pt`。比较第 0 和第 200 步的验证 CE 与 PPL，使用跳过最前 16 块后均匀选出的相同 64 块，共 32,768 个验证目标。各组训练损失定义不同，不能直接据此排序。外部教师与本项目的训练样本可能重叠，教师得分只能作为选型参考。

## 可选的 CPU 检查

- `python "advanced models/yoco13/probe_depth.py"` 用真实权重验证新增层、缓存及两位教师对应的学生梯度，写入 `depth_check.json`。
- `python "advanced models/yoco13/compare_teachers.py"` 在相同的验证块上评估三个第一阶段模型与外部教师，写入 `teacher_check.json`。它要求原始验证窗口包含 16 个块。

数据、权重及原始运行目录留在本地。分享结果时，请把去除本机路径的实验配置和验证指标汇总到 [experiments](../../experiments/)。
