# 实验代码

如果只需要修改 PDF 或核对结果，可参阅[补充报告及复核说明](../../README.md)。这里的命令会新建本地结果目录，适合需要独立复验时使用。正式训练的配置为 Linux、RTX 3090、PyTorch 2.5.1+cu121，单卡单进程。使用独立机器或已分配的 GPU。以下用 Bash 在当前 training 目录执行。

## 1. 环境与测试

示例使用 Python 3.11 和支持 CUDA 12.1 的驱动。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 tokenizers==0.23.3
python test_net.py
python test_pipeline.py
```

test_net.py 检查模型结构、缓存和因果性。test_pipeline.py 在临时目录用合成数据进行 CPU 小测试与中断恢复测试，合成数据不得当作正式结果。

## 2. 生成语料

```bash
python prepare_data.py --out-dir ./corpus
```

prepare_data.py 来自[原项目](https://github.com/david-yang-2008/looped-and-YOCO-transformer)，会读取同目录 tokenizer.json，按固定版本下载 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) 并分词，输出 train.bin、validation.bin、meta.json。分词器来自 [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)。若已有相同预处理结果，可直接使用其目录，先核对[种子 9 记录](../../../kv_reuse_5000/seed9/experiments.csv) 的哈希值。训练前还会核对二进制文件与 meta.json 是否一致。

## 3. 运行十组或其中一组

在已分配一张可见 GPU 的环境里，可按顺序运行以下命令。只想训练一组时将 for 列表缩短为单个组名。使用新的输出目录以防与现有结果混淆。

```bash
set -e
for v in std8 std4 loop loop_norm yoco_tied yoco replay local_last local_first local_all
do
  python train.py --variant "$v" --data ./corpus --seed 9 --steps 5000 --batch 4 --run "./runs/${v}_s9"
done
python summarize.py --out ./runs
python export_results.py --out ./runs
```

net.py 使用 PyTorch 基础模块实现十种结构，train.py 串联固定数据流、AdamW、验证、检查点与增量解码。probes.py 负责梯度、隐状态、遮挡统计。summarize.py 生成结果表与配对区间。export_results.py 打包测量值，不包含模型权重。重用同一 run 目录时程序会读取已有检查点，完成的组会跳过。更换实验配置请使用新目录。单卡顺序执行与原始多卡独立并行具有相同设置，硬件负载和 GPU 浮点运算可能造成速度或数值差异。
