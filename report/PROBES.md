# 八次调用、分轮梯度和逐次 KV 替换

`probes_extra.py` 是冻结权重的补测入口。它复用[正式训练代码](../experiments/kv_supplement/DLOPT9/training/net.py)、[分轮梯度算法](../experiments/kv_supplement/DLOPT9/training/probes.py)和[谱统计与故事抽样方法](../experiments/kv_supplement/probes_ext.py)。**仓库提供代码和原记录。正式补测还需本地权重和原始验证流。** 自检跑通仅说明小模型上的代码路径可用。

## 如何运行

在仓库根目录使用装有 PyTorch、NumPy 的 Python，版本可参照[训练环境](../experiments/kv_supplement/DLOPT9/training/README.md)。先运行不读取任何模型文件的 CPU 自检。

```bash
python report/probes_extra.py --self-test
```

自检用固定随机种子生成 8 段合成文本和 5 个宽度 16 的随机模型，检查八层有效秩、分轮梯度和替换结果。把原 K、V 原样传回时，输出必须和原路径一致。自检不保存结果。

正式测量示例，路径按本地目录调整。用 `--device cuda` 可切换到 GPU。

```bash
python report/probes_extra.py --checkpoint runs/loop_norm_s9/last.pt --data corpus --out results/extra --device cpu
python report/probes_extra.py --checkpoint weights/P1-replay_s19.pt --data corpus --out results/extra --device cuda
```

- `--checkpoint` 指向单个第 5000 步的文件。支持 `loop_norm`（两轮使用不同归一化参数的重算组）、`loop`、`replay`、`yoco` 的种子 9、19、29，以及种子 9 的 `std8`。标准模型没有第二次调用相同物理层的过程，故只做谱统计。
- 种子 9 依据[原探针校验值](../experiments/kv_reuse_5000/probes/representations/config.json)核对文件，并复核 256 篇原故事的顺序、逐篇基准交叉熵和循环模型前 8 篇的梯度。种子 19、29 依据[终值清单](../experiments/kv_supplement/terminal_models/manifest.json)核对原始文件或精简副本。自行重存的权重可能无法通过文件哈希检查。
- `--data` 是含 `validation.bin` 的目录。脚本核对语料和分词器的记录及验证文件哈希，复用原探针 256 篇故事的末尾 160 个 token，去掉 EOS。输入位置为 0–158，预测计分对象为 128–159。一次测一份权重，不更新模型。每次结果写入 `--out` 下的 `模型_s种子` 新目录，已有同名目录时停止。

## 怎样读结果

1. **再次经过同一层后，表示是否集中在更少方向？** `ranks.csv` 给出第 1 至第 8 次调用后的隐藏状态。每层拼接 256 × 159 个位置，使用奇异值占比的熵取指数，另报减去各维均值后的有效秩。有效秩只描述谱的集中程度，不能直接推断丢失了哪些信息。
2. **同一组参数的两次使用怎样影响最终损失？** `gradients.csv` 使用前 64 篇，每批 2 篇。将同一物理层的两次使用临时拆成等值副本，从同一个最终损失反传。按 Q 投影、O 投影和前馈层三组报告。层号 1–4 表示 A–D 四个物理层，0 表示把四层同组向量拼接。`cosine` 为两轮各自平均梯度的余弦，`cos_mean` 为逐批余弦均值。种子 9 的 `anchor8.csv` 专供核对原 8 篇结果。此项没有测量 K、V 投影梯度或实际优化器更新。
3. **读取同层上轮的记录，和读取首轮最后一层的记录，有何差别？** 每次只改第二轮的一次调用。以第 7 次为例，分别让它借第 3 次或第 4 次的 K、V，分三组测试只换 K、只换 V、同时换两者。替换覆盖全部输入位置，保留因果掩码，后面的层按原规则继续运行。第 8 次两种来源都指向第 4 次，因此没有来源间对比。

| 输出 | 读法 |
| --- | --- |
| `swaps_by_story.csv` | 每行一篇故事的一种改动。`call` 是目标调用，`native` 是原 KV 来源，`source` 是借用来源。`ce` 是原始损失，`delta_ce` 是改动后减原值，单位为 nat/目标 token。另报原路径下目标和借用层末 32 个位置的 Q、K、V、输出 H 余弦，Q、K 已做旋转位置编码。 |
| `swaps.csv` | 每种改动的平均损失增量。来源和原路径相同的行应接近零。 |
| `contrasts.csv` | 第 5–7 次分别按故事配对，`corresponding_minus_D` 为借同层减借第 4 次的损失。负数表示在这份冻结权重上，前者损失更低。 |
| `metadata.json` | 模型与数据哈希、种子、环境和故事顺序。 |

上述区间按故事配对重抽 5000 次，取 2.5% 和 97.5% 分位数。区间只覆盖该权重下故事抽样的不确定性，未作多重比较校正。比较两种来源时应直接看 `contrasts.csv` 的配对差值。共享方案中实际读取相同 KV 时，余弦接近 1 是接线规则的结果。单次替换只能测出训练完成后对来源的敏感性。它无法单独解释从头训练后不同模型的分数差，也无法代表改动缓存策略后的运行成本。
