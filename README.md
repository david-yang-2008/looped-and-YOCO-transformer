# **LOOPED-AND-YOCO-TRANSFORMER**

[浏览器在线演示](https://david-yang-2008.github.io/looped-and-YOCO-transformer/)

模型在浏览器中使用访问者自己的 CPU 运行，首次使用需要下载模型。

**[第 9 题合稿 · 循环 Transformer 的两轮分工与分层设计（22 页 PDF）](report/q9.pdf)** · [独立 LaTeX 源码](report/q9.tex) · [逐页数据与复算入口](report/) · [任务三结果](experiment%203/)

**两轮共用参数，为什么仍会分工？** 第 4 页按矩阵尺寸展开一次调用。第 5 页用相同编号比较 16 组正式方法，第 6 页追踪第 7 次调用怎样选择 KV。第 8–15 页从同一问题出发，测量故事结尾无法直接回看前文时的损失。共享权重要求两轮同步调整，复用 KV 则让后续查询重新取用首轮记录，让预测误差沿缓存返回首轮。种子 9 的 256 篇故事上，挡住第二轮直接回看，逐层回放相对重算的交叉熵优势从 0.02360 降至 0.00021 nat/目标。

**哪些层要读得远，哪些层要分开学？** 第 16–21 页从逐层遮挡和梯度得到两项预测，用六种配置、三个种子共 18 次重训检验。将完整历史留给每轮后两层，前两层缩至 64 个位置，三个种子均优于反向配置。相对全局回放基线，单改窗口少存 43.75% 的 KV，困惑度平均下降 1.81%。再为前两层增加独立输出投影，总降幅为 2.70%。把独立投影移至后两层也有收益，两种位置的胜负随种子变化。

**[5,000 步实验数据与复核](experiments/kv_reuse_5000/)** · [22 次训练终评总表](experiments/kv_reuse_5000/runs.csv) · [三种子对比](experiments/kv_reuse_5000/summary/train_paired.csv) · [GPU 测速](experiments/kv_reuse_5000/benchmark/benchmarks.csv)

**[KV 补充报告（9 页）](experiments/kv_supplement/artifacts/补充报告.pdf)** · [训练、探针与报告源码](experiments/kv_supplement/) · [FFN 门控检验与逐故事数据](experiments/ffn_gate/)

```text
├── models/                  早期模型、训练代码及三种架构图
├── experiments/             实验配置与结果
│   ├── kv_reuse_5000/       5,000 步训练、机制探针与单卡测速
│   ├── kv_supplement/       KV 补充报告、实验代码与复核说明
│   ├── ffn_gate/            FFN 门控检验与三个种子的逐故事数据
│   ├── training_loss.csv
│   ├── validation_ppl.csv
│   └── comparison.csv
├── analysis/                实验分析代码
│   ├── gradient_analysis.py
│   ├── hidden_states.py
│   └── kv_cache_analysis.py
├── report/                  前两问修订稿、复算脚本和补测入口
└── README.md                项目介绍
```

## 延伸问题

早期实验关注远距离上下文和生成重复性。当前报告的逐词实验使用真实前文，测量下一词概率。自由续写中的重复率仍需单独检验。

在有限的参数量与 KV Cache 预算下，稠密知识蒸馏能否缓解跨循环 KV 共享带来的表达能力限制，并使更深的循环计算得到有效利用？

其他可选问题包括以下几项。

- 强教师是否比自训教师更适合循环模型？
- 蒸馏能否缓解多轮循环中的梯度冲突？
- 蒸馏能否提高第三轮循环的信息利用率？
- 最后一层独立自注意力能否弥补固定 KV 表征的局限？
