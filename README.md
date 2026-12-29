# **LOOPED-AND-YOCO-TRANSFORMER**

[浏览器在线演示](https://david-yang-2008.github.io/looped-and-YOCO-transformer/)

模型在浏览器中使用访问者自己的 CPU 运行，首次使用需要下载模型。

**[第 9 题报告 · 从 KV 回放到分层设计（PDF）](report/q9.pdf)** · [LaTeX 源码](report/q9.tex) · [图表与复算](report/) · [分层数据](report/allocation/)

**长历史留给哪些层，分轮参数给哪些层？** 四层模型按 A、B、C、D 的顺序运行两轮。任务二（a）在相同参数、深度和归一化方式下比较三种 KV 来源。逐层回放（Replay）在三个种子上的终评困惑度都最低，缓存量是分轮重算的一半。

**任务二（b）给出两个选层依据。** 在种子 9 的 Replay 上，遮住远处前文时，C、D 的预测损失平均上升更多。A、B 的注意力输出投影则更受首轮梯度主导。任务三据此检验把完整历史留给 C、D、把独立的第二轮输出投影给 A、B 的方案。报告第 11–12 页列出六组对照，尚待训练。

**[5,000 步实验数据与复核](experiments/kv_reuse_5000/)** · [22 组终评总表](experiments/kv_reuse_5000/runs.csv) · [三种子对比](experiments/kv_reuse_5000/summary/train_paired.csv) · [GPU 测速](experiments/kv_reuse_5000/benchmark/benchmarks.csv)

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
