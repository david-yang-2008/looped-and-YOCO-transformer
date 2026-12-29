# **LOOPED-AND-YOCO-TRANSFORMER**

[浏览器在线演示](https://david-yang-2008.github.io/looped-and-YOCO-transformer/)

模型在浏览器中使用访问者自己的 CPU 运行，首次使用需要下载模型。

**[第 9 题报告 · 循环 Transformer 中的参数共享与跨轮 KV 复用（PDF）](report/q9.pdf)** · [LaTeX 源码](report/q9.tex) · [图表与复算](report/)

**两轮怎样分担读取？** 在 256 篇相同故事上，分别遮住前四次和后四次对远处前文的直接读取。遮后段比遮前段多出的平均损失，从独立八层的 0.10908 降到循环重算的 0.00112，统一读末层与逐层回放又回升到约 0.040 nat/目标。首轮受阻后，三种循环模型对第二轮直接读取的依赖都进一步上升。[第 8–9 页的遮挡与固定权重实验](report/stage/)

**第二轮的误差传给谁？** 参数共享让两次梯度相加，KV 复用还把第二轮的反馈直接传给首轮的键值投影。统一读末层时，去掉这条反馈会让末层键、值投影的首轮梯度分别转过 40.4°、34.7°，查询、输出投影与前馈网络的对应转角都为零。[第 10–11 页的梯度分解](report/paths/)

**从两轮分工到分层设计。** 在同参数、同深度及分轮归一化的三个模型中，逐层回放的三个种子终评困惑度均最低。第 12–14 页追到单层，解释为什么值得把完整历史留给 C、D，并试给 A、B 分轮输出投影。[第 15–16 页的六组方案](report/#plan)尚待训练。上面的正式机制实验均取种子 9。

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
