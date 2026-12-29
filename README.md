# **LOOPED-AND-YOCO-TRANSFORMER**

[浏览器在线演示](https://david-yang-2008.github.io/looped-and-YOCO-transformer/)

模型在浏览器中使用访问者自己的 CPU 运行，首次使用需要下载模型。

**[第 9 题前两问修订稿（PDF）](report/q9.pdf)** · [LaTeX 源码](report/q9.tex) · [结果复算与补测说明](report/) · [早期通道与逐词实验](report/pilot/)

任务一比较六种循环或共享方案。任务二以 22 组 TinyStories 训练为基础。在相同的四套主权重规模、八次调用和分轮归一化下，逐层回放比重算少存一半 KV，三个种子的终评困惑度低 0.86%–1.07%。

**参数共享和 KV 复用分别改变了什么？** [训练时的梯度路径](report/paths/)显示，复用会把第二轮的误差直接传给首轮写入键值的参数。[逐故事遮挡](report/stage/)显示，种子 9 下遮后四次比遮前四次多出的平均损失，从独立八层的 0.109 降到循环重算的 0.001，复用后回到约 0.040 nat/目标。[另行训练的早期模型](report/early/)也出现相同的相对次序，但前后差的正负会变。正式模型的跨种子遮挡仍待补测。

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
