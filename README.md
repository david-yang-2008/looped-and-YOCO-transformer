# **LOOPED-AND-YOCO-TRANSFORMER**

our team project :  https://david-yang-2008.github.io/looped-and-YOCO-transformer/

模型在浏览器中使用访问者自己的 CPU 运行，首次使用需要下载模型。

**[5,000 步实验数据与复核](experiments/kv_reuse_5000/)** · [22 组终评总表](experiments/kv_reuse_5000/runs.csv) · [三种子对比](experiments/kv_reuse_5000/summary/train_paired.csv) · [GPU 测速](experiments/kv_reuse_5000/benchmark/benchmarks.csv)

**[KV 补充报告（9 页）](experiments/kv_supplement/artifacts/补充报告.pdf)** · [训练、探针与报告源码](experiments/kv_supplement/) · [FFN 门控检验与逐故事数据](experiments/ffn_gate/)

```text
├── models/                  模型及训练代码
├── figures/                 三种模型架构图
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
├── report/                  最终报告
└── README.md                项目介绍
```


主线：在相同计算深度和训练 Token预算下，循环参数共享与跨层 KV共享如何影响Transformer 对远距离上下文的利用能
力、信息传递机制及生成重复性?


在有限的参数量与 KV Cache 预算下，稠密知识蒸馏能否缓解跨循环 KV 共享带来的表达能力限制，并使更深的循环计算得到有效利用？

进一步还可以研究：
- 强教师是否比自训教师更适合循环模型？
- 蒸馏能否缓解多轮循环中的梯度冲突？
- 蒸馏能否提高第三轮循环的信息利用率？
- 最后一层独立自注意力能否弥补固定 KV 表征的局限？
