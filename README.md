# **LOOPED-AND-YOCO-TRANSFORMER**
```text
├── models/                  模型及训练代码
├── figures/                 三种模型架构图
├── experiments/             实验配置与结果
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
