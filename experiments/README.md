# 实验结果

| 实验 | 数据入口 | 比较范围 |
|---|---|---|
| [5,000 步 KV 复用实验](kv_reuse_5000/) | [22 组终评](kv_reuse_5000/runs.csv) · [字段说明](kv_reuse_5000/DATA.md) · [复核脚本](kv_reuse_5000/verify.py) | 三种子消融、训练稳定性、机制探针、单卡测速和窗口位置 |
| [1,000 步初步实验](comparison.csv) | [训练损失](training_loss.csv) · [验证困惑度](validation_ppl.csv) | Standard、Loop、YOCO 三组模型 |
| [CPU 评估](cpu_eval/) | [测试说明](cpu_eval/README.md) · [延时汇总](cpu_eval/timing_summary.csv) | CPU 上的推理与逐层分析 |

跨实验的训练预算、评估样本或计时设备不同。比较模型时请使用同一组实验中的指标。
