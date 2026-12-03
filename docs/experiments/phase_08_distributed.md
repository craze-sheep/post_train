# 阶段八：DDP、DeepSpeed 与分布式评测

## 状态

`planned`

## 硬件

同机同型号双卡 RTX 4090。正式对照采用 1 卡与 2 卡，固定有效 global batch、训练 token、sequence length、optimizer、学习率和 seed。

## 结果

| 后端 | GPU 数 | tokens/s | 通信占比 | 峰值显存/卡 | 恢复状态 | Spider TSA | 状态 |
|---|---:|---:|---:|---:|---|---:|---|
| DDP | 1 | - | - | - | - | - | planned |
| DDP | 2 | - | - | - | - | - | planned |
| ZeRO-2 | 2 | - | - | - | - | - | planned |

分布式评测和 rollout 分片需要保留每个 rank 的 JSONL、合并清单、去重检查和基础设施错误记录。
