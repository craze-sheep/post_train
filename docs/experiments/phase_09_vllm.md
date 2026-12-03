# 阶段九：vLLM 部署与压测

## 状态

`planned`

## 单卡与双副本

当前模型规模优先使用 TP=1 的单卡服务。双卡实验启动两个单卡副本，比较并发吞吐。Transformers 与 vLLM 必须使用同一模型、Prompt、tokenizer、采样配置和 SQL 后处理。

## 结果

| 服务 | GPU 配置 | 并发 | requests/s | TTFT | TPOT | p95 latency | TSA | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Transformers | 1×4090 | 1/4/16/32 | - | - | - | - | - | planned |
| vLLM | 1×4090 | 1/4/16/32 | - | - | - | - | - | planned |
| vLLM 双副本 | 2×4090 | 1/4/16/32 | - | - | - | - | - | planned |
