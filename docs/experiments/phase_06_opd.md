# 阶段六：OPD 在线策略蒸馏

## 状态

`planned`

## 资源

推荐使用同机双卡 RTX 4090。一卡运行 7B FP16 teacher，另一卡运行 3B student。记录 tokenizer、chat template、special token、token ID 对齐和权重同步。

## 正式流程

学生在完整 `algorithm_prompt_pool` 上生成当前策略 rollout，教师对学生实际生成的 token 前缀提供 token-level 分布，只在 completion token 上计算 masked KL 或等价蒸馏损失。

## 结果

| 单元 | Spider TSA | `bird_dev` EX | KL | rollout 时间 | GPU 配置 | 状态 |
|---|---:|---:|---:|---:|---|---|
| SFT | - | - | - | - | - | planned |
| OPD | - | - | - | - | 2×4090 | planned |
