# 阶段七：GRPO 执行反馈优化

## 状态

`planned`

## Reward

在完整 `algorithm_prompt_pool` 上固定 group size=`8`、temperature、top-p、KL 系数和训练 token。group size 8 用于降低 group-relative advantage 的方差。分别运行执行正确性 reward 与执行加格式/长度惩罚 reward。每条 rollout 保存 SQL、执行状态、reward 分项和最终 group reward。

## 结果

| 配置 | Spider TSA | `bird_dev` EX | 平均 reward | 正确 SQL 比例 | 状态 |
|---|---:|---:|---:|---:|---|
| `execution_only` | - | - | - | - | planned |
| `execution_plus_format` | - | - | - | - | planned |
