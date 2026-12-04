# 阶段五：DPO 偏好优化

## 状态

`planned`

## 范围

DPO 主实验使用 3B 模型（训练主线），7B 可选（需额外计算预算）。

## 数据生成

使用完整 `algorithm_prompt_pool`，每题生成 8 个候选。chosen 必须执行正确，rejected 优先使用可执行但结果错误的 hard negative。记录候选执行结果、错误类别、等价过滤和有效 pair yield。

主实验 beta=`0.1`。增加 beta=`0.05` 和 beta=`0.2` 的敏感性对照，保持 SFT checkpoint、偏好对、训练 token、更新步数和有效 global batch 完全一致。

## 对照

`3b_dpo` 和 `3b_continue_sft` 从同一 SFT checkpoint 开始，保持 prompt pool、训练 token、更新步数和有效 global batch 一致。

## 结果

| 单元 | beta | Spider TSA | `bird_dev` EX | `bird_holdout` EX | pair 数 | reward margin | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| SFT | - | - | - | - | - | - | planned |
| Continue-SFT | - | - | - | - | - | - | planned |
| DPO | 0.05 | - | - | - | - | - | planned |
| DPO | 0.1 | - | - | - | - | - | planned |
| DPO | 0.2 | - | - | - | - | - | planned |
