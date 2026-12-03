# 阶段三：QLoRA-SFT 与 Continue-SFT

## 状态

`planned`

## 正式训练

- 初始化：3B Base。
- Prompt：阶段一选择并冻结的 `stage1_selected_3b_prompt`。
- 数据：完整固定 `sft_train`。
- 方法：LoRA/QLoRA，配置和训练 token 写入 manifest。
- 产物：adapter、tokenizer、optimizer、scheduler、RNG state、trainer state。

## 对照

Continue-SFT 从同一 SFT checkpoint 开始，使用同一 `algorithm_prompt_pool`、训练 token、更新步数和学习率预算，作为 DPO 的额外训练量控制。

## 结果

| 单元 | Spider TSA | `bird_dev` EX | 训练 token | GPU 时长 | 状态 |
|---|---:|---:|---:|---:|---|
| SFT | - | - | - | - | planned |
| Continue-SFT | - | - | - | - | planned |

已有 checkpoint 恢复验证见 `outputs/qlora_resume_test/`，它只证明训练状态可恢复，不替代正式 SFT 结果。
