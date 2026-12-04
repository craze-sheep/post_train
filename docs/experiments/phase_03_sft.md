# 阶段三：QLoRA-SFT 与 Continue-SFT

## 状态

`planned`（正式训练尚未开始；阶段一 Prompt 已冻结为 `base`，两个 SFT 数据集已完成渲染）

## 数据准备

- Prompt：`base`，与 `stage1_selected_3b_prompt` 一致。
- `sft_train_prompted.jsonl`：3,782 条，跳过 0 条，SHA-256 `536cabd3219e86e5c102a8bef3c03ae6a481854c8c50f4932052498612f684fc`。
- `algorithm_prompt_pool_prompted.jsonl`：945 条，跳过 0 条，SHA-256 `43d8a2649d553f915f6883065b480d0a2719f1c9771ca53c20f6e379904b950b`。
- 渲染 manifest：`/home/featurize/data/processed/sft_train_prompted_manifest.json`、`/home/featurize/data/processed/algorithm_prompt_pool_prompted_manifest.json`。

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
