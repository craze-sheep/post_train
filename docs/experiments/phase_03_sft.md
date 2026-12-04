# 阶段三：QLoRA-SFT 与 Continue-SFT

## 状态

`running`（3B SFT 完成并评测；7B SFT 完成并评测；3B Continue-SFT 完成并评测；7B Continue-SFT 完成并评测）

## 数据准备

- Prompt：`base`，与 `stage1_selected_3b_prompt` 一致。
- `sft_train_prompted.jsonl`：3,782 条，跳过 0 条，SHA-256 `536cabd3219e86e5c102a8bef3c03ae6a481854c8c50f4932052498612f684fc`。
- `algorithm_prompt_pool_prompted.jsonl`：945 条，跳过 0 条，SHA-256 `43d8a2649d553f915f6883065b480d0a2719f1c9771ca53c20f6e379904b950b`。
- 渲染 manifest：`/home/featurize/data/processed/sft_train_prompted_manifest.json`、`/home/featurize/data/processed/algorithm_prompt_pool_prompted_manifest.json`。
- 实测 token 分布（3B, max_length=1024）：p50 285 tokens，max 1024 tokens，43 样本被截断。

## 训练配置

### 3B SFT

- 基座：`Qwen/Qwen2.5-Coder-3B-Instruct`，`/home/featurize/models/models/Qwen--Qwen2.5-Coder-3B-Instruct/snapshots/master`
- 输出目录：`/home/featurize/data/outputs/sft/3b_sft/`
- 脚本：`trush/04_run_sft.sh`
- 评测脚本：`trush/05_eval_sft.sh`
- 超参（已优化用于速度）：
  - `--max-length 2048`：消除几乎所有样本截断
  - `--per-device-train-batch-size 4 --gradient-accumulation-steps 2`：有效 batch size = 8
  - `--lora-r 64 --lora-alpha 128`：增大 LoRA 容量
  - `--lora-dropout 0.05`
  - `--learning-rate 1e-4 --lr-scheduler-type cosine --warmup-ratio 0.03`
  - `--num-train-epochs 1.0`
  - `--gradient-checkpointing`：内存安全
  - `--precision bf16 --optim paged_adamw_8bit`
  - 目标模块：全部 7 个（q/k/v/o_proj, gate/up/down_proj）

### 7B SFT

- 基座：`Qwen/Qwen2.5-Coder-7B-Instruct`，`/home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master`
- 输出目录：`/home/featurize/data/outputs/sft/7b_sft/`
- 脚本：`trush/04b_run_sft_7b.sh`
- 评测脚本：`trush/05b_eval_sft_7b.sh`
- 超参（相对保守，限于 24GB GPU）：
  - `--max-length 1536`：平衡覆盖率与显存
  - `--per-device-train-batch-size 4 --gradient-accumulation-steps 2`：有效 batch size = 8
  - `--lora-r 32 --lora-alpha 64`：中等 LoRA 容量
  - `--lora-dropout 0.05`
  - `--learning-rate 1e-4 --lr-scheduler-type cosine --warmup-ratio 0.03`
  - `--num-train-epochs 1.0`
  - `--gradient-checkpointing`
  - `--precision bf16 --optim paged_adamw_8bit`
  - 目标模块：全部 7 个（q/k/v/o_proj, gate/up/down_proj）

## 对照

Continue-SFT 从同一 SFT checkpoint 开始，使用同一 `algorithm_prompt_pool`、训练 token、更新步数和学习率预算，作为 DPO 的额外训练量控制。3B 和 7B 分别生成独立 Continue-SFT checkpoint。

## 结果

| 单元 | 模型 | Spider TSA | `bird_dev` EX | 训练 token | GPU 时长 | 状态 |
|---|---|---:|---:|---:|---:|---|
| SFT | 3B | 0.772 EX / 0.697 EM | 0.2441 | 1,265,165 | 27.7 min | completed |
| Continue-SFT | 3B | 0.746 EX / 0.674 EM | 0.2373 | 319,122 | ~7.2 min | completed |
| SFT | 7B | 0.810 EX / 0.742 EM | 0.2990 | ~1,078,470 | ~21 min | completed |
| Continue-SFT | 7B | 0.791 EX / 0.723 EM | 0.2990 | 325,877 | ~5.4 min | completed |

已有 checkpoint 恢复验证见 `outputs/qlora_resume_test/`，它只证明训练状态可恢复，不替代正式 SFT 结果。
