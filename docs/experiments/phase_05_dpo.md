# 阶段五：DPO 偏好优化

## 状态

`completed`（beta=0.1 主实验）

## 范围

DPO 主实验使用 3B 模型（训练主线）。从 3B SFT merged checkpoint 出发，用 Spider algorithm_prompt_pool（945 题）生成偏好对，训练一轮。

## 实验配置

| 参数 | 值 |
|---|---|
| 初始模型 | `outputs/sft/3b_sft/merged` |
| 偏好数据 | `algorithm_prompt_pool_prompted.jsonl`（945 题） |
| 候选生成 | `num_return_sequences=8`，temperature=0.8，top_p=0.95 |
| chosen 条件 | 执行结果 == gold（subprocess timeout 10s） |
| rejected 优先 | 可执行但结果错（hard negative），其次取非可执行 |
| pair yield | 796 / 945（84.2%）；no_correct 142（15%），no_rejected 6（<1%） |
| pair 类型 | hard_negative 194（24%），non_executable 602（76%） |
| beta | 0.1 |
| lr | 5e-5 |
| epoch | 1 |
| batch_size | 1，grad_accum 8，effective batch 8 |
| LoRA | r=16，alpha=32，target 全部 attn+MLP projection |
| 精度 | QLoRA 4-bit（nf4），training bf16 |
| 训练时长 | 8.9 min（99 steps） |
| 峰值 VRAM | 3.89 GiB |

## 训练曲线摘要

| step | loss | margin |
|---:|---:|---:|
| 1 | 0.693 | 0.000 |
| 5 | 0.598 | 0.206 |
| 10 | 0.479 | 0.655 |
| 20 | 0.277 | 3.800 |
| 50 | 0.313 | 3.694 |
| 99 | 0.490 | 4.841 |
| **平均** | **0.233** | **~5–6** |

Loss 从 ln2≈0.693 下降，margin 收敛到 4–8 区间，波动较大（batch_size=1 随机性）。整体学习信号健康，模型明确学会区分 chosen/rejected。

## 评测结果

| 指标 | 3B SFT（起点） | 3B DPO β=0.1 | 变化 |
|---|---:|---:|---:|
| Spider TSA EX | 0.772 | **0.778** | +0.006 |
| `bird_dev` EX | 0.2441 | **0.2059** | -0.038 |
| `bird_dev` prediction errors | — | 328/1020 | — |

**主要发现：**
- Spider（分布内）微升 +0.6 个点，说明 DPO 确实在学习正确 SQL 的偏好方向。
- BIRD（跨数据集）下降 3.8 个点，呈典型"过拟合分布内偏好"现象。偏好对全部来自 Spider 数据库，BIRD 的 schema 和问题风格有差异，DPO 对域外泛化有负面影响。
- BIRD prediction errors 328（32%）高于 3B SFT 时期，支持"模型在 DPO 后输出格式/语法在 BIRD 场景退化"的解释。

## 文件路径

| 产物 | 路径 |
|---|---|
| rollouts | `outputs/dpo/rollouts_merged_n8_t0.8.jsonl` |
| DPO pairs | `processed/dpo_pairs.jsonl`（796 条） |
| LoRA adapter | `outputs/dpo/3b_dpo_beta0.1/checkpoint-final/` |
| merged model | `outputs/dpo/3b_dpo_beta0.1/merged/` |
| train summary | `outputs/dpo/3b_dpo_beta0.1/checkpoint-final/train_summary.json` |
| Spider pred | `outputs/dpo/3b_dpo_beta0.1_eval/prompt_v2_0_1034.pred.sql` |
| Spider TSA log | `outputs/dpo/3b_dpo_beta0.1_eval/tsa_eval.log` |
| BIRD pred | `outputs/dpo/3b_dpo_beta0.1_eval/bird_dev_base_0_1020.pred.sql` |
| BIRD EX log | `outputs/dpo/3b_dpo_beta0.1_eval/bird_dev_eval.log` |

## 工程问题记录

1. **TRL API 兼容**：当前 TRL 版本不支持 `max_prompt_length`、`label_pad_token_id`，从 `DPOConfig` 移除。
2. **fp16/bf16 冲突**：`prepare_model_for_kbit_training` 将 norm 层升为 bf16，fp16 AMP scaler 无法处理，改用 bf16 训练。
3. **prompt 版本**：`run_bird_baseline.py` 仅支持 `base`/`prompt_v2`，评测脚本使用 `prompt_v2`（Spider）和默认 `base`（BIRD）。

## 待续

- beta 敏感性对照（0.05、0.2）：看 margin 收敛和 BIRD 退化是否随 beta 变化
- 若 BIRD 退化持续，可考虑在 rollout 中混入 BIRD 数据或加 KL 约束
