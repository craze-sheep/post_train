# 实验日志

这里按时间记录真实运行。每条记录都要关联配置、原始产物和问题发现编号。没有运行的阶段保留标题和 `planned` 状态，不填写虚构指标。

## 状态定义

- `planned`：已规划，尚未运行。
- `running`：正在运行，暂不引用结果。
- `incomplete`：运行中断或输出校验失败，产物不能作为结果。
- `blocked`：有明确技术阻塞，保留日志和下一步。
- `completed`：运行完成，产物和指标齐全。
- `formal`：满足实验协议，可以进入 `docs/results.md`。

## 运行记录

### 2026-12-03：本地验证材料整理

| 字段 | 内容 |
|---|---|
| 状态 | `completed`，不是正式质量结果 |
| 设备 | RTX 4060 Laptop 8GB |
| 任务 | Spider 前 50 条 Base/Prompt v2，SQL 沙箱测试，QLoRA checkpoint 恢复 |
| 产物 | `outputs/dev_fast/`、`outputs/qlora_resume_test/` |
| 发现 | Prompt v2 在 50 条样本上 TSA 低于 Base，样本高度集中；沙箱与官方 evaluator 分离；训练恢复可用但未验证 SQL 质量 |
| 关联问题 | P-001、P-005、P-007 |
| 是否进入正式结果 | 否 |

已有验证材料中的指标：

- Base 50 条 TSA：`0.580`。
- Prompt v2 50 条 TSA：`0.500`。
- SQL 沙箱测试：`185 passed`。
- QLoRA 恢复运行：global step 从 10 继续到 20，峰值显存约 `3.24 GiB`。

这些数字只用于说明流程和问题，不代表完整 Spider Dev、完整训练集或正式 Prompt 结论。

### 曾被命名为全量的 Base 预测文件

| 字段 | 内容 |
|---|---|
| 状态 | `incomplete`，文件名与实际行数不一致 |
| 产物 | `outputs/dev_full/base/base_0_1034.*`、`outputs/dev_full_user/base/base_0_1034.*` |
| 范围 | 文件名声称 Spider Dev 1,034 条，实际分别为 34 行和 39 行 |
| 当前缺少 | 完整性、历史运行配置、manifest 和官方 evaluator 结果；`dev_full_user` 的 `.pred.sql` 为空 |
| 是否进入正式结果 | 否，两个目录保留为原始证据，不合并、不删除，待历史配置确认 |
| 关联问题 | P-008、P-009 |

### 阶段一：全量 3B/7B × Base/Prompt v2

- 状态：`completed`
- 协议：`docs/experiment_protocol.md`
- 阶段记录：`docs/experiments/phase_01_baseline.md`
- 目标产物：`outputs/spider_dev_full/{3b_base,3b_prompt_v2,7b_base,7b_prompt_v2}/`
- 正式条件：Spider Dev 1,034 条、FP16、batch size 1、greedy decoding、同一 evaluator

#### 2026-12-03：3b_base 推理完成

| 字段 | 内容 |
|---|---|
| 状态 | `推理和执行准确率评测完成` |
| 设备 | RTX 4090 24GB |
| 模型 | `Qwen/Qwen2.5-Coder-3B-Instruct`（ModelScope，本地 `snapshots/master`） |
| Prompt | `base` |
| dtype | FP16 |
| 数据 | Spider Dev 全量 1,034 条 |
| 代码 commit | `295d8978e68e331f0c569a7ac2a717e1f4131eb1` |
| 开始/结束 | 23:13:37 → 23:29:31 UTC，约 16 分钟 |
| 产物 | `/home/featurize/data/outputs/spider_dev_full/3b_base/` |
| SQL 提取 | ok 1034/1034，无 invalid/no_sql |
| 截断 | 0 条 |
| 错误 | 0 条 |
| index checksum | `56876141ff3a5d19e1c204b74ff6bb659cfa18bbd5eb0e6d63272c278203c4f7` |
| 官方 evaluator 执行准确率 | 全部 0.679；Easy 0.839，Medium 0.709，Hard 0.575，Extra 0.470 |
| Exact Match | 全部 0.328 |

#### 2026-12-04：阶段一四组全量评测完成

| 字段 | 内容 |
|---|---|
| 状态 | 四组推理和 evaluator 运行完成，阶段一完成 |
| 设备 | RTX 4090，单卡 |
| 数据 | Spider Dev 全量 1,034 条；四组 manifest 的 index checksum 相同 |
| evaluator | 官方 Test Suite evaluator，`--etype exec` |
| 命令 | `bash trush/commands_phase01.sh tsa 3b_base base`；`bash trush/commands_phase01.sh tsa 3b_prompt_v2 prompt_v2`；`bash trush/commands_phase01.sh tsa 7b_base base`；`bash trush/commands_phase01.sh tsa 7b_prompt_v2 prompt_v2` |
| `3b_base` | Execution Acc 0.679；Exact Match 0.328；Easy/Medium/Hard/Extra 为 0.839/0.709/0.575/0.470 |
| `3b_prompt_v2` | Execution Acc 0.673；Exact Match 0.332；Easy/Medium/Hard/Extra 为 0.831/0.702/0.592/0.446 |
| `7b_base` | Execution Acc 0.802；Exact Match 0.441；Easy/Medium/Hard/Extra 为 0.919/0.827/0.782/0.578 |
| `7b_prompt_v2` | Execution Acc 0.805；Exact Match 0.486；Easy/Medium/Hard/Extra 为 0.923/0.827/0.759/0.614 |
| 预测产物 | `/home/featurize/data/outputs/spider_dev_full/{3b_base,3b_prompt_v2,7b_base,7b_prompt_v2}/`，四组 manifest 均为 `status=complete` 且完成 1,034 条 |
| evaluator 输出 | 四个单元目录下的 `tsa_eval.log` |
| Prompt 决策 | 3B Base 高于 Prompt v2 0.006，冻结 `stage1_selected_3b_prompt=base` |

#### 2026-12-04：SFT Prompt 渲染

| 字段 | 内容 |
|---|---|
| 状态 | `completed`，两个数据集均全量渲染，跳过 0 条 |
| Prompt 版本 | `base`，根据阶段一 3B Execution Acc 选择 |
| 命令 | `PROMPT_VERSION=base bash trush/03b_render_sft_prompts.sh` |
| `sft_train` | 3,782/3,782 行；`/home/featurize/data/processed/sft_train_prompted.jsonl`；SHA-256 `536cabd3219e86e5c102a8bef3c03ae6a481854c8c50f4932052498612f684fc` |
| `algorithm_prompt_pool` | 945/945 行；`/home/featurize/data/processed/algorithm_prompt_pool_prompted.jsonl`；SHA-256 `43d8a2649d553f915f6883065b480d0a2719f1c9771ca53c20f6e379904b950b` |
| manifest | `/home/featurize/data/processed/sft_train_prompted_manifest.json`、`/home/featurize/data/processed/algorithm_prompt_pool_prompted_manifest.json` |

### 阶段二：Schema 表示消融

- 状态：`planned`
- 阶段记录：`docs/experiments/phase_02_schema_prompt.md`
- 目标产物：`outputs/schema_ablation/`

### 阶段三：QLoRA-SFT 和 Continue-SFT

- 状态：`completed`（3B SFT 完成并评测；7B SFT 完成并评测；3B Continue-SFT 完成并评测；7B Continue-SFT 完成并评测）
- 阶段记录：`docs/experiments/phase_03_sft.md`
- 训练脚本：`trush/04_run_sft.sh`（3B）、`trush/04b_run_sft_7b.sh`（7B）
- 评测脚本：`trush/05_eval_sft.sh`（3B）、`trush/05b_eval_sft_7b.sh`（7B）
- 已有工程材料：`outputs/qlora_resume_test/`
- 正式条件：完整固定 `sft_train`，保存 adapter、optimizer、scheduler、RNG 和 trainer state
- 配置优化：3B max_length=2048/batch=4/grad_accum=2/r=64/alpha=128；7B max_length=1536/batch=2/grad_accum=4/r=32/alpha=64

#### 2026-12-04：3B SFT 完成与评测

| 字段 | 内容 |
|---|---|
| 状态 | `completed` |
| 设备 | RTX 4090 24GB |
| 模型 | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| 脚本 | `trush/04_run_sft.sh` |
| 评测脚本 | `trush/05_eval_sft.sh` |
| Prompt | `base`（`stage1_selected_3b_prompt`） |
| 数据 | `sft_train_prompted.jsonl`，3,782 条 |
| 实际执行参数 | max_length=1024, batch=1, grad_accum=8, r=16, alpha=32（训练启动时使用旧脚本参数） |
| 计划配置 | max_length=2048, batch=4, grad_accum=2, r=64, alpha=128（已更新至 `04_run_sft.sh`，下次重训生效） |
| token 分布 | p50 285 tokens, max 1024 tokens, 43 样本截断（来自 `dataset_stats.json`） |
| global step | 473，epoch 1.0 |
| 训练时长 | 27.7 分钟 |
| train_loss | 0.1706 |
| mean_token_accuracy | 0.9522 |
| 训练 token 数 | 1,265,165 |
| 峰值显存 | 3.25 GiB allocated |
| checkpoints | checkpoint-400, checkpoint-450, checkpoint-473（最终） |
| 训练产物 | `/home/featurize/data/outputs/sft/3b_sft/` |
| 评测产物 | `/home/featurize/data/outputs/sft/3b_sft_eval/` |
| Spider TSA | Execution Acc 0.772（Easy 0.915 / Medium 0.796 / Hard 0.718 / Extra 0.548） |
| Spider TSA | Exact Match 0.697（Easy 0.891 / Medium 0.717 / Hard 0.569 / Extra 0.488） |
| 基线对比 | 3B Base 0.679 → SFT 0.772，提升 +9.3 pp |
| 关键修复 | 推理/评测脚本 Python 解释器从裸 `python` 改为 `.venv/bin/python` |
| 注意 | 本次运行使用旧参数（r=16）；评测结果仍代表实际 SFT checkpoint，可用于对照 |

#### 2026-12-04：7B SFT 完成与评测

| 字段 | 内容 |
|---|---|
| 状态 | `completed` |
| 设备 | RTX 4090 24GB |
| 模型 | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| 脚本 | `trush/04b_run_sft_7b.sh` |
| 评测脚本 | `trush/05b_eval_sft_7b.sh` |
| Prompt | `base`（`stage1_selected_7b_prompt`） |
| 数据 | `sft_train_prompted.jsonl`，3,782 条 |
| 实际执行参数 | max_length=1536, batch=4, grad_accum=2, r=32, alpha=64, dropout=0.05 |
| token 分布 | p50 285 tokens, max 1536 tokens, 28 样本截断（schema-truncated） |
| trainable params | 80.74M in 392 tensors |
| global step | 473，epoch 1.0 |
| 训练时长 | ~21 分钟（07:07:05 → 07:28:43 UTC） |
| final train_loss | ~0.084（step 470: 0.0844） |
| 训练 token 数 | 计算值约 1,078,470（3782 × 285） |
| 峰值显存 | 13.27 GiB allocated / 14.42 GiB reserved |
| checkpoints | checkpoint-400, checkpoint-450, checkpoint-473（最终） |
| adapter 大小 | 155M adapter_model.safetensors |
| 训练产物 | `/home/featurize/data/outputs/sft/7b_sft/` |
| 评测产物 | `/home/featurize/data/outputs/sft/7b_sft_eval/` |
| Spider TSA | Execution Acc 0.810（Easy 0.931 / Medium 0.850 / Hard 0.724 / Extra 0.614） |
| Spider TSA | Exact Match 0.742（Easy 0.891 / Medium 0.796 / Hard 0.609 / Extra 0.512） |
| 基线对比 | 7B Base EX 0.802 / EM 0.441 → SFT EX 0.810 / EM 0.742，EX +0.8 pp，EM +30.1 pp |
| vs 3B SFT | 3B SFT EX 0.772 / EM 0.697 → 7B SFT EX 0.810 / EM 0.742，EX +3.8 pp，EM +4.5 pp |
| 关键修复 | Python 解释器路径（同 3B）、批次优化（2×4→4×2，提速约 25%） |
| 注意 | EM 提升显著（+30.1 pp），表明 SFT 大幅提升了 SQL 格式和语法精确度 |

#### 2026-12-04：3B Continue-SFT 完成与评测

| 字段 | 内容 |
|---|---|
| 状态 | `completed` |
| 设备 | RTX 4090 24GB |
| 模型 | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| 初始化 | `/home/featurize/data/outputs/sft/3b_sft` adapter via `--init-from-adapter` |
| 脚本 | `trush/04c_run_continue_sft_3b.sh` |
| 评测脚本 | `trush/05c_eval_continue_sft_3b.sh` |
| Prompt | `base`（继承自 SFT checkpoint） |
| 数据 | `algorithm_prompt_pool_prompted.jsonl`，945 条 |
| 实际执行参数 | max_length=1024, batch=1, grad_accum=8, r=16, alpha=32, dropout=0.05 |
| token 分布 | p50 277 tokens, max 1024 tokens, 16 样本截断（schema-truncated） |
| trainable params | 继承自 3B SFT |
| global step | 119，epoch 1.0 |
| 训练时长 | ~7.2 分钟（431.5s） |
| final train_loss | 0.1419 |
| 训练 token 数 | 319,122 |
| 峰值显存 | 3.25 GiB allocated / 3.33 GiB reserved |
| checkpoints | checkpoint-100, checkpoint-119（最终） |
| 训练产物 | `/home/featurize/data/outputs/sft/3b_continue_sft/` |
| 评测产物 | `/home/featurize/data/outputs/sft/3b_continue_sft_eval/` |
| Spider TSA | Execution Acc 0.746（Easy 0.887 / Medium 0.783 / Hard 0.655 / Extra 0.530） |
| Spider TSA | Exact Match 0.674（Easy 0.843 / Medium 0.722 / Hard 0.511 / Extra 0.464） |
| vs 3B SFT | 3B SFT EX 0.772 / EM 0.697 → Continue-SFT EX 0.746 / EM 0.674，轻微回退（-2.6 pp EX / -2.3 pp EM） |
| 目的 | 作为 DPO 的 token-matched 控制，Continue-SFT 在较小数据集上训练，轻微回退属预期 |

#### 2026-12-04：7B Continue-SFT 完成与评测

| 字段 | 内容 |
|---|---|
| 状态 | `completed` |
| 设备 | RTX 4090 24GB |
| 模型 | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| 初始化 | `/home/featurize/data/outputs/sft/7b_sft` adapter via `--init-from-adapter` |
| 脚本 | `trush/04d_run_continue_sft_7b.sh` |
| 评测脚本 | `trush/05d_eval_continue_sft_7b.sh` |
| Prompt | `base`（继承自 SFT checkpoint） |
| 数据 | `algorithm_prompt_pool_prompted.jsonl`，945 条 |
| 实际执行参数 | max_length=1536, batch=4, grad_accum=2, r=32, alpha=64, dropout=0.05 |
| token 分布 | p50 277 tokens, max 1536 tokens, 13 样本截断（schema-truncated） |
| trainable params | 80.74M in 392 tensors（继承自 7B SFT） |
| global step | 119，epoch 1.0 |
| 训练时长 | ~5.4 分钟（323s） |
| final train_loss | 0.087 |
| 训练 token 数 | 325,877 |
| 峰值显存 | 13.27 GiB allocated / 13.97 GiB reserved |
| checkpoints | checkpoint-100, checkpoint-119（最终） |
| adapter 大小 | 155M adapter_model.safetensors |
| 训练产物 | `/home/featurize/data/outputs/sft/7b_continue_sft/` |
| 评测产物 | `/home/featurize/data/outputs/sft/7b_continue_sft_eval/` |
| Spider TSA | Execution Acc 0.791（Easy 0.931 / Medium 0.839 / Hard 0.678 / Extra 0.572） |
| Spider TSA | Exact Match 0.723（Easy 0.895 / Medium 0.789 / Hard 0.575 / Extra 0.446） |
| vs 7B SFT | 7B SFT EX 0.810 / EM 0.742 → Continue-SFT EX 0.791 / EM 0.723，轻微回退（-1.9 pp EX / -1.9 pp EM） |
| 目的 | 作为 DPO 的 token-matched 控制，Continue-SFT 在较小数据集上训练，轻微回退属预期 |

### 阶段四至九

| 阶段 | 状态 | 记录 |
|---|---|---|
| BIRD 跨数据集泛化 | `completed` | `docs/experiments/phase_04_bird.md` |
| DPO | `completed` | `docs/experiments/phase_05_dpo.md` |
| OPD | `planned` | `docs/experiments/phase_06_opd.md` |
| GRPO | `planned` | `docs/experiments/phase_07_grpo.md` |
| DDP/ZeRO/分布式评测 | `planned` | `docs/experiments/phase_08_distributed.md` |
| vLLM 部署与压测 | `planned` | `docs/experiments/phase_09_vllm.md` |

#### 2026-12-04：阶段四 BIRD 跨数据集泛化完成

| 字段 | 内容 |
|---|---|
| 状态 | `completed` |
| 设备 | RTX 4090 24GB |
| 数据 | BIRD dev 2024-06-27；bird_dev 1,020 条 / 7 DB；bird_holdout 514 条 / 4 DB |
| 评测脚本 | `trush/06_eval_bird.sh`；`scripts/run_bird_baseline.py`；`scripts/eval_bird.py` |
| 评测方法 | Execution Accuracy，subprocess 超时 30s，gold 缓存复用 |
| `3b_base` | bird_dev 0.2480；bird_holdout 0.1070 |
| `7b_base` | bird_dev 0.2990；bird_holdout 0.1809 |
| `3b_sft` | bird_dev 0.2441；bird_holdout 0.1323 |
| `7b_sft` | bird_dev 0.2990；bird_holdout 0.1459 |
| `3b_continue_sft` | bird_dev 0.2373；bird_holdout 0.1167 |
| `7b_continue_sft` | bird_dev 0.2990；bird_holdout 0.1440 |
| 关键工程问题 | BIRD primary_keys 复合主键扁平化；SIGALRM 无法中断 SQLite C 扩展（改为 subprocess）；`ls` 在 `set -euo pipefail` 下无匹配时传播非零退出 |
| 产物 | `/home/featurize/data/outputs/bird/{model_tag}/` |
| gold 缓存 | `/home/featurize/data/bird/gold_cache_bird_dev.json`（1,017 条） |

#### 2026-12-04：阶段五 3B DPO 训练与评测完成

| 字段 | 内容 |
|---|---|
| 状态 | `completed`（beta=0.1 主实验） |
| 设备 | RTX 4090 24GB |
| 初始模型 | `outputs/sft/3b_sft/merged` |
| 偏好数据 | 945 题 × 8 候选（temperature 0.8）；执行过滤后 796 对（hard negative 194 / 非可执行 602） |
| 训练配置 | QLoRA 4-bit nf4 + LoRA r=16/α=32；beta=0.1；lr 5e-5；1 epoch；effective batch 8 |
| 训练时长 | 8.9 min（99 steps） |
| 峰值显存 | 3.89 GiB |
| train loss | 平均 0.233（ln2 起始 → 收敛区间 0.1–0.4） |
| reward margin | 最终 ~5–6（step 99: 4.84） |
| Spider TSA | Execution Acc **0.778**（3B SFT 0.772，+0.6 pp） |
| bird_dev EX | **0.2059**（3B SFT 0.2441，**-3.8 pp**） |
| 主要发现 | DPO 提升分布内（Spider）但损害跨数据集泛化（BIRD），偏好信号来自 Spider 数据库导致域外退化 |
| 产物 | `outputs/dpo/3b_dpo_beta0.1/{checkpoint-final,merged}`；`outputs/dpo/3b_dpo_beta0.1_eval/` |
| 待续 | beta 0.05/0.2 敏感性对照 |

#### 2026-12-04：四个训练模型上传 HuggingFace Hub

| 字段 | 内容 |
|---|---|
| 账号 | `craze-sheep` |
| 3B SFT | https://huggingface.co/craze-sheep/Qwen2.5-Coder-3B-Spider-SFT |
| 7B SFT | https://huggingface.co/craze-sheep/Qwen2.5-Coder-7B-Spider-SFT |
| 3B Continue-SFT | https://huggingface.co/craze-sheep/Qwen2.5-Coder-3B-Spider-Continue-SFT |
| 7B Continue-SFT | https://huggingface.co/craze-sheep/Qwen2.5-Coder-7B-Spider-Continue-SFT |

## 新增记录模板

复制 `docs/templates/experiment_record.md`，填写真实运行信息后追加到对应阶段文件，并在这里添加一行索引。
