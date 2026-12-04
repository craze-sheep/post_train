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

- 状态：`running`
- 协议：`docs/experiment_protocol.md`
- 阶段记录：`docs/experiments/phase_01_baseline.md`
- 目标产物：`outputs/spider_dev_full/{3b_base,3b_prompt_v2,7b_base,7b_prompt_v2}/`
- 正式条件：Spider Dev 1,034 条、FP16、batch size 1、greedy decoding、同一 evaluator

#### 2026-12-03：3b_base 推理完成

| 字段 | 内容 |
|---|---|
| 状态 | `推理完成，待 TSA 评测` |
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
| TSA | 待 evaluator 运行后填写 |

### 阶段二：Schema 表示消融

- 状态：`planned`
- 阶段记录：`docs/experiments/phase_02_schema_prompt.md`
- 目标产物：`outputs/schema_ablation/`

### 阶段三：QLoRA-SFT 和 Continue-SFT

- 状态：`planned`
- 阶段记录：`docs/experiments/phase_03_sft.md`
- 已有工程材料：`outputs/qlora_resume_test/`
- 正式条件：完整固定 `sft_train`，保存 adapter、optimizer、scheduler、RNG 和 trainer state

### 阶段四至九

| 阶段 | 状态 | 记录 |
|---|---|---|
| BIRD 跨数据集泛化 | `blocked`，`data/bird/` 未就位 | `docs/experiments/phase_04_bird.md` |
| DPO | `planned` | `docs/experiments/phase_05_dpo.md` |
| OPD | `planned` | `docs/experiments/phase_06_opd.md` |
| GRPO | `planned` | `docs/experiments/phase_07_grpo.md` |
| DDP/ZeRO/分布式评测 | `planned` | `docs/experiments/phase_08_distributed.md` |
| vLLM 部署与压测 | `planned` | `docs/experiments/phase_09_vllm.md` |

## 新增记录模板

复制 `docs/templates/experiment_record.md`，填写真实运行信息后追加到对应阶段文件，并在这里添加一行索引。
