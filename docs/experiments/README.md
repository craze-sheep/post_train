# 阶段实验记录

`experiment_log.md` 记录“这次运行发生了什么”，包括时间、命令摘要、配置、原始产物、指标和异常。阶段文件记录“这个阶段最终得出了什么”，包括固定条件、阶段结果、结论和关联问题。运行完成后先更新日志，再把已确认事实提炼到对应阶段文件，避免两处各自维护一套运行事实。没有执行的阶段保留 `planned` 状态，完成正式实验后再补充指标。

| 文件 | 阶段 | 前置条件 |
|---|---|---|
| `phase_01_baseline.md` | Spider 3B/7B × Base/Prompt 全量基线 | 数据、模型、FP16 推理入口和 evaluator 锁定 |
| `phase_02_schema_prompt.md` | Schema 表示消融 | 阶段一预测和错误样本归档 |
| `phase_03_sft.md` | QLoRA-SFT 与 Continue-SFT | 数据划分和训练 Prompt 冻结 |
| `phase_04_bird.md` | BIRD 跨数据库泛化 | BIRD 版本和数据库划分冻结 |
| `phase_05_dpo.md` | DPO 偏好优化 | SFT checkpoint 和有效偏好数据 |
| `phase_06_opd.md` | OPD 在线策略蒸馏 | 学生、教师和 tokenizer 对齐 |
| `phase_07_grpo.md` | GRPO 执行反馈优化 | 安全执行器、reward 和 rollout 配置锁定 |
| `phase_08_distributed.md` | DDP、ZeRO 和分布式评测 | 单卡质量配置和双卡主机准备完成 |
| `phase_09_vllm.md` | vLLM 部署与压测 | 服务模型、Prompt 和请求集合冻结 |

共享评测规则见 `../experiment_protocol.md`。实验过程总览见 `../experiment_log.md`，正式汇总见 `../results.md`，问题分析见 `../problem_discovery.md`。
