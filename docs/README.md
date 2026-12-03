# 文档索引

根目录 [README.md](../README.md) 介绍仓库用途和阅读顺序。本目录按实验生命周期组织文档。

远程仓库：[github.com/craze-sheep/post_train](https://github.com/craze-sheep/post_train)

| 路径 | 说明 |
|---|---|
| `project_plan.md` | 实验总规划和阶段依赖 |
| `experiment_protocol.md` | 锁定数据、Prompt、指标、精度、硬件和统计规则 |
| `commands.md` | 各阶段命令入口和产物要求 |
| `experiment_log.md` | 按时间记录真实运行及产物 |
| `problem_discovery.md` | 记录问题现象、证据、根因验证和面试表达 |
| `results.md` | 正式结果汇总 |
| `interview_story.md` | 面试项目叙事 |
| `experiments/` | 各阶段独立记录 |
| `templates/` | 实验、问题和结果记录模板 |

## 阶段记录

| 文件 | 阶段 |
|---|---|
| `experiments/phase_01_baseline.md` | Spider 全量 2×2 基线 |
| `experiments/phase_02_schema_prompt.md` | Prompt 与 Schema 消融 |
| `experiments/phase_03_sft.md` | SFT 与 Continue-SFT |
| `experiments/phase_04_bird.md` | BIRD 泛化评测 |
| `experiments/phase_05_dpo.md` | DPO 偏好优化 |
| `experiments/phase_06_opd.md` | OPD 在线蒸馏 |
| `experiments/phase_07_grpo.md` | GRPO 执行反馈优化 |
| `experiments/phase_08_distributed.md` | DDP、ZeRO 与分布式任务 |
| `experiments/phase_09_vllm.md` | vLLM 推理部署 |

## 模板

| 文件 | 用途 |
|---|---|
| `templates/experiment_record.md` | 运行配置、产物和指标 |
| `templates/problem_record.md` | 现象、证据、根因验证和修复 |
| `templates/result_record.md` | 正式评测指标和来源 |

`experiment_log.md` 记录一次运行发生了什么，包括时间、配置、产物和状态。各 `experiments/phase_*.md` 记录对应阶段的固定条件和最终结论，运行完成后从日志提炼结论，避免同一运行在两处维护两份不同事实。

更新顺序固定为：先写实验日志，再写问题发现或结果汇总，最后更新面试叙事。计划中的内容不能直接写成结果。
