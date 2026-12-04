# Text-to-SQL 大模型优化实验

这个仓库记录一个面向 Text-to-SQL 的大模型优化项目。项目从 Spider 和 BIRD 的数据处理开始，依次覆盖 Prompt 基线、Schema 表示、QLoRA-SFT、DPO、OPD、GRPO、分布式训练和 vLLM 部署。

项目的核心记录聚焦于从实验现象定位问题、设计验证实验、保存证据并形成可复述结论。面试中只使用已经有原始产物、配置和指标支持的结论。

远程仓库：[github.com/craze-sheep/post_train](https://github.com/craze-sheep/post_train)

```bash
git remote add origin git@github.com:craze-sheep/post_train.git
```

## 先看什么

建议按下面顺序阅读：

1. [项目规划](docs/project_plan.md) 了解完整实验主线、阶段依赖和租卡安排。
2. [实验协议](docs/experiment_protocol.md) 了解固定的数据划分、Prompt、指标、精度和对照规则。
3. [命令入口](docs/commands.md) 查找每个阶段的高层运行入口和产物要求。
4. [问题发现记录](docs/problem_discovery.md) 了解实验中发现了什么问题、如何验证以及对面试叙述的价值。
5. [实验日志](docs/experiment_log.md) 查看每次真实运行的时间、配置、产物和状态。
6. [结果汇总](docs/results.md) 只查看已经确认可以进入正式报告的指标。
7. [面试叙事](docs/interview_story.md) 将已验证的实验发现整理成面试表达。

## 文档说明

| 文档 | 用途 |
|---|---|
| `docs/README.md` | 文档总索引和维护顺序 |
| `docs/project_plan.md` | 项目总规划，说明质量主线、系统主线、实验矩阵、数据设计和完成条件 |
| `docs/experiment_protocol.md` | 实验开始前锁定的协议，说明数据、Prompt、评测、硬件和可比性规则 |
| `docs/commands.md` | 各阶段命令入口和运行后产物要求 |
| `docs/experiment_log.md` | 按时间记录每次实验，包含命令摘要、配置、产物路径、指标和下一步 |
| `docs/problem_discovery.md` | 面试核心文档，记录现象、证据、根因假设、验证方法、修复和结论 |
| `docs/results.md` | 正式结果表，只引用可追溯的完整运行，不汇总开发试验分数 |
| `docs/interview_story.md` | 将问题发现和正式结果组织成面试项目叙述，避免把计划写成已完成工作 |
| `docs/experiments/phase_01_baseline.md` | 3B/7B × Base/Prompt v2 的全量 Spider 基线 |
| `docs/experiments/phase_02_schema_prompt.md` | Schema 表示和 Prompt 误差分析 |
| `docs/experiments/phase_03_sft.md` | 完整 SFT 和 Continue-SFT 对照 |
| `docs/experiments/phase_04_bird.md` | BIRD 跨数据库泛化和 holdout 评测 |
| `docs/experiments/phase_05_dpo.md` | 偏好对生成、DPO 与 Continue-SFT 对照 |
| `docs/experiments/phase_06_opd.md` | 7B teacher 到 3B student 的在线策略蒸馏 |
| `docs/experiments/phase_07_grpo.md` | SQL 执行奖励和 GRPO 结果 |
| `docs/experiments/phase_08_distributed.md` | DDP、ZeRO-2、分布式评测和 rollout 分离 |
| `docs/experiments/phase_09_vllm.md` | Transformers/vLLM 质量、吞吐和延迟比较 |
| `docs/experiments/README.md` | 阶段文件索引和阶段前置条件 |
| `docs/templates/experiment_record.md` | 新增实验运行记录的模板 |
| `docs/templates/problem_record.md` | 新增问题发现的模板 |
| `docs/templates/result_record.md` | 新增正式结果的模板 |
| `reports/` | 生成的 CSV、JSONL 和最终报告索引。没有生成正式报告时保持空目录 |
| `reports/README.md` | 报告产物保存规则和可追溯要求 |

## 目录结构

```text
# 仓库（持久化云盘，跟随账号）
/home/featurize/work/
├── data/
│   └── spider/                # Spider JSON、schema 和 gold SQL（已同步）
├── docs/
├── reports/
├── scripts/
├── tests/
└── training/

# 数据集与产物（本地高速磁盘，实例销毁后删除，需按需重新下载/生成）
/home/featurize/data/
├── spider/                    # Spider 数据库文件（database/）和处理后文件
│   └── database/
├── processed/                 # 处理后的训练数据（prepare_sft_data.py 生成）
├── bird/                      # BIRD 数据集（阶段四）
├── third_party/
│   └── test-suite-sql-eval/    # 官方 evaluator、评测资源和 Test Suite 数据库
└── outputs/                   # 推理预测、checkpoint 和日志等原始产物
```

## 产物状态

`/home/featurize/data/outputs/` 由 `.gitignore` 排除，原始产物必须和实验日志中的 manifest、配置和数据 checksum 对应。**注意：`/home/featurize/data/` 在实例销毁后自动清空**，重要产物需及时整理记录（manifest、指标数字写入 `docs/`）以便下次实例复现。

问题发现文档可以记录开发阶段的异常。结果汇总只能引用完整评测、固定配置和可复现产物。发现问题时先更新 `docs/problem_discovery.md`，修复并重跑后再更新对应阶段记录和 `docs/results.md`。

## 当前入口

- `scripts/run_baseline.py` 生成 Spider SQL 预测。默认 `--dtype fp16`，可显式选择 `bf16` 或 `nf4`；默认处理输入文件的全部记录。输出先写 `.partial`，通过行数、内容和 index 校验后才发布正式文件，并生成 per-run manifest。
- `scripts/run_sql_executor.py` 执行只读 SQL 并记录安全状态。
- `training/train_sft.py` 执行 LoRA/QLoRA SFT 和 checkpoint 恢复。
- `tests/test_sql_sandbox.py` 验证 SQL 沙箱的权限、超时、连接恢复和数据库无副作用。

更详细的文档索引位于 [docs/README.md](docs/README.md)。

## 在新实例上克隆并恢复环境

Featurize 平台上，仓库克隆到 `/home/featurize/work`（持久化云盘），数据和产物放在 `/home/featurize/data`（本地高速磁盘，实例销毁后清空）。

```bash
# 克隆仓库到持久化目录（已存在则跳过）
cd /home/featurize/work
git clone https://github.com/craze-sheep/post_train.git .

# 在本地高速盘恢复 Test Suite evaluator（固定 commit）
mkdir -p /home/featurize/data/third_party
git clone https://github.com/taoyds/test-suite-sql-eval.git /home/featurize/data/third_party/test-suite-sql-eval
git -C /home/featurize/data/third_party/test-suite-sql-eval checkout e97acc546ecbee8fa27fa8dbf025ef61493a876c
```

# 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt

# 验证入口和沙箱
python -m compileall scripts training tests
pytest -q
```

数据文件不在仓库中，需要另行准备（详见 [docs/commands.md](docs/commands.md) 的"数据和评测器"节）：

- **Spider**：`/home/featurize/data/spider/dev.json`、`tables.json`、`train_spider.json`、`train_others.json` 和 `/home/featurize/data/spider/database/`
- **Test Suite 数据库**：evaluator 要求的测试变体数据库
- **BIRD**：填表从 <https://bird-bench.github.io/> 获取下载链接，解压到 `/home/featurize/data/bird/`

训练集划分已生成，可以直接使用 `/home/featurize/data/processed/sft_train.jsonl` 和 `/home/featurize/data/processed/algorithm_prompt_pool.jsonl`（见 `/home/featurize/data/processed/split_manifest.json`）。如需重新生成：

```bash
python scripts/prepare_sft_data.py --spider-dir /home/featurize/data/spider --output-dir /home/featurize/data/processed
```

## 运行前检查

正式实验前需要准备 Spider 数据库、Test Suite evaluator 数据库、模型权重、CUDA 环境和持久化存储。所有正式实验使用完整固定数据划分，并把模型 revision、代码 commit、依赖版本、GPU、Prompt 和生成参数写入实验 manifest。

`/home/featurize/data/third_party/test-suite-sql-eval/` 是上游独立仓库，根仓库不直接追踪其工作树。它位于实例本地高速盘，实例销毁后需要按下面命令恢复固定 evaluator 版本：

```bash
mkdir -p /home/featurize/data/third_party
git clone https://github.com/taoyds/test-suite-sql-eval.git /home/featurize/data/third_party/test-suite-sql-eval
git -C /home/featurize/data/third_party/test-suite-sql-eval checkout e97acc546ecbee8fa27fa8dbf025ef61493a876c
```

先运行沙箱测试和 Python 语法检查，再启动模型实验：

```bash
.venv/bin/pytest -q
.venv/bin/python -m compileall scripts training tests
```

这两条命令验证仓库入口和 SQL 沙箱状态。模型质量仍需通过 Spider TSA、BIRD Execution Accuracy 和训练评测确认。
