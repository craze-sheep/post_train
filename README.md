# Text-to-SQL Post-Training

Qwen2.5-Coder-3B-Instruct 的 Text-to-SQL 推理、评测与后训练实验。Spider 的主指标为 Test Suite Accuracy（TSA）。当前仓库包含 Base/Prompt 推理、dev 子集抽样、只读 SQL 沙箱和沙箱安全测试。

## Quick Start

生成 Spider Dev 前 50 条预测：

```bash
.venv/bin/python scripts/run_baseline.py \
  --dev data/spider/dev.json \
  --tables data/spider/tables.json \
  --limit 50 \
  --max-input-tokens 1024 \
  --max-new-tokens 128 \
  --prompt-version base \
  --output-dir outputs/dev_fast/base
```

运行 SQL 沙箱测试和示例查询：

```bash
.venv/bin/pytest -q

.venv/bin/python scripts/run_sql_executor.py \
  --db data/spider/database/cinema/cinema.sqlite \
  --sql 'SELECT COUNT(*) FROM film'
```

Spider Test Suite evaluator、数据准备、推理参数和评测流程见 [阶段一命令](docs/phases/phase_1_commands.md)。当前实验结果见 [阶段一结果](docs/phases/phase_1_results.md)，项目路线见 [项目规划](docs/project_plan.md)。

## Repository Layout

```text
data/       Spider 数据和本地处理数据
docs/       项目规划、实验记录和操作说明
outputs/    本地生成的预测、指标和训练产物，不纳入 Git
scripts/    推理、数据抽样和 SQL 执行入口
tests/      自动化测试
third_party/ 本地克隆的官方评测代码及测试数据库，不纳入 Git
```

Spider 数据库和 Test Suite 数据库需要单独准备。大型数据库、模型输出和第三方克隆由 `.gitignore` 排除。
