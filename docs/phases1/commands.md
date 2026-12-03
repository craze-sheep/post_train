# 阶段一：4060 本地开发命令

工作目录是 `/home/lzy/project/interview`。当前机器识别到 RTX 4060 Laptop GPU，显存 8 GB。仓库已有 Spider 数据、官方 Test Suite evaluator、SQL 沙箱、`scripts/run_baseline.py` 和 `training/train_sft.py`。DeepSpeed 配置仍未加入。

项目 `.gitignore` 会排除虚拟环境、生成输出和 Spider 大型数据库目录。新机器克隆项目后，需要重新准备 Spider 数据库和 Test Suite 数据库文件。

```bash
cd /home/lzy/project/interview
if [ ! -f third_party/test-suite-sql-eval/evaluation.py ]; then
  git clone https://github.com/taoyds/test-suite-sql-eval.git third_party/test-suite-sql-eval
fi
```

Test Suite evaluator 所需的官方数据库不在代码仓库中。请从官方 Google Drive 下载 `testsuitedatabases.zip`，解压到 `third_party/test-suite-sql-eval/`，并确认 `database/concert_singer/concert_singer.sqlite` 存在。

Spider 的 JSON 数据文件和 gold SQL 会进入小仓库。`data/spider/database/` 与 `data/spider/test_database/` 下的 SQLite/原始数据库文件体积较大，不会进入 Git。新机器应从 Spider 数据发布渠道获取这些文件，并放到对应目录。

## 1. 建立环境并检查 GPU

```bash
cd /home/lzy/project/interview

# Base/Prompt 评测可以使用已有环境
source .venv/bin/activate

python --version
python - <<'PY'
import torch
import transformers
import accelerate
import bitsandbytes

print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("accelerate", accelerate.__version__)
print("bitsandbytes", bitsandbytes.__version__)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU", torch.cuda.get_device_name(0))
    print("bf16 supported", torch.cuda.is_bf16_supported())
PY

nvidia-smi
```

当前 `.venv` 已有 PyTorch、Transformers、Accelerate 和 bitsandbytes，CUDA 可用。只需在这个环境中补装 PEFT、TRL 和数据/测试依赖，之后本阶段所有命令都继续使用 `.venv`。

```bash
source .venv/bin/activate
python -m pip install 'trl[peft]' datasets nltk sqlparse sqlglot pytest

python - <<'PY'
import torch
import bitsandbytes
import peft
import trl
import datasets
print("torch", torch.__version__)
print("bitsandbytes", bitsandbytes.__version__)
print("peft", peft.__version__)
print("trl", trl.__version__)
print("datasets", datasets.__version__)
print("cuda available", torch.cuda.is_available())
PY
python -m pip freeze > requirements-local.txt
```

Test Suite evaluator 还需要 NLTK 的 `punkt_tab` tokenizer 资源。首次评测前下载：

```bash
python -c "import nltk; print(nltk.download('punkt_tab'))"
```

如果下载被当前网络代理的安全校验拦截，并且你确认代理可信，可显式允许 NLTK 通过代理下载：

```bash
NLTK_ALLOW_PROXIED_URLOPEN=1 python -c "import nltk; print(nltk.download('punkt_tab'))"
```

## 2. 检查 Spider 数据和数据库

Spider 数据已放在 `data/spider/`。下面检查训练集、开发集、schema 和 SQLite 文件是否匹配，并记录数据 checksum。

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("data/spider")
train = json.loads((root / "train_spider.json").read_text())
dev = json.loads((root / "dev.json").read_text())
tables = json.loads((root / "tables.json").read_text())
db_ids = {item["db_id"] for item in tables}
missing = sorted({row["db_id"] for row in dev} - db_ids)
missing_files = [
    db_id for db_id in db_ids
    if not (root / "database" / db_id / f"{db_id}.sqlite").exists()
]

print(f"train={len(train)} dev={len(dev)} databases={len(tables)}")
print("dev db_id missing from tables.json:", missing)
print("missing SQLite files:", missing_files)
assert not missing
assert not missing_files
PY

mkdir -p outputs
sha256sum data/spider/train_spider.json data/spider/dev.json \
  data/spider/tables.json data/spider/train_gold.sql data/spider/dev_gold.sql \
  > outputs/spider-sha256.txt
```

## 3. 运行 Base 和 Prompt baseline

### `scripts/run_baseline.py` 的功能

这个脚本用于建立未训练模型的 Text-to-SQL 基线。它完成以下步骤：

1. 读取 Spider 的 `dev.json` 和 `tables.json`。
2. 将每个数据库的表名、字段名、主键和外键整理成文本 schema。
3. 根据 `--prompt-version` 拼接问题和 schema。`base` 使用基础指令，`prompt_v2` 增加表字段约束和 SQL-only 输出要求。
4. 使用 `BitsAndBytesConfig` 以 NF4 4-bit 方式加载 `Qwen/Qwen2.5-Coder-3B-Instruct`。
5. 使用 greedy decoding 生成 SQL，不进行采样。
6. 清理 Markdown 代码围栏、解释文字和多余语句，只保留以 `SELECT` 或 `WITH` 开头的 SQL。
7. 保存 Test Suite evaluator 使用的预测文件，以及包含问题、gold SQL、原始输出和预测 SQL 的 JSONL 元数据。

它负责模型推理和结果落盘。SQL 执行准确率由后面的 Test Suite evaluator 计算，SQL 安全控制由独立沙箱负责。

先用 50 条验证模型下载、4-bit 推理和输出保存。模型默认为 `Qwen/Qwen2.5-Coder-3B-Instruct`。第一次运行需要网络下载模型权重。

```bash
mkdir -p outputs/dev_fast
head -n 50 data/spider/dev_gold.sql > outputs/dev_fast/gold.sql

python scripts/run_baseline.py \
  --dev data/spider/dev.json \
  --tables data/spider/tables.json \
  --limit 50 \
  --max-input-tokens 1024 \
  --max-new-tokens 128 \
  --prompt-version base \
  --output-dir outputs/dev_fast/base

.venv/bin/python third_party/test-suite-sql-eval/evaluation.py \
  --gold outputs/dev_fast/gold.sql \
  --pred outputs/dev_fast/base/base_0_50.pred.sql \
  --etype exec \
  --db third_party/test-suite-sql-eval/database
```

再用相同样本和解码参数运行 Prompt baseline。`scripts/run_baseline.py` 当前提供 `base` 和 `prompt_v2` 两种 Prompt。

```bash
python scripts/run_baseline.py \
  --dev data/spider/dev.json \
  --tables data/spider/tables.json \
  --limit 50 \
  --max-input-tokens 1024 \
  --max-new-tokens 128 \
  --prompt-version prompt_v2 \
  --output-dir outputs/dev_fast/prompt_v2

.venv/bin/python third_party/test-suite-sql-eval/evaluation.py \
  --gold outputs/dev_fast/gold.sql \
  --pred outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql \
  --etype exec \
  --db third_party/test-suite-sql-eval/database
```

确认 smoke test 可重复后，将 `--limit 50` 改为 `--limit 100` 或 `--limit 200`，同时为每次运行使用不同的 `--output-dir`。正式比较时 Base 和 Prompt 必须使用相同样本、模型 revision、生成参数和 evaluator。

通过标准是预测文件和 JSONL 元数据都生成，Test Suite evaluator 能完整跑完，错误样本仍保留在预测文件中。`scripts/run_baseline.py` 只负责生成 SQL，SQL 执行由独立沙箱负责。

## 4. 准备 QLoRA smoke 数据

下面从 Spider Train 固定抽取 100 条，生成 prompt/completion JSONL。该数据只用于检查训练管线，不代表正式训练切分。脚本保留问题、schema、SQL 和数据库 ID，方便追踪样本。

```bash
mkdir -p data/processed
python - <<'PY'
import json
import random
from pathlib import Path

root = Path("data/spider")
train = json.loads((root / "train_spider.json").read_text())
tables = {row["db_id"]: row for row in json.loads((root / "tables.json").read_text())}
sample = random.Random(42).sample(train, min(100, len(train)))

def render_schema(table):
    lines = []
    for table_id, table_name in enumerate(table["table_names_original"]):
        columns = [name for owner, name in table["column_names_original"] if owner == table_id]
        lines.append(f"{table_name}({', '.join(columns)})")
    return "\n".join(lines)

output = Path("data/processed/sft_smoke.jsonl")
with output.open("w") as f:
    for row in sample:
        prompt = (
            "Database schema:\n"
            + render_schema(tables[row["db_id"]])
            + "\n\nQuestion:\n"
            + row["question"]
            + "\n\nReturn one executable SQLite SQL query. Return SQL only."
        )
        f.write(json.dumps({
            "db_id": row["db_id"],
            "question": row["question"],
            "prompt": prompt,
            "completion": row["query"],
        }, ensure_ascii=False) + "\n")

print(f"wrote {len(sample)} rows to {output}")
PY
```

## 5. SQL 沙箱和安全测试

SQL 沙箱已实现于 `scripts/run_sql_executor.py`，测试位于 `tests/test_sql_sandbox.py`。实现使用只读 SQLite URI、`PRAGMA query_only`、SQLite authorizer、单语句检查、progress handler 和隔离子进程，并覆盖写操作拒绝、正常 SELECT、超时中止、连接恢复和数据库无副作用。

```bash
pytest -q tests/test_sql_sandbox.py

python scripts/run_sql_executor.py \
  --db data/spider/database/cinema/cinema.sqlite \
  --sql 'SELECT COUNT(*) FROM film'
```

当前验证结果为 `185 passed`。CLI 示例返回 `COUNT(*) = 5` 且 `db_unchanged=True`。写入/DDL/多语句被拒绝，长查询能在时限内终止，超时后的正常 SELECT 仍可执行，原始数据库文件没有变化。当前测试验证沙箱自身，尚未把它接入 `scripts/run_baseline.py` 或 Test Suite evaluator 的完整流水线。

## 6. QLoRA 单卡训练 smoke test

先用 100 条、512 token、20 个 optimizer steps 检查 loss、显存、日志和 checkpoint。4060 8 GB 从 micro-batch 1 起步，使用 gradient accumulation 和 gradient checkpointing。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python training/train_sft.py \
  --model Qwen/Qwen2.5-Coder-3B-Instruct \
  --train-file data/processed/sft_smoke.jsonl \
  --output-dir outputs/qlora_smoke_512 \
  --max-length 512 \
  --max-steps 20 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --gradient-checkpointing \
  --save-steps 10 \
  --logging-steps 1
```

确认没有 OOM、loss 是有限值且 checkpoint 文件存在后，再用 1024 token 做同样的短跑。训练数据仍限制在 100～500 条。发生 OOM 时先把 `--max-length` 降回 512，或增加梯度累积，不要提高 micro-batch。

## 7. Checkpoint 恢复验证

确认训练脚本同时保存 adapter、optimizer、scheduler、随机数状态和 Trainer 状态。用 `checkpoint-10` 恢复并继续训练，检查 global step 从 10 接续到 20，日志中有继续训练后的 loss。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python training/train_sft.py \
  --model Qwen/Qwen2.5-Coder-3B-Instruct \
  --train-file data/processed/sft_smoke.jsonl \
  --output-dir outputs/qlora_resume_test \
  --max-length 512 \
  --max-steps 20 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --gradient-checkpointing \
  --resume-from-checkpoint outputs/qlora_smoke_512/checkpoint-10
```

通过标准是恢复后 global step 连续、optimizer/scheduler 状态被加载、最终 adapter 可重新加载并推理。只检查 `adapter_model.safetensors` 不算完成恢复验证。

## 8. torchrun 和 DeepSpeed 配置准备

4060 是单卡，本阶段只准备启动入口和配置，不做多卡吞吐结论。单进程 torchrun smoke 命令在训练脚本支持分布式参数后执行。

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=1 \
  training/train_sft.py \
  --model Qwen/Qwen2.5-Coder-3B-Instruct \
  --train-file data/processed/sft_smoke.jsonl \
  --output-dir outputs/torchrun_smoke \
  --max-length 512 \
  --max-steps 10
```

DeepSpeed 只准备配置文件并检查 JSON 格式。当前 `configs/deepspeed_zero2.json` 尚不存在。

```bash
python -m json.tool configs/deepspeed_zero2.json
```

单卡阶段不要用 `device_map="auto"` 启动 torchrun；分布式时应按 `LOCAL_RANK` 绑定设备。DeepSpeed 与 bitsandbytes 4-bit 的组合依赖具体版本，本机阶段先分别验证 QLoRA 和 DeepSpeed 配置，不要把 ZeRO-3 当作 QLoRA smoke 的前置条件。

## 9. 阶段一完成条件

- Base 和 Prompt baseline 在相同的 Spider `dev_fast` 样本上完成评测，原始输出与评测结果已保存。
- SQL 沙箱的安全、超时和恢复测试通过，数据库文件无副作用。
- 100～500 条训练样本的 QLoRA smoke test 能训练并保存 checkpoint。
- Checkpoint 恢复后训练步数连续，adapter 可重新加载。
- 512 token 跑通后再尝试 1024 token，记录峰值显存、训练耗时和 loss。
- `torchrun` 单进程入口与 DeepSpeed 配置完成准备并留下日志。
- Spider 数据 checksum、依赖快照、模型名/revision、Prompt、解码参数和训练配置一并保存。

达到这些条件后再租云 GPU 跑完整 QLoRA-SFT。BIRD 数据当前不在仓库中，先完成 Spider 闭环，再准备固定版本的 BIRD Mini-Dev。

TRL/PEFT 安装方式参考 [Hugging Face TRL PEFT 集成文档](https://huggingface.co/docs/trl/peft_integration)。
