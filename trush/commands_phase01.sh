#!/usr/bin/env bash
# 阶段一：2.1 Prompt 与模型规模基线
# 在 /home/featurize/work 目录下运行：bash trush/commands_phase01.sh
set -euo pipefail
cd /home/featurize/work
source .venv/bin/activate

OUT=/home/featurize/data/outputs/spider_dev_full
EVALUATOR=/home/featurize/data/third_party/test-suite-sql-eval/evaluation.py
GOLD=/home/featurize/data/spider/dev_gold.sql
DATABASES=/home/featurize/data/third_party/test-suite-sql-eval/database

run_tsa() {
  local unit="$1"
  local prefix="$2"
  local prediction="$OUT/$unit/${prefix}_0_1034.pred.sql"

  case "$unit:$prefix" in
    3b_base:base|3b_prompt_v2:prompt_v2|7b_base:base|7b_prompt_v2:prompt_v2) ;;
    *) echo "Unknown evaluation unit: $unit $prefix" >&2; return 2 ;;
  esac

  test -f "$GOLD" || { echo "Missing gold file: $GOLD" >&2; return 1; }
  test -f "$prediction" || { echo "Missing prediction file: $prediction" >&2; return 1; }
  if ! find "$DATABASES" -type f -name '*.sqlite' -print -quit | grep -q .; then
    echo "Test Suite databases are missing under: $DATABASES" >&2
    return 1
  fi

  python "$EVALUATOR" \
    --gold "$GOLD" \
    --pred "$prediction" \
    --etype exec \
    --db "$DATABASES"
}

if (($# > 0)); then
  if [[ "$1" != "tsa" || $# -ne 3 ]]; then
    echo "Usage: bash trush/commands_phase01.sh tsa UNIT PREFIX" >&2
    exit 2
  fi
  run_tsa "$2" "$3"
  exit
fi

# ── 1. Test Suite 数据库 ──────────────────────────────────────────────────────
# gdown "https://drive.google.com/uc?id=1mkCx2GOFIqNesD4y8TDAO1yX1QZORP5w" -O /tmp/test_suite_db.zip
# unzip /tmp/test_suite_db.zip -d /home/featurize/data/third_party/test-suite-sql-eval/database/
# ls /home/featurize/data/third_party/test-suite-sql-eval/database/atis/atis.sqlite   # 验证

# ── 2. 7B 模型下载（支持断点续传，可重复运行）────────────────────────────────
# 查看当前下载进度：
#   tail -f /tmp/model_download.log
#
# 如需重新启动下载（杀掉旧进程后运行）：
#   kill 102035
#
#   python -c "
#   from modelscope import snapshot_download
#   p = snapshot_download('Qwen/Qwen2.5-Coder-7B-Instruct', cache_dir='/home/featurize/models')
#   print('done', p)
#   "

MODEL_3B=/home/featurize/models/models/Qwen--Qwen2.5-Coder-3B-Instruct/snapshots/master
MODEL_7B=/home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master

# ── 3. 四个基线单元 ───────────────────────────────────────────────────────────

python scripts/run_baseline.py \
  --model "$MODEL_7B" --prompt-version base \
  --dtype fp16 --output-dir "$OUT/7b_base"

python scripts/run_baseline.py \
  --model "$MODEL_7B" --prompt-version prompt_v2 \
  --dtype fp16 --output-dir "$OUT/7b_prompt_v2"

# ── 4. TSA 评测 ──────────────────────────────────────────────────────────────
# 单独评测时执行：bash trush/commands_phase01.sh tsa UNIT PREFIX
# bash trush/commands_phase01.sh tsa 3b_base base
# bash trush/commands_phase01.sh tsa 3b_prompt_v2 prompt_v2
# bash trush/commands_phase01.sh tsa 7b_base base
# bash trush/commands_phase01.sh tsa 7b_prompt_v2 prompt_v2
