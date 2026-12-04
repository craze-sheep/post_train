#!/usr/bin/env bash
# 阶段一 TSA 评测：对已完成的预测文件运行官方 evaluator
# 用法：bash trush/02_run_tsa_eval.sh <unit>   (unit ∈ 3b_base|3b_prompt_v2|7b_base|7b_prompt_v2|all)
# 也可以不带参数跑 all。

set -euo pipefail

WORK_DIR="/home/featurize/work"
EVAL_ROOT="/home/featurize/data/third_party/test-suite-sql-eval"
SPIDER_DIR="/home/featurize/data/spider"
OUTPUT_ROOT="/home/featurize/data/outputs/spider_dev_full"

UNIT="${1:-all}"

GOLD="$SPIDER_DIR/dev_gold.sql"
DB_DIR="$SPIDER_DIR/database"
TABLES="$SPIDER_DIR/tables.json"

run_one() {
    local unit="$1"
    local pred
    pred=$(ls "$OUTPUT_ROOT/$unit"/*.pred.sql 2>/dev/null | head -n1)
    if [[ -z "$pred" ]]; then
        echo "!! $unit 没有找到 .pred.sql，跳过"
        return 1
    fi
    echo
    echo "================= $unit ================="
    echo "pred: $pred"
    python "$EVAL_ROOT/evaluation.py" \
        --gold "$GOLD" \
        --pred "$pred" \
        --db "$DB_DIR" \
        --table "$TABLES" \
        --etype all \
        --plug_value \
        --keep_distinct \
        2>&1 | tee "$OUTPUT_ROOT/$unit/tsa_eval.log"
}

cd "$EVAL_ROOT"

if [[ "$UNIT" == "all" ]]; then
    for u in 3b_base 3b_prompt_v2 7b_base 7b_prompt_v2; do
        run_one "$u" || true
    done
else
    run_one "$UNIT"
fi

echo
echo "全部完成，日志在各单元目录的 tsa_eval.log"
