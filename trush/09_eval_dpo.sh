#!/usr/bin/env bash
# DPO 模型评测：Spider TSA + BIRD EX
#
# 前置：08_run_dpo.sh 已完成，merged model 在 DPO_MERGED
#
# 用法：
#   bash trush/09_eval_dpo.sh [beta]
#   beta 默认 0.1

set -euo pipefail

BETA="${1:-0.1}"
WORK_DIR="/home/featurize/work"
VENV="$WORK_DIR/.venv/bin/python"

DPO_MERGED="/home/featurize/data/outputs/dpo/3b_dpo_beta${BETA}/merged"
SPIDER_DIR="/home/featurize/data/spider"
EVAL_ROOT="/home/featurize/data/third_party/test-suite-sql-eval"
PRED_DIR="/home/featurize/data/outputs/dpo/3b_dpo_beta${BETA}_eval"
GOLD_CACHE="/home/featurize/data/outputs/bird_gold_cache.json"

PROMPT_VERSION="prompt_v2"

mkdir -p "$PRED_DIR"

echo "====================================================="
echo "阶段五：DPO 模型评测"
echo "beta       : $BETA"
echo "模型       : $DPO_MERGED"
echo "输出       : $PRED_DIR"
echo "====================================================="

if [[ ! -d "$DPO_MERGED" ]]; then
    echo "!! 找不到 merged model: $DPO_MERGED"
    echo "   请先运行 08_run_dpo.sh 并确认 merge 完成"
    exit 1
fi

# --- 步骤1：Spider 推理 ---
PRED_FILE=$(ls "$PRED_DIR"/${PROMPT_VERSION}*.pred.sql 2>/dev/null | sort | tail -1 || true)
if [[ -n "$PRED_FILE" ]]; then
    echo "[$(date -u +%FT%TZ)] 跳过推理（已有: $(basename $PRED_FILE)）"
else
    echo "[$(date -u +%FT%TZ)] 开始 Spider 推理"
    $VENV "$WORK_DIR/scripts/run_baseline.py" \
        --model "$DPO_MERGED" \
        --dev "$SPIDER_DIR/dev.json" \
        --tables "$SPIDER_DIR/tables.json" \
        --prompt-version "$PROMPT_VERSION" \
        --output-dir "$PRED_DIR" \
        --dtype bf16 \
        --max-input-tokens 2048 \
        --max-new-tokens 256
    echo "[$(date -u +%FT%TZ)] Spider 推理完成"
fi

PRED_FILE=$(ls "$PRED_DIR"/${PROMPT_VERSION}*.pred.sql 2>/dev/null | sort | tail -1 || true)
if [[ -z "$PRED_FILE" ]]; then
    echo "!! 找不到预测文件"
    exit 1
fi

# --- 步骤2：Spider TSA ---
echo "[$(date -u +%FT%TZ)] 开始 Spider TSA 评测"
cd "$EVAL_ROOT"
$VENV evaluation.py \
    --gold "$SPIDER_DIR/dev_gold.sql" \
    --pred "$PRED_FILE" \
    --db "$SPIDER_DIR/database" \
    --table "$SPIDER_DIR/tables.json" \
    --etype all \
    --plug_value \
    --keep_distinct \
    2>&1 | tee "$PRED_DIR/tsa_eval.log"

TSA=$(grep -Eo "execution: [0-9]+\.[0-9]+" "$PRED_DIR/tsa_eval.log" | tail -1 | grep -Eo "[0-9]+\.[0-9]+" || true)
echo "[$(date -u +%FT%TZ)] Spider TSA = ${TSA:-未解析}"

cd "$WORK_DIR"

# --- 步骤3：BIRD EX (bird_dev) ---
BIRD_DIR="/home/featurize/data/bird"
echo "[$(date -u +%FT%TZ)] 开始 BIRD bird_dev 推理 + EX 评测"
$VENV "$WORK_DIR/scripts/run_bird_baseline.py" \
    --model "$DPO_MERGED" \
    --dev "$BIRD_DIR/bird_dev.json" \
    --output-dir "$PRED_DIR" \
    --dtype bf16 \
    --max-input-tokens 2048 \
    --max-new-tokens 128

BIRD_PRED=$(ls "$PRED_DIR"/bird_dev_*.pred.sql 2>/dev/null | sort | tail -1 || true)
if [[ -n "$BIRD_PRED" ]]; then
    $VENV "$WORK_DIR/scripts/eval_bird.py" \
        --pred "$BIRD_PRED" \
        --gold "$BIRD_DIR/bird_dev.json" \
        --db "$BIRD_DIR/dev_raw/dev_20240627/dev_databases" \
        --gold-cache "$GOLD_CACHE" \
        2>&1 | tee "$PRED_DIR/bird_dev_eval.log"
    BIRD_EX=$(grep -Eo "Execution Accuracy: [0-9]+\.[0-9]+" "$PRED_DIR/bird_dev_eval.log" | tail -1 | grep -Eo "[0-9]+\.[0-9]+" || true)
    echo "[$(date -u +%FT%TZ)] BIRD bird_dev EX = ${BIRD_EX:-未解析}"
fi

echo
echo "====================================================="
echo "评测完成"
echo "  Spider TSA : ${TSA:-N/A}"
echo "  BIRD EX    : ${BIRD_EX:-N/A}"
echo "  日志目录   : $PRED_DIR"
echo "====================================================="
