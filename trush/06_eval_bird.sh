#!/usr/bin/env bash
# BIRD 推理 + 执行准确率评测
#
# 用法：
#   bash trush/06_eval_bird.sh <model_tag> <split>
#
# model_tag：3b_base | 7b_base | 3b_sft | 7b_sft | 3b_continue_sft | 7b_continue_sft
# split    ：bird_dev | bird_holdout
#
# 示例：
#   bash trush/06_eval_bird.sh 3b_sft bird_dev
#   bash trush/06_eval_bird.sh 7b_base bird_holdout
#
# 产物写入 /home/featurize/data/outputs/bird/<model_tag>/

set -euo pipefail

MODEL_TAG="${1:-}"
SPLIT="${2:-bird_dev}"

if [[ -z "$MODEL_TAG" ]]; then
    echo "用法: bash trush/06_eval_bird.sh <model_tag> <split>"
    echo "model_tag: 3b_base | 7b_base | 3b_sft | 7b_sft | 3b_continue_sft | 7b_continue_sft"
    echo "split    : bird_dev | bird_holdout"
    exit 1
fi

WORK_DIR="/home/featurize/work"
BIRD_DIR="/home/featurize/data/bird"
BIRD_DB_DIR="$BIRD_DIR/dev_raw/dev_20240627/dev_databases"
BIRD_TABLES="$BIRD_DIR/dev_raw/dev_20240627/dev_tables.json"
SPLIT_JSON="$BIRD_DIR/${SPLIT}.json"
OUTPUT_DIR="/home/featurize/data/outputs/bird/${MODEL_TAG}"

# --- 模型路径映射 ---
case "$MODEL_TAG" in
    3b_base)
        MODEL_PATH="/home/featurize/models/models/Qwen--Qwen2.5-Coder-3B-Instruct/snapshots/master"
        PROMPT_VERSION="base"
        ;;
    7b_base)
        MODEL_PATH="/home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master"
        PROMPT_VERSION="base"
        ;;
    3b_sft)
        MODEL_PATH="/home/featurize/data/outputs/sft/3b_sft/merged"
        PROMPT_VERSION="base"
        ;;
    7b_sft)
        MODEL_PATH="/home/featurize/data/outputs/sft/7b_sft/merged"
        PROMPT_VERSION="base"
        ;;
    3b_continue_sft)
        MODEL_PATH="/home/featurize/data/outputs/sft/3b_continue_sft/merged"
        PROMPT_VERSION="base"
        ;;
    7b_continue_sft)
        MODEL_PATH="/home/featurize/data/outputs/sft/7b_continue_sft/merged"
        PROMPT_VERSION="base"
        ;;
    *)
        echo "未知 model_tag: $MODEL_TAG"
        echo "合法选项: 3b_base | 7b_base | 3b_sft | 7b_sft | 3b_continue_sft | 7b_continue_sft"
        exit 1
        ;;
esac

echo "====================================================="
echo "MODEL_TAG     : $MODEL_TAG"
echo "SPLIT         : $SPLIT"
echo "MODEL_PATH    : $MODEL_PATH"
echo "PROMPT_VERSION: $PROMPT_VERSION"
echo "OUTPUT_DIR    : $OUTPUT_DIR"
echo "====================================================="

# --- 前置条件检查 ---
if [[ ! -f "$SPLIT_JSON" ]]; then
    echo "!! 找不到 $SPLIT_JSON"
    exit 1
fi
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "!! 找不到模型目录 $MODEL_PATH"
    exit 1
fi
if [[ ! -d "$BIRD_DB_DIR" ]]; then
    echo "!! 找不到 BIRD 数据库目录 $BIRD_DB_DIR"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# --- 推理（如已有完整预测文件则跳过）---
PRED_FILE=$(ls "$OUTPUT_DIR"/${SPLIT}_${PROMPT_VERSION}*.pred.sql 2>/dev/null | sort | tail -1 || true)
MANIFEST_FILE=$(ls "$OUTPUT_DIR"/${SPLIT}_${PROMPT_VERSION}*.manifest.json 2>/dev/null | sort | tail -1 || true)
MANIFEST_COMPLETE=false
if [[ -n "$MANIFEST_FILE" ]]; then
    MANIFEST_COMPLETE=$(python3 -c "import json,sys; m=json.load(open('$MANIFEST_FILE')); print(str(m.get('status')=='complete' and not m.get('incomplete',True)).lower())" 2>/dev/null || echo false)
fi

if [[ -n "$PRED_FILE" && "$MANIFEST_COMPLETE" == "true" ]]; then
    echo "[$(date -u +%FT%TZ)] 已有完整预测文件，跳过推理: $PRED_FILE"
else
    echo "[$(date -u +%FT%TZ)] 开始 BIRD 推理"
    /home/featurize/work/.venv/bin/python "$WORK_DIR/scripts/run_bird_baseline.py" \
        --model "$MODEL_PATH" \
        --dev "$SPLIT_JSON" \
        --tables "$BIRD_TABLES" \
        --db-dir "$BIRD_DB_DIR" \
        --prompt-version "$PROMPT_VERSION" \
        --output-dir "$OUTPUT_DIR" \
        --dtype fp16 \
        --max-input-tokens 2048 \
        --max-new-tokens 256
    PRED_FILE=$(ls "$OUTPUT_DIR"/${SPLIT}_${PROMPT_VERSION}*.pred.sql 2>/dev/null | sort | tail -1 || true)
fi

# --- 找到生成的 pred.sql ---
if [[ -z "$PRED_FILE" ]]; then
    PRED_FILE=$(ls "$OUTPUT_DIR"/${SPLIT}_${PROMPT_VERSION}*.pred.sql 2>/dev/null | sort | tail -1 || true)
fi
if [[ -z "$PRED_FILE" ]]; then
    echo "!! 推理完成但找不到 .pred.sql 文件，请检查 $OUTPUT_DIR"
    exit 1
fi
echo "[$(date -u +%FT%TZ)] 预测文件: $PRED_FILE"

# --- 执行准确率评测 ---
EVAL_LOG="$OUTPUT_DIR/${SPLIT}_${PROMPT_VERSION}_ex_eval.log"
echo "[$(date -u +%FT%TZ)] 开始 BIRD 执行准确率评测"
/home/featurize/work/.venv/bin/python "$WORK_DIR/scripts/eval_bird.py" \
    --gold "$SPLIT_JSON" \
    --pred "$PRED_FILE" \
    --db  "$BIRD_DB_DIR" \
    --tables "$BIRD_TABLES" \
    --timeout 30 \
    --gold-cache "$BIRD_DIR/gold_cache_${SPLIT}.json" \
    --output "$OUTPUT_DIR/${SPLIT}_${PROMPT_VERSION}_ex_results.json" \
    2>&1 | tee "$EVAL_LOG"

echo
echo "[$(date -u +%FT%TZ)] 完成"
echo "评测日志: $EVAL_LOG"
echo "详细结果: $OUTPUT_DIR/${SPLIT}_${PROMPT_VERSION}_ex_results.json"

# --- 提取关键数字方便人眼核对 ---
echo
echo "--- Execution Accuracy 摘要 ---"
grep -E "Execution Accuracy|Correct:|Total questions" "$EVAL_LOG" || true
