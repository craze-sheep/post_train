#!/usr/bin/env bash
# 运行 DPO 训练
#
# 用法：
#   bash trush/08_run_dpo.sh [beta]
#   beta 默认 0.1；可选 0.05 / 0.2 做敏感性对照
#
# 产物：/home/featurize/data/outputs/dpo/3b_dpo_beta{beta}/

set -euo pipefail

BETA="${1:-0.1}"
WORK_DIR="/home/featurize/work"
VENV="$WORK_DIR/.venv/bin/python"
MODEL="/home/featurize/data/outputs/sft/3b_sft/merged"
DATA="/home/featurize/data/processed/dpo_pairs.jsonl"
OUTPUT_DIR="/home/featurize/data/outputs/dpo/3b_dpo_beta${BETA}"
LOG="$OUTPUT_DIR/train.log"

mkdir -p "$OUTPUT_DIR"

echo "====================================================="
echo "阶段五：DPO 训练"
echo "beta       : $BETA"
echo "初始模型   : $MODEL"
echo "偏好数据   : $DATA"
echo "输出       : $OUTPUT_DIR"
echo "====================================================="

$VENV "$WORK_DIR/training/train_dpo.py" \
    --model "$MODEL" \
    --data "$DATA" \
    --output-dir "$OUTPUT_DIR" \
    --beta "$BETA" \
    --lr 5e-5 \
    --epochs 1 \
    --batch-size 1 \
    --grad-accum 8 \
    --max-length 1024 \
    --lora-r 16 \
    --lora-alpha 32 \
    --precision bf16 \
    2>&1 | tee "$LOG"

echo
echo "[$(date -u +%FT%TZ)] DPO 训练完成"
echo "Checkpoint: $OUTPUT_DIR/checkpoint-final"
