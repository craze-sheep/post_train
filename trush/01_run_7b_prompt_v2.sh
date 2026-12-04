#!/usr/bin/env bash
# 阶段一补全：7b_prompt_v2 推理
# 在 3b_base / 3b_prompt_v2 / 7b_base 推理均已完成后，补跑最后一个单元。
#
# 用法：
#   cd /home/featurize/work
#   source .venv/bin/activate
#   bash trush/01_run_7b_prompt_v2.sh
#
# 产物写入 /home/featurize/data/outputs/spider_dev_full/7b_prompt_v2/

set -euo pipefail

WORK_DIR="/home/featurize/work"
MODEL="/home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master"
SPIDER_DIR="/home/featurize/data/spider"
OUTPUT_DIR="/home/featurize/data/outputs/spider_dev_full/7b_prompt_v2"
SCRIPT="$WORK_DIR/scripts/run_baseline.py"

echo "[$(date -u +%FT%TZ)] 启动 7b_prompt_v2 推理"
echo "模型路径: $MODEL"
echo "输出目录: $OUTPUT_DIR"

python "$SCRIPT" \
    --model "$MODEL" \
    --dev "$SPIDER_DIR/dev.json" \
    --tables "$SPIDER_DIR/tables.json" \
    --prompt-version prompt_v2 \
    --output-dir "$OUTPUT_DIR" \
    --dtype fp16 \
    --max-input-tokens 2048 \
    --max-new-tokens 256

echo "[$(date -u +%FT%TZ)] 推理完成"
echo "产物目录: $OUTPUT_DIR"
ls -lh "$OUTPUT_DIR"
