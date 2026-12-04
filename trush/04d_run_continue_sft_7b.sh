#!/usr/bin/env bash
set -euo pipefail

# Continue-SFT 训练：从 7B SFT checkpoint 继续在 algorithm_prompt_pool 上训练
# 目的：作为 DPO 的额外训练量控制

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_DIR="/home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master"
SFT_CHECKPOINT="/home/featurize/data/outputs/sft/7b_sft"
TRAIN_DATA="/home/featurize/data/processed/algorithm_prompt_pool_prompted.jsonl"
OUTPUT_DIR="/home/featurize/data/outputs/sft/7b_continue_sft"
PROMPT_VERSION="base"

LOG_FILE="${OUTPUT_DIR}_run.log"
mkdir -p "$(dirname "$LOG_FILE")"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] 启动 7b_continue_sft 训练" | tee "$LOG_FILE"
echo "基座:        $MODEL_DIR" | tee -a "$LOG_FILE"
echo "SFT checkpoint: $SFT_CHECKPOINT" | tee -a "$LOG_FILE"
echo "训练数据:    $TRAIN_DATA" | tee -a "$LOG_FILE"
echo "Prompt 版本: $PROMPT_VERSION" | tee -a "$LOG_FILE"
echo "输出目录:    $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# 写入 audit trail
mkdir -p "$OUTPUT_DIR"
echo "$PROMPT_VERSION" > "$OUTPUT_DIR/stage1_selected_7b_prompt.txt"

# 训练：使用与 7B SFT 实际运行相同的超参（r=32, alpha=64, max_length=1536, batch=4, grad_accum=2）
# 注意：使用 --init-from-adapter 而非 --resume-from-checkpoint，以便从 SFT 权重开始但重新计数 epoch
/home/featurize/work/.venv/bin/python "$PROJECT_ROOT/training/train_sft.py" \
    --model "$MODEL_DIR" \
    --init-from-adapter "$SFT_CHECKPOINT" \
    --train-file "$TRAIN_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --max-length 1536 \
    --num-train-epochs 1.0 \
    --per-device-train-batch-size 4 \
    --gradient-accumulation-steps 2 \
    --learning-rate 1e-4 \
    --lr-scheduler-type cosine \
    --warmup-ratio 0.03 \
    --max-grad-norm 1.0 \
    --lora-r 32 \
    --lora-alpha 64 \
    --lora-dropout 0.05 \
    --gradient-checkpointing \
    --save-steps 100 \
    --logging-steps 5 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] 训练完成" | tee -a "$LOG_FILE"
echo "产物目录: $OUTPUT_DIR" | tee -a "$LOG_FILE"
ls -lh "$OUTPUT_DIR" | tee -a "$LOG_FILE"
