#!/usr/bin/env bash
# 阶段三：7B QLoRA-SFT 正式训练
#
# 前置条件：同 04_run_sft.sh
# 配置与 3B 相同，仅替换模型路径

set -euo pipefail

WORK_DIR="/home/featurize/work"
MODEL="/home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master"
TRAIN_FILE="/home/featurize/data/processed/sft_train_prompted.jsonl"
OUTPUT_DIR="/home/featurize/data/outputs/sft/7b_sft"

PROMPT_VERSION="${PROMPT_VERSION:-base}"

if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "!! 找不到 $TRAIN_FILE"
    exit 1
fi

echo "[$(date -u +%FT%TZ)] 启动 7b_sft 训练"
echo "模型:        $MODEL"
echo "训练数据:    $TRAIN_FILE"
echo "Prompt 版本: $PROMPT_VERSION"
echo "输出目录:    $OUTPUT_DIR"
echo

mkdir -p "$OUTPUT_DIR"

echo "$PROMPT_VERSION" > "$OUTPUT_DIR/stage1_selected_7b_prompt.txt"
echo "选定时间: $(date -u +%FT%TZ)" >> "$OUTPUT_DIR/stage1_selected_7b_prompt.txt"

/home/featurize/work/.venv/bin/python "$WORK_DIR/training/train_sft.py" \
    --model "$MODEL" \
    --train-file "$TRAIN_FILE" \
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
    --save-steps 50 \
    --save-total-limit 3 \
    --logging-steps 5 \
    --precision bf16 \
    --optim paged_adamw_8bit \
    --attn-implementation sdpa \
    --seed 42

echo
echo "[$(date -u +%FT%TZ)] 训练完成"
echo "产物目录: $OUTPUT_DIR"
ls -lh "$OUTPUT_DIR"
