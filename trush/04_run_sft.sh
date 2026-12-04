#!/usr/bin/env bash
# 阶段三：QLoRA-SFT 正式训练
#
# 前置条件：
#   1. 阶段一 TSA 评测完成，已按协议选定 stage1_selected_3b_prompt（见下方 PROMPT_VERSION）
#   2. 03_prepare_sft_data.sh 已跑过，/home/featurize/data/processed/sft_train.jsonl 存在
#
# 训练配置固定值（来自 project_plan.md 和 commands.md）：
#   --max-length 1024   （协议固定，512 会截断约 25% Hard/Extra）
#   --lora-r 16  --lora-alpha 32  --lora-dropout 0.05
#   --learning-rate 1e-4  --num-train-epochs 1.0
#   --per-device-train-batch-size 1  --gradient-accumulation-steps 8
#   全部 7 个 target modules（attn + MLP projections）
#
# 产物写入 /home/featurize/data/outputs/sft/3b_sft/

set -euo pipefail

WORK_DIR="/home/featurize/work"
MODEL="/home/featurize/models/models/Qwen--Qwen2.5-Coder-3B-Instruct/snapshots/master"
TRAIN_FILE="/home/featurize/data/processed/sft_train_prompted.jsonl"
OUTPUT_DIR="/home/featurize/data/outputs/sft/3b_sft"

# ── 选定的 Prompt 版本 ───────────────────────────────────────────────────────
# 一键运行时由 00_run_all.sh 通过环境变量传入。
# 单独运行时，把下面的值改为 base 或 prompt_v2 再执行。
PROMPT_VERSION="${PROMPT_VERSION:-base}"
# ────────────────────────────────────────────────────────────────────────────

if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "!! 找不到 $TRAIN_FILE，请先按顺序运行："
    echo "   03_prepare_sft_data.sh"
    echo "   02_run_tsa_eval.sh all  （确认 prompt 版本）"
    echo "   03b_render_sft_prompts.sh  （填好 PROMPT_VERSION 后运行）"
    exit 1
fi

echo "[$(date -u +%FT%TZ)] 启动 3b_sft 训练"
echo "模型:        $MODEL"
echo "训练数据:    $TRAIN_FILE"
echo "Prompt 版本: $PROMPT_VERSION"
echo "输出目录:    $OUTPUT_DIR"
echo

mkdir -p "$OUTPUT_DIR"

# 把选定的 prompt 版本写入目录作为标记，便于审计
echo "$PROMPT_VERSION" > "$OUTPUT_DIR/stage1_selected_3b_prompt.txt"
echo "选定时间: $(date -u +%FT%TZ)" >> "$OUTPUT_DIR/stage1_selected_3b_prompt.txt"

/home/featurize/work/.venv/bin/python "$WORK_DIR/training/train_sft.py" \
    --model "$MODEL" \
    --train-file "$TRAIN_FILE" \
    --output-dir "$OUTPUT_DIR" \
    --max-length 2048 \
    --num-train-epochs 1.0 \
    --per-device-train-batch-size 4 \
    --gradient-accumulation-steps 2 \
    --learning-rate 1e-4 \
    --lr-scheduler-type cosine \
    --warmup-ratio 0.03 \
    --max-grad-norm 1.0 \
    --lora-r 64 \
    --lora-alpha 128 \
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
