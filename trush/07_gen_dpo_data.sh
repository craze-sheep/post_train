#!/usr/bin/env bash
# 生成 DPO 偏好数据
#
# 步骤：
#   1. 用 3b_sft/merged 对 algorithm_prompt_pool 的 945 题 temperature 采样 8 个候选
#   2. 执行过滤，构建 chosen/rejected 对
#   3. 输出 /home/featurize/data/processed/dpo_pairs.jsonl
#
# 用法：
#   bash trush/07_gen_dpo_data.sh

set -euo pipefail

WORK_DIR="/home/featurize/work"
VENV="$WORK_DIR/.venv/bin/python"
MODEL="/home/featurize/data/outputs/sft/3b_sft/merged"
DATA="/home/featurize/data/processed/algorithm_prompt_pool_prompted.jsonl"
OUTPUT_DIR="/home/featurize/data/outputs/dpo"
PAIRS_FILE="/home/featurize/data/processed/dpo_pairs.jsonl"

mkdir -p "$OUTPUT_DIR"

echo "====================================================="
echo "阶段五：DPO 数据生成"
echo "模型  : $MODEL"
echo "数据  : $DATA"
echo "输出  : $OUTPUT_DIR"
echo "====================================================="

# --- 步骤1：生成 rollout 候选 ---
ROLLOUT_FILE="$OUTPUT_DIR/rollouts_merged_n8_t0.8.jsonl"
echo "[$(date -u +%FT%TZ)] 开始 rollout 生成（945 题 × 8 candidates）"
$VENV "$WORK_DIR/scripts/gen_dpo_rollouts.py" \
    --data "$DATA" \
    --model "$MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --num-candidates 8 \
    --temperature 0.8 \
    --max-input-tokens 2048 \
    --max-new-tokens 128 \
    --dtype fp16

echo "[$(date -u +%FT%TZ)] Rollout 生成完成"

# --- 步骤2：执行过滤，构建偏好对 ---
ACTUAL_ROLLOUT=$(ls "$OUTPUT_DIR"/rollouts_merged_n8_t0.8.jsonl 2>/dev/null | sort | tail -1 || true)
if [[ -z "$ACTUAL_ROLLOUT" ]]; then
    echo "!! 找不到 rollout 文件"
    exit 1
fi

echo "[$(date -u +%FT%TZ)] 开始构建 DPO pairs（执行过滤）"
$VENV "$WORK_DIR/scripts/build_dpo_pairs.py" \
    --rollouts "$ACTUAL_ROLLOUT" \
    --output "$PAIRS_FILE" \
    --timeout 10

echo "[$(date -u +%FT%TZ)] DPO pairs 构建完成"
echo "偏好对文件: $PAIRS_FILE"
echo "记录数:"
wc -l "$PAIRS_FILE"
