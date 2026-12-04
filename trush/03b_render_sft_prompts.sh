#!/usr/bin/env bash
# 渲染 SFT 训练数据：将 prepare_sft_data.py 输出的原始 Spider 行转换为 prompt/completion 格式
#
# 前置条件：03_prepare_sft_data.sh 已跑过，sft_train.jsonl 存在
#
# --prompt-version 必须与阶段一评测结束后选定的 stage1_selected_3b_prompt 一致。
# 选定规则：3B Dev TSA 较高的版本；同分取 base。
# 在阶段一 TSA 评测（02_run_tsa_eval.sh）完成后，查看结果再填写下方 PROMPT_VERSION。
#
# 产物：
#   /home/featurize/data/processed/sft_train_prompted.jsonl
#   /home/featurize/data/processed/algorithm_prompt_pool_prompted.jsonl
#   各对应一份 _manifest.json

set -euo pipefail

WORK_DIR="/home/featurize/work"
SPIDER_DIR="/home/featurize/data/spider"
PROCESSED_DIR="/home/featurize/data/processed"

# ── Prompt 版本：由 00_run_all.sh 通过环境变量传入，或手动填写 ─────────────
# 一键运行时由主脚本自动从 TSA 日志中选定并传入。
# 单独运行时，把下面的值改为 base 或 prompt_v2 再执行。
PROMPT_VERSION="${PROMPT_VERSION:-base}"
# ────────────────────────────────────────────────────────────────────────────

echo "[$(date -u +%FT%TZ)] 渲染 sft_train"
python "$WORK_DIR/scripts/render_sft_prompts.py" \
    --input  "$PROCESSED_DIR/sft_train.jsonl" \
    --tables "$SPIDER_DIR/tables.json" \
    --prompt-version "$PROMPT_VERSION" \
    --output "$PROCESSED_DIR/sft_train_prompted.jsonl"

echo
echo "[$(date -u +%FT%TZ)] 渲染 algorithm_prompt_pool"
python "$WORK_DIR/scripts/render_sft_prompts.py" \
    --input  "$PROCESSED_DIR/algorithm_prompt_pool.jsonl" \
    --tables "$SPIDER_DIR/tables.json" \
    --prompt-version "$PROMPT_VERSION" \
    --output "$PROCESSED_DIR/algorithm_prompt_pool_prompted.jsonl"

echo
echo "[$(date -u +%FT%TZ)] 完成"
wc -l "$PROCESSED_DIR/sft_train_prompted.jsonl" \
       "$PROCESSED_DIR/algorithm_prompt_pool_prompted.jsonl"
