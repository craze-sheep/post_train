#!/usr/bin/env bash
# SFT 数据准备：合并去重 Spider Train，划分 sft_train / algorithm_prompt_pool
# 产物：
#   /home/featurize/data/processed/sft_train.jsonl
#   /home/featurize/data/processed/algorithm_prompt_pool.jsonl
#   /home/featurize/data/processed/split_manifest.json
#
# 划分固定参数（协议要求不改）：--seed 42 --sft-ratio 0.8
# 预期：~4727 条去重后，3782 sft_train / 945 algorithm_prompt_pool

set -euo pipefail

WORK_DIR="/home/featurize/work"
SPIDER_DIR="/home/featurize/data/spider"
OUTPUT_DIR="/home/featurize/data/processed"

echo "[$(date -u +%FT%TZ)] 生成 SFT 数据划分"
echo "Spider dir: $SPIDER_DIR"
echo "输出目录:   $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

python "$WORK_DIR/scripts/prepare_sft_data.py" \
    --spider-dir "$SPIDER_DIR" \
    --output-dir "$OUTPUT_DIR"

echo
echo "[$(date -u +%FT%TZ)] 完成"
echo "产物：$(ls -lh $OUTPUT_DIR)"
python3 - <<'EOF'
import json, pathlib
manifest = json.loads(pathlib.Path("/home/featurize/data/processed/split_manifest.json").read_text())
print(f"sft_train:            {manifest.get('sft_train_rows')} 条")
print(f"algorithm_prompt_pool: {manifest.get('algorithm_prompt_pool_rows')} 条")
print(f"seed:                  {manifest.get('seed')}")
print(f"sft_ratio:             {manifest.get('sft_ratio')}")
EOF
