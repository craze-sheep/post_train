#!/usr/bin/env bash
# Continue-SFT 推理 + 评测：用 3b_continue_sft adapter 对 Spider Dev 全量推理，然后跑 TSA
#
# 前置条件：04c_run_continue_sft_3b.sh 已完成，产物在 /home/featurize/data/outputs/sft/3b_continue_sft/
#
# 用法：bash trush/05c_eval_continue_sft_3b.sh
#
# 产物写入 /home/featurize/data/outputs/sft/3b_continue_sft_eval/

set -euo pipefail

WORK_DIR="/home/featurize/work"
CONTINUE_SFT_DIR="/home/featurize/data/outputs/sft/3b_continue_sft"
SPIDER_DIR="/home/featurize/data/spider"
EVAL_ROOT="/home/featurize/data/third_party/test-suite-sql-eval"
PRED_DIR="/home/featurize/data/outputs/sft/3b_continue_sft_eval"
BASE_MODEL="/home/featurize/models/models/Qwen--Qwen2.5-Coder-3B-Instruct/snapshots/master"

PROMPT_FILE="$CONTINUE_SFT_DIR/stage1_selected_3b_prompt.txt"
if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "!! 找不到 $PROMPT_FILE，请先运行 04c_run_continue_sft_3b.sh"
    exit 1
fi

PROMPT_VERSION=$(head -n1 "$PROMPT_FILE")
echo "使用 Prompt 版本: $PROMPT_VERSION"

# 找最新 checkpoint（训练完成后为 checkpoint-119）
ADAPTER_PATH=$(ls -d "$CONTINUE_SFT_DIR"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [[ -z "$ADAPTER_PATH" ]]; then
    echo "!! 在 $CONTINUE_SFT_DIR 下找不到 checkpoint，请检查训练是否完成"
    exit 1
fi
echo "Adapter checkpoint: $ADAPTER_PATH"
mkdir -p "$PRED_DIR"

# 合并 adapter
MERGED_DIR="$CONTINUE_SFT_DIR/merged"
if [[ ! -d "$MERGED_DIR" ]]; then
    echo "[$(date -u +%FT%TZ)] 合并 adapter 到 merged/"
    /home/featurize/work/.venv/bin/python - "$ADAPTER_PATH" "$MERGED_DIR" "$BASE_MODEL" <<'PYEOF'
import sys
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, pathlib

adapter_path, out_path, base_model_id = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
print(f"加载 base model: {base_model_id}")
tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
print(f"加载 adapter: {adapter_path}")
model = PeftModel.from_pretrained(model, str(adapter_path))
print("合并中...")
model = model.merge_and_unload()
print(f"保存到: {out_path}")
out_path.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(out_path))
tokenizer.save_pretrained(str(out_path))
print("合并完成")
PYEOF
fi

echo "[$(date -u +%FT%TZ)] 开始 Continue-SFT 模型推理"
/home/featurize/work/.venv/bin/python "$WORK_DIR/scripts/run_baseline.py" \
    --model "$MERGED_DIR" \
    --dev "$SPIDER_DIR/dev.json" \
    --tables "$SPIDER_DIR/tables.json" \
    --prompt-version "$PROMPT_VERSION" \
    --output-dir "$PRED_DIR" \
    --dtype fp16 \
    --max-input-tokens 2048 \
    --max-new-tokens 256

# --- TSA 评测 ---
PRED_FILE=$(ls "$PRED_DIR"/*.pred.sql 2>/dev/null | head -1)
if [[ -z "$PRED_FILE" ]]; then
    echo "!! 找不到预测文件"
    exit 1
fi

echo "[$(date -u +%FT%TZ)] 开始 TSA 评测"
cd "$EVAL_ROOT"
/home/featurize/work/.venv/bin/python evaluation.py \
    --gold "$SPIDER_DIR/dev_gold.sql" \
    --pred "$PRED_FILE" \
    --db "$SPIDER_DIR/database" \
    --table "$SPIDER_DIR/tables.json" \
    --etype all \
    --plug_value \
    --keep_distinct \
    2>&1 | tee "$PRED_DIR/tsa_eval.log"

echo
echo "[$(date -u +%FT%TZ)] 完成，日志: $PRED_DIR/tsa_eval.log"
