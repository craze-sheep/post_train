#!/usr/bin/env bash
# 一键运行阶段一 → SFT 全流程（单卡）
#
# 用法：
#   cd /home/featurize/work
#   source .venv/bin/activate
#   bash trush/00_run_all.sh 2>&1 | tee /tmp/run_all.log
#
# 依赖前置条件：
#   - 7B 模型已下载到 /home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/
#   - test-suite databases 已下载到 /home/featurize/data/third_party/test-suite-sql-eval/database/
#     （如未下载，脚本会给出下载命令后退出）

set -euo pipefail
TRUSH="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$TRUSH")"
EVAL_DB="/home/featurize/data/third_party/test-suite-sql-eval/database"
OUT="/home/featurize/data/outputs/spider_dev_full"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

# ── 前置检查 ──────────────────────────────────────────────────────────────────
log "前置检查..."

MODEL_7B="/home/featurize/models/models/Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/master"
if [[ ! -d "$MODEL_7B" ]]; then
    echo "!! 7B 模型不存在: $MODEL_7B"
    echo "   下载命令："
    echo "   python -c \"from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-Coder-7B-Instruct', cache_dir='/home/featurize/models')\""
    exit 1
fi

if ! find "$EVAL_DB" -name '*.sqlite' -print -quit 2>/dev/null | grep -q .; then
    echo "!! Test Suite 数据库未找到: $EVAL_DB"
    echo "   下载命令（需要在激活的 venv 中运行）："
    echo "   pip install gdown"
    echo "   gdown 'https://drive.google.com/uc?id=1mkCx2GOFIqNesD4y8TDAO1yX1QZORP5w' -O /tmp/test_suite_db.zip"
    echo "   unzip /tmp/test_suite_db.zip -d $EVAL_DB"
    exit 1
fi

log "前置检查通过"

# ── 步骤 1：7b_prompt_v2 推理 ─────────────────────────────────────────────────
# 3b_base / 3b_prompt_v2 / 7b_base 已完成，仅补跑最后一个单元
if [[ -f "$OUT/7b_prompt_v2/prompt_v2_0_1034.pred.sql" ]]; then
    log "步骤 1 已完成（7b_prompt_v2 预测文件存在），跳过"
else
    log "步骤 1：7b_prompt_v2 推理"
    bash "$TRUSH/01_run_7b_prompt_v2.sh"
fi

# ── 步骤 2：4 个单元 TSA 评测 ─────────────────────────────────────────────────
log "步骤 2：TSA 评测（全部 4 个单元）"
bash "$TRUSH/02_run_tsa_eval.sh" all

# ── 步骤 3：自动选定 Prompt 版本 ──────────────────────────────────────────────
log "步骤 3：从 TSA 日志中读取 3B 两组分数，选定 Prompt 版本"

extract_exec_acc() {
    # 从 tsa_eval.log 里提取 "execution" 行的 all 列（第一个数字）
    local logfile="$1"
    grep -m1 "^execution" "$logfile" | awk '{print $2}'
}

ACC_BASE=$(extract_exec_acc "$OUT/3b_base/tsa_eval.log" 2>/dev/null || echo "0")
ACC_V2=$(extract_exec_acc  "$OUT/3b_prompt_v2/tsa_eval.log" 2>/dev/null || echo "0")

log "3b_base exec acc:      $ACC_BASE"
log "3b_prompt_v2 exec acc: $ACC_V2"

# 用 python 做浮点比较（bash 不支持）
PROMPT_VERSION=$(python3 -c "
base = float('${ACC_BASE}' or 0)
v2   = float('${ACC_V2}'   or 0)
print('prompt_v2' if v2 > base else 'base')
")
log "选定 Prompt 版本：$PROMPT_VERSION"

# ── 步骤 4：生成 SFT 数据划分 ────────────────────────────────────────────────
PROCESSED="/home/featurize/data/processed"
if [[ -f "$PROCESSED/split_manifest.json" ]]; then
    log "步骤 4 已完成（split_manifest.json 存在），跳过"
else
    log "步骤 4：prepare_sft_data"
    bash "$TRUSH/03_prepare_sft_data.sh"
fi

# ── 步骤 5：渲染 prompt/completion ──────────────────────────────────────────
OUT_PROMPTED="$PROCESSED/sft_train_prompted.jsonl"
if [[ -f "$OUT_PROMPTED" ]]; then
    # 检查已有文件用的 prompt 版本是否一致
    EXISTING_VERSION=$(python3 -c "
import json, pathlib
m = pathlib.Path('$PROCESSED/sft_train_prompted_manifest.json')
if m.exists():
    print(json.loads(m.read_text()).get('prompt_version',''))
")
    if [[ "$EXISTING_VERSION" == "$PROMPT_VERSION" ]]; then
        log "步骤 5 已完成（prompt 版本一致），跳过"
    else
        log "步骤 5：prompt 版本变化（$EXISTING_VERSION → $PROMPT_VERSION），重新渲染"
        PROMPT_VERSION="$PROMPT_VERSION" bash "$TRUSH/03b_render_sft_prompts.sh"
    fi
else
    log "步骤 5：render_sft_prompts（$PROMPT_VERSION）"
    PROMPT_VERSION="$PROMPT_VERSION" bash "$TRUSH/03b_render_sft_prompts.sh"
fi

# ── 步骤 6：QLoRA-SFT 训练 ───────────────────────────────────────────────────
SFT_OUT="/home/featurize/data/outputs/sft/3b_sft"
if ls "$SFT_OUT"/checkpoint-* &>/dev/null; then
    log "步骤 6 已完成（checkpoint 存在），跳过"
else
    log "步骤 6：QLoRA-SFT 训练"
    PROMPT_VERSION="$PROMPT_VERSION" bash "$TRUSH/04_run_sft.sh"
fi

# ── 步骤 7：SFT 模型推理 + 评测 ─────────────────────────────────────────────
log "步骤 7：SFT 推理 + TSA 评测"
bash "$TRUSH/05_eval_sft.sh"

log "全部完成！"
echo
echo "阶段一基线结果："
for unit in 3b_base 3b_prompt_v2 7b_base 7b_prompt_v2; do
    logfile="$OUT/$unit/tsa_eval.log"
    [[ -f "$logfile" ]] && echo "  $unit: $(grep -m1 '^execution' "$logfile" | awk '{print $2}')"
done
echo "SFT 结果：$(grep -m1 '^execution' "$SFT_OUT/../3b_sft_eval/tsa_eval.log" 2>/dev/null | awk '{print $2}' || echo '见 05_eval_sft 日志')"
