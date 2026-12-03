# 阶段九：vLLM 部署与压测

## 状态

`planned`

## 前置准备（CPU 阶段，租卡前完成）

### 1. 版本锁定与兼容性验证

当前依赖：`torch==2.15.0`，`cuda-toolkit==13.2.2`。vLLM 对 torch 和 CUDA 版本有严格约束，安装时可能降级 torch。**在 CPU 环境（本机 WSL）提前验证版本组合，不要等到 GPU 计费环境再解决依赖冲突。**

```bash
# 在 CPU 环境测试安装，不影响 GPU 环境
python -m pip install vllm --dry-run 2>&1 | grep -E "torch|cuda|conflict"
# 或建一个独立 venv 验证
python -m venv /tmp/vllm_test && source /tmp/vllm_test/bin/activate
pip install vllm && python -c "import vllm; print(vllm.__version__)"
```

锁定版本后写入此文件（格式：`vllm==X.Y.Z`），并在 `manifest.json` 里记录实际使用的版本。

### 2. PEFT adapter 加载路径

vLLM 有两种加载 LoRA adapter 的方式，二选一并在此文件记录：

**方案 A（推荐）：merge-and-unload 后加载**

SFT/DPO/GRPO 训练结束后，把 LoRA adapter merge 进 base model 存成独立权重，vLLM 直接加载 merged checkpoint：

```bash
python -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM
base = AutoModelForCausalLM.from_pretrained('outputs/sft/checkpoint-final', device_map='cpu')
merged = base.merge_and_unload()
merged.save_pretrained('outputs/sft/merged')
"
# 然后 vLLM 加载 outputs/sft/merged
```

优点：简单，无格式限制，vLLM 完整功能可用。
缺点：需要额外磁盘空间存 merged checkpoint（3B ≈ 7 GB，7B ≈ 15 GB）。

**方案 B：vLLM `--enable-lora` 路径**

需要 adapter 以 vLLM 要求的目录结构存放，且 vLLM 版本须支持对应 LoRA 格式。有格式限制，出问题较难调试，不推荐作为首选。

### 3. TSA 一致性检查

vLLM 和 Transformers `generate` 必须在同一 50 条样本上比对预测，确认 TSA 差异在统计噪声范围（< 1%）后再进行完整压测。

---

## 单卡与双副本

当前模型规模优先使用 TP=1 的单卡服务。双卡实验启动两个单卡副本，比较并发吞吐。Transformers 与 vLLM 必须使用同一模型、Prompt、tokenizer、采样配置和 SQL 后处理。

## 结果

| 服务 | GPU 配置 | 并发 | requests/s | TTFT | TPOT | p95 latency | TSA | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Transformers | 1×4090 | 1/4/16/32 | - | - | - | - | - | planned |
| vLLM | 1×4090 | 1/4/16/32 | - | - | - | - | - | planned |
| vLLM 双副本 | 2×4090 | 1/4/16/32 | - | - | - | - | - | planned |
