# 正式结果汇总

本文档记录满足固定评测协议的完整结果。开发样本、短训练和恢复验证只记录在实验日志或问题发现文档中。

## 当前状态

阶段一 3B/7B × Base/Prompt v2 四组全量对照已完成。后训练使用的 Prompt 已冻结为 `base`。3B SFT、7B SFT、3B Continue-SFT 和 7B Continue-SFT 均已完成训练与评测。3B DPO（β=0.1）已完成训练与评测：Spider TSA 微升（0.772 → 0.778），但 BIRD `bird_dev` EX 下降（0.2441 → 0.2059），呈分布内提升、跨数据集退化。beta 敏感性对照（0.05/0.2）、GRPO、多卡和 vLLM 结果尚未完成。

四个训练模型已上传 HuggingFace（账号 `craze-sheep`）：Qwen2.5-Coder-{3B,7B}-Spider-{SFT,Continue-SFT}。

## Spider 基线

| 模型 | Prompt | 样本数 | Execution Acc | Exact Match | 产物 | 状态 |
|---|---|---:|---:|---:|---|---|
| 3B | Base | 1,034 | 0.679 | 0.328 | `/home/featurize/data/outputs/spider_dev_full/3b_base/` | completed |
| 3B | Prompt v2 | 1,034 | 0.673 | 0.332 | `/home/featurize/data/outputs/spider_dev_full/3b_prompt_v2/` | completed |
| 7B | Base | 1,034 | 0.802 | 0.441 | `/home/featurize/data/outputs/spider_dev_full/7b_base/` | completed |
| 7B | Prompt v2 | 1,034 | 0.805 | 0.486 | `/home/featurize/data/outputs/spider_dev_full/7b_prompt_v2/` | completed |

难度分组分数、推理 manifest 和评测日志见 `docs/experiments/phase_01_baseline.md` 与 `docs/experiment_log.md`。按协议，SFT 采用 3B Base Prompt，其 Execution Acc 为 0.679，高于 Prompt v2 的 0.673。

## BIRD 跨数据集泛化（Base 模型参考）

| 模型 | Prompt | `bird_dev` EX (1,020q) | `bird_holdout` EX (514q) | 产物 |
|---|---|---:|---:|---|
| 3B | Base | 0.2480 | 0.1070 | `/home/featurize/data/outputs/bird/3b_base/` |
| 7B | Base | 0.2990 | 0.1809 | `/home/featurize/data/outputs/bird/7b_base/` |

BIRD 评测使用 Execution Accuracy（执行准确率），基于子进程超时 30 秒的 SQLite 执行比较。`bird_dev` 7 个数据库，`bird_holdout` 4 个不重叠数据库。

## 训练对照

| 模型 | 初始化 | 算法 | Spider TSA | `bird_dev` EX | `bird_holdout` EX | 训练 token | GPU 时长 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 3B | Base | QLoRA-SFT | 0.772 EX / 0.697 EM | 0.2441 | 0.1323 | 1,265,165 | 27.7 min | completed |
| 3B | SFT | Continue-SFT | 0.746 EX / 0.674 EM | 0.2373 | 0.1167 | 319,122 | ~7.2 min | completed |
| 3B | SFT | DPO (β=0.1) | 0.778 EX / - EM | 0.2059 | - | 796 pairs | 8.9 min | completed |
| 3B | SFT | GRPO | - | - | - | - | - | planned |
| 7B | Base | QLoRA-SFT | 0.810 EX / 0.742 EM | 0.2990 | 0.1459 | ~1,078,470 | ~21 min | completed |
| 7B | SFT | Continue-SFT | 0.791 EX / 0.723 EM | 0.2990 | 0.1440 | 325,877 | ~5.4 min | completed |

## 系统效率

| 任务 | GPU 配置 | tokens/s | 峰值显存 | 通信占比 | p95 延迟 | 产物 | 状态 |
|---|---|---:|---:|---:|---:|---|---|
| SFT DDP | 1 卡 | - | - | - | - | `outputs/distributed/` | planned |
| SFT DDP | 2 卡同机 | - | - | - | - | `outputs/distributed/` | planned |
| SFT ZeRO-2 | 2 卡同机 | - | - | - | - | `outputs/distributed/` | planned |
| Transformers 服务 | 1 卡 | - | - | - | - | `outputs/vllm/` | planned |
| vLLM 双副本 | 2 卡同机 | - | - | - | - | `outputs/vllm/` | planned |

正式结果新增时，同时补充 manifest 路径、代码 commit、数据 checksum 和问题记录编号。
