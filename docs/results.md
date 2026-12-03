# 正式结果汇总

本文档只收录满足 `docs/experiment_protocol.md` 的完整结果。开发样本、短训练、恢复验证和无法定位原始产物的数字放在实验日志或问题发现文档中，不进入正式表格。

## 当前状态

正式的 3B/7B × Base/Prompt v2 全量对照、完整 SFT、DPO、OPD、GRPO、多卡和 vLLM 结果尚未完成。当前已有的 50 条开发结果和 QLoRA 恢复结果属于验证材料。

## Spider 基线

| 模型 | Prompt | 样本数 | TSA | Exact Set Match | 产物 | 状态 |
|---|---|---:|---:|---:|---|---|
| 3B | Base | 待正式运行 | - | - | `outputs/spider_dev_full/3b_base/` | planned |
| 3B | Prompt v2 | 待正式运行 | - | - | `outputs/spider_dev_full/3b_prompt_v2/` | planned |
| 7B | Base | 待正式运行 | - | - | `outputs/spider_dev_full/7b_base/` | planned |
| 7B | Prompt v2 | 待正式运行 | - | - | `outputs/spider_dev_full/7b_prompt_v2/` | planned |

已有开发材料仅记录在 `docs/experiment_log.md` 和 `docs/problem_discovery.md`。

## 训练对照

| 模型 | 初始化 | 算法 | Spider TSA | `bird_dev` EX | `bird_holdout` EX | 训练 token | GPU 时长 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 3B | Base | QLoRA-SFT | - | - | - | - | - | planned |
| 3B | SFT | Continue-SFT | - | - | - | - | - | planned |
| 3B | SFT | DPO | - | - | - | - | - | planned |
| 3B | SFT | OPD | - | - | - | - | - | planned |
| 3B | SFT | GRPO | - | - | - | - | - | planned |

## 系统效率

| 任务 | GPU 配置 | tokens/s | 峰值显存 | 通信占比 | p95 延迟 | 产物 | 状态 |
|---|---|---:|---:|---:|---:|---|---|
| SFT DDP | 1 卡 | - | - | - | - | `outputs/distributed/` | planned |
| SFT DDP | 2 卡同机 | - | - | - | - | `outputs/distributed/` | planned |
| SFT ZeRO-2 | 2 卡同机 | - | - | - | - | `outputs/distributed/` | planned |
| Transformers 服务 | 1 卡 | - | - | - | - | `outputs/vllm/` | planned |
| vLLM 双副本 | 2 卡同机 | - | - | - | - | `outputs/vllm/` | planned |

正式结果新增时，同时补充 manifest 路径、代码 commit、数据 checksum 和问题记录编号。
