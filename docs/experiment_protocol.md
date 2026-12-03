# 实验协议

本文档记录正式实验开始前锁定的规则。`project_plan.md` 说明实验为什么做，本文档说明每次实验必须怎样做。协议变更需要在 `experiment_log.md` 记录原因、影响范围和重新运行的实验。

代码仓库为 [github.com/craze-sheep/post_train](https://github.com/craze-sheep/post_train)。正式实验记录需要保存 Git commit，保证结果可以从远程仓库定位到对应代码版本。

## 数据

- Spider Dev 使用固定版本的完整 `/home/featurize/data/spider/dev.json`，共 1,034 条。
- Spider Train 使用官方 `train_spider.json` 和 `train_others.json` 的合并集。两个文件共 8,659 条原始记录，先按 `(db_id, normalized gold SQL)` 聚合近重复样本，再按固定 seed 划分为完整 `sft_train` 和 `algorithm_prompt_pool`。
- `sft_train` 只用于 SFT loss。
- `algorithm_prompt_pool` 用于 DPO、OPD、GRPO 和同 token 预算的 Continue-SFT 对照。
- BIRD 固定一个公开版本的完整 `dev.json`，按 `db_id` 和固定 seed 划分为数据库不重叠的 `bird_dev` 与 `bird_holdout`。
- `bird_holdout` 在 Prompt、训练配置、checkpoint 和模型选择规则冻结后统一评测一次。

每个划分保存样本 ID、数据库 ID、seed、归一化规则和 checksum。评测集不进入训练集，BIRD 不参与 Spider 训练。

当前重叠审计使用小写化并合并连续空白的 SQL 归一化方式。按该临时规则，`train_spider.json` 有 3,977 个唯一 `(db_id, SQL)` group，`train_others.json` 有 750 个，合并后 4,727 个；训练集与 Spider Dev、两个训练文件之间的重叠数均为 0。正式划分脚本仍需冻结最终归一化规则，并把原始文件 checksum、去重后 group 数和最终两个 split 的样本清单写入 manifest。不能只按 `train_spider.json` 估算训练规模。

## 基线矩阵

| 单元 | 模型 | Prompt | dtype | 数据 |
|---|---|---|---|---|
| `3b_base` | Qwen2.5-Coder-3B-Instruct | Base | FP16 | Spider Dev 全量 |
| `3b_prompt_v2` | Qwen2.5-Coder-3B-Instruct | Prompt v2 | FP16 | Spider Dev 全量 |
| `7b_base` | Qwen2.5-Coder-7B-Instruct | Base | FP16 | Spider Dev 全量 |
| `7b_prompt_v2` | Qwen2.5-Coder-7B-Instruct | Prompt v2 | FP16 | Spider Dev 全量 |

四组基线使用相同 schema 序列化、tokenizer、chat template、最大输入/输出长度、解码参数、SQL 后处理、evaluator 和代码 commit。推理使用 greedy decoding，`do_sample=false`，batch size 为 1。

四组基线完成后，按 3B 的 Spider TSA 选择后训练 Prompt。分数较高者胜出，平分时选择 Base。选择结果写入 `stage1_selected_3b_prompt` 并冻结。

### Prompt 范围决策

主实验只比较同一 schema 输入下的 Base 指令和 Prompt v2。无 schema 提示会同时改变模型可用信息量，不能单独归因于指令约束，因此作为后续 schema 信息量消融中的独立对照。few-shot 提示会引入示例选择、示例数量和示例格式等新变量，主线先排除，避免与 schema 表示和 Prompt 指令效果混淆。若资源允许，few-shot 作为独立扩展实验，固定示例选择算法后再运行。

## 训练协议

SFT JSONL 每行至少包含 `prompt` 和 `completion` 两个字段，可以附带 `db_id`、`question` 和原始样本 ID 以便追踪。`prompt` 包含冻结的 schema、问题和指令，`completion` 只包含目标 SQL。completion-only loss 只监督 SQL，不监督 schema 和问题文本。

- SFT 使用完整固定 `sft_train`，训练周期、global batch、学习率、sequence length 和 seed 固定。SFT `--max-length` 固定为 **1024**，确保 Spider Hard/Extra 样本的 schema 不被截断（512 下约 25% 样本触发截断）。
- 主训练方法是 3B LoRA/QLoRA。QLoRA 的 NF4 只表示训练显存方案，不改变 FP16 基线定义。
- DPO 使用完整 `algorithm_prompt_pool` 生成候选。每题生成 8 个候选，chosen 必须执行正确，rejected 优先选可执行但语义错误的 hard negative。
- DPO 必须有同初始化、同 prompt pool、同训练 token 和同更新步数的 Continue-SFT 对照。
- DPO 主实验使用 beta=`0.1`。在相同初始化、偏好对、训练 token 和更新步数下增加 beta=`0.05` 与 beta=`0.2` 敏感性对照，单独报告 beta 对 reward margin、TSA 和 BIRD Execution Accuracy 的影响。
- OPD 使用 3B 学生和 7B 冻结教师，在学生 rollout 的 completion token 上计算 token-level 蒸馏损失。
- GRPO 使用完整 `algorithm_prompt_pool` 和固定 group size=`8`。执行正确性、格式惩罚和长度惩罚的系数在训练前固定。group size 8 用于降低 group-relative advantage 的方差，代价是 rollout 显存和时间增加。

## 评测指标

### Spider

- 主指标：官方 Test Suite Accuracy。
- 辅助指标：Exact Set Match、SQL 解析率、可执行率、超时率、字段错误率、JOIN 错误率、聚合错误率、过滤错误率、嵌套查询错误率和输出长度。

### BIRD

- `bird_dev` 用于开发分析和模型选择。
- `bird_holdout` 只在模型选择冻结后评测。
- 报告 Execution Accuracy、数据库分组、难度分组、schema 长度、超时和 SQL 错误。

### 训练与系统

记录训练 token、有效 token、训练时长、tokens/s、峰值显存、CPU/内存使用、checkpoint 大小、恢复时间、通信时间、TTFT、TPOT、p50/p95 延迟和服务错误率。

## 硬件协议

- 单张 RTX 4090 完成质量主线。3B/7B 基线、Schema 消融、SFT、DPO、GRPO、Spider/BIRD 评测和单卡 vLLM 均顺序执行。
- 同机双卡 RTX 4090 完成 1/2 卡 DDP、ZeRO-2、OPD teacher/student 分卡、分布式评测、rollout 分离和 vLLM 多副本。
- DDP 比较必须使用同机同型号 GPU，不能用互相独立的云实例拼接。
- 7B FP16 若在完整 schema 上 OOM，四个基线统一更改精度后重新运行，不能只量化其中一个单元。

## 产物协议

每次运行保存以下内容：

- `manifest.json`，包含模型、revision、Prompt、数据 checksum、精度、GPU、依赖、seed 和生成参数。
- 原始预测或 checkpoint。
- evaluator 输出、训练日志、失败记录和错误分类。
- 运行开始/结束时间、峰值显存和重试信息。
- 基线推理还必须保存 per-run manifest 的 `expected_rows`、`completed_rows`、`incomplete` 和样本 index checksum。预测 SQL 与 JSONL 先写入 `.partial` 文件，只有行数、内容和 index 校验通过后才发布正式文件。

`/home/featurize/data/outputs/` 保存原始产物，`reports/` 保存从原始产物生成的汇总。正式结果表不能引用没有 manifest 或无法定位原始预测的数字。
