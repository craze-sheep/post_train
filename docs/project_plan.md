# Text-to-SQL 大模型优化项目规划

远程仓库：[github.com/craze-sheep/post_train](https://github.com/craze-sheep/post_train)

## 0. 项目定位与岗位能力映射

这个项目以 Text-to-SQL 作为垂直领域任务，目标是建立一条从数据构造、模型微调、偏好优化、强化学习、蒸馏、分布式训练到推理部署的可复现实验链路。项目不把“换一个 Prompt 后分数变化”作为终点，而是把 Prompt、训练算法、执行反馈和系统效率放在同一套评测协议下比较。

项目内容对应目标岗位的能力要求：

| 岗位方向 | 项目中的实际工作 |
|---|---|
| 垂直领域模型优化 | 以 Spider、BIRD 的 Text-to-SQL 作为垂直任务，围绕 schema linking、JOIN、聚合、嵌套查询和 SQL 执行正确性优化模型 |
| 数据集构建与预处理 | 固定 schema 序列化格式，清洗 SQL，划分 SFT 数据和偏好数据，构造执行正确与执行错误的 hard negative |
| 开源模型微调 | 使用 Qwen2.5-Coder 3B 对固定数据划分中的完整 SFT 子集进行 QLoRA-SFT，并在完整开发集上比较训练前后变化 |
| 模型结构与训练优化 | 比较 LoRA 注入层、attention kernel、序列长度和分布式策略对质量与训练效率的影响 |
| 偏好优化与强化学习 | 基于 SQL 执行结果构造 DPO 偏好对，使用执行器奖励开展 GRPO，分析 reward 与执行准确率的关系 |
| 模型蒸馏 | 使用 7B 模型作为教师，对 3B 学生进行 on-policy token-level distillation，比较 OPD 与 SFT 的增量 |
| 训练效率优化 | 对 SFT、DPO 和 rollout 流程进行 DDP、DeepSpeed ZeRO、梯度累积、显存和吞吐分析 |
| 推理部署与加速 | 使用 Transformers 和 vLLM 对同一模型进行质量、吞吐、延迟和并发对比 |
| 评测与问题定位 | 使用 Spider Test Suite Accuracy、BIRD 执行准确率、错误分类和配对分析定位算法回退原因 |
| 实验平台建设 | 固定数据、模型 revision、Prompt、配置、日志和 manifest，生成可追溯的预测、训练和评测产物 |

面试中只陈述已经产生日志和指标的实验。计划中的阶段必须在实际完成后才进入最终项目结论。

## 1. 项目目标与主次

项目分为质量主线和系统优化主线，两条主线都属于项目交付。

质量主线回答模型能力和算法效果问题：

1. 比较 3B、7B 和两个 Prompt 的全量基线。
2. 在 3B 学生模型上完成 Spider Train 固定划分中的全量 `sft_train` QLoRA-SFT。
3. 在 SFT 模型上构造执行可验证的 DPO 数据并完成 DPO。
4. 使用 7B 教师完成 OPD，比较教师 token 分布对 SQL 生成的影响。
5. 使用 SQL 执行结果设计 GRPO reward，分析强化学习对执行准确率的影响。
6. 在 Spider 和 BIRD 上分别评估泛化能力，区分训练集内任务提升与跨数据库泛化。

系统优化主线回答训练和部署效率问题：

1. 对正式 SFT 或 DPO 训练做单卡、DDP 和 DeepSpeed ZeRO 对照。
2. 对模型推理、候选生成和 SQL 执行做任务分片与结果聚合。
3. 使用 vLLM 对 Base、SFT 和最终模型进行服务化部署与压测。

所有正式结果都使用预先锁定的数据和完整运行配置，并保留原始产物、日志和评测记录。

## 2. 总体实验矩阵

### 2.1 Prompt 与模型规模基线

Spider Dev 完整 1,034 条样本上运行以下四个单元：

| 单元 | 模型 | Prompt | 用途 |
|---|---|---|---|
| `3b_base` | `Qwen/Qwen2.5-Coder-3B-Instruct` | Base | 3B 基线 |
| `3b_prompt_v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | Prompt v2 | 3B Prompt 对照 |
| `7b_base` | `Qwen/Qwen2.5-Coder-7B-Instruct` | Base | 7B 基线 |
| `7b_prompt_v2` | `Qwen/Qwen2.5-Coder-7B-Instruct` | Prompt v2 | 7B Prompt 对照 |

这四组结果用于计算：

- `3b_prompt_v2 - 3b_base`，Prompt 在 3B 上的增量。
- `7b_prompt_v2 - 7b_base`，Prompt 在 7B 上的增量。
- `7b_base - 3b_base`，模型规模在 Base 下的增量。
- `7b_prompt_v2 - 3b_prompt_v2`，模型规模在 Prompt v2 下的增量。

### 2.2 Schema 表示消融

在四组基线完成后，固定 3B 模型、Prompt 指令、解码参数和完整 Spider Dev 样本，只改变提供给模型的 schema 信息：

| 单元 | Schema 输入 | 研究问题 |
|---|---|---|
| `schema_names` | 表名和字段名 | 最小 schema 是否足够 |
| `schema_relations` | 表名、字段名、字段类型、主键和外键 | 关系结构是否改善 schema linking |
| `schema_content` | 关系结构加确定性选出的数据库内容示例 | 值示例是否改善过滤条件和内容匹配 |

内容示例按固定算法从数据库中提取并随样本落盘，禁止人工按问题挑值。三组使用同一 Prompt 指令模板，避免把 schema 内容变化和指令变化混在一起。报告输入 token 长度、截断率、TSA 和错误类型。

### 2.3 训练与优化对照

训练主线以 3B 为学生模型，所有训练数据来自 Spider Train。7B 作为规模对照完成 SFT 和 Continue-SFT。

| 单元 | 基座 checkpoint | 训练 Prompt | 算法 | 主要问题 |
|---|---|---|---|---|
| `3b_sft` | 3B Base | 阶段一选定并冻结的 Prompt | QLoRA-SFT | 指令微调是否改善 SQL 生成 |
| `3b_continue_sft` | `3b_sft` checkpoint | 同一冻结 Prompt | 继续 SFT | 与 DPO 使用相同 prompt 和 token 预算，控制额外训练量 |
| `3b_dpo` | `3b_sft` checkpoint | 同一冻结 Prompt | DPO | 执行结果偏好是否改善语义选择 |
| `3b_dpo_beta_0_05` / `3b_dpo_beta_0_2` | `3b_sft` checkpoint | 同一冻结 Prompt | DPO beta 敏感性对照 | 与 beta 0.1 主实验比较偏好强度影响 |
| `3b_opd` | `3b_sft` checkpoint | 同一冻结 Prompt | OPD | 7B 教师 token 分布是否改善学生策略 |
| `3b_grpo` | `3b_sft` checkpoint | 同一冻结 Prompt | GRPO | 执行反馈是否能直接优化 SQL 策略 |
| `7b_sft` | 7B Base | 同一冻结 Prompt | QLoRA-SFT | 7B 规模对照 |
| `7b_continue_sft` | `7b_sft` checkpoint | 同一冻结 Prompt | 继续 SFT | 7B 规模对照控制 |

所有训练单元都回到阶段一的四组基线比较，训练过程本身使用同一个冻结的 Prompt（3B 和 7B 共用）。DPO 必须与 `3b_continue_sft` 对照，以区分偏好目标和额外训练量的影响。OPD、GRPO 也要报告训练 token、更新步数和 GPU 时长。

四组基线完成后，根据预先声明的规则选定后训练使用的 Prompt：采用 3B 在 Spider Dev TSA 较高的版本；若分数相同，采用 Base。这个版本记为 `stage1_selected_3b_prompt`，选择结果、规则和开发集结果在 SFT 开始前记录并冻结。SFT、DPO、OPD 和 GRPO 均使用这个冻结版本，不能在后续阶段按结果重新选择 Prompt。

## 3. 数据设计

### 3.1 Spider 数据

- 训练数据：`data/spider/train_spider.json` 和 `data/spider/train_others.json` 合并后的全量记录。两者共 8,659 条原始记录，按 `(db_id, normalized gold SQL)` 去重后再划分。
- 开发数据：`data/spider/dev.json` 全量 1,034 条。
- schema：`data/spider/tables.json`。
- gold SQL：`data/spider/train_gold.sql`、`data/spider/dev_gold.sql`。
- 官方 Test Suite evaluator 和数据库：`/home/featurize/data/third_party/test-suite-sql-eval/`。

训练和开发样本按原始 `db_id`、问题 ID 和 SQL 保存。当前核验中，合并训练集与 Dev 按 `(db_id, normalized SQL)` 无重叠。训练数据不能包含 Dev 样本。每次正式运行记录两个训练 JSON、SQL、schema 和 evaluator 的 checksum。

### 3.2 BIRD 数据

BIRD 用于检查跨数据库、长 schema、复杂查询和真实数据库内容对模型的影响。固定一个公开版本，保存下载来源、版本、数据库文件清单和 checksum。

将固定版本的完整 BIRD `dev.json` 按 `db_id` 和固定 seed 划分为两个互斥集合，按数据库数量约 80%/20%：

- `bird_dev`：用于算法和 Prompt 开发评测。
- `bird_holdout`：按固定 seed 留出的数据库集合，只在模型选择规则冻结后评测一次。

两个集合的 `db_id` 不重叠，完整覆盖固定版本的 BIRD Dev。`bird_holdout` 不用于 Prompt 调整、训练参数选择或错误案例筛选。Spider 和 BIRD 分别报告分数，不合并成没有明确含义的总分。

当前仓库尚未包含 `data/bird/`。阶段四的前置任务是下载固定公开版本、核验数据库文件、生成 `db_id` 清单和 checksum，再生成 `bird_dev`/`bird_holdout`。数据就位前，BIRD 阶段保持 `blocked`，不启动 GPU 训练或评测。

### 3.3 SFT 数据

Spider Train 全量记录先按 `(db_id, normalized gold SQL)` 聚合，避免同一数据库中相同查询的近重复样本跨集合泄漏，再按固定 seed 划分为 80%/20%。所有原始样本进入一个且仅一个集合：

- `sft_train`：用于 SFT loss，覆盖训练样本的主体。
- `algorithm_prompt_pool`：不参与 SFT loss，用于 DPO、OPD、GRPO 的问题池及同 token 预算的 Continue-SFT 对照。

每个划分保存样本 ID 清单、数据库清单、seed、SQL 归一化规则和 checksum。SFT 使用完整 `sft_train`，后训练算法使用完整 `algorithm_prompt_pool`，以保持算法间的问题构成一致。数据划分完成后不因结果变化而重新抽样。

### 3.4 SQL 候选与偏好数据

DPO、OPD 和 GRPO 生成的 SQL 都必须经过统一的安全检查、SQLite 执行和结果记录。每条候选保存：

- 原始模型输出和清理后的 SQL。
- 语法解析状态。
- 数据库 ID 和执行结果。
- 超时、权限拒绝、表字段错误和其他 SQLite 错误。
- 候选之间是否结果等价。

DPO 优先保留“语法合法、可以执行、但结果错误”的 hard negative，例如过滤条件、JOIN 条件、聚合字段、分组键或排序方向只错一处。完全不可执行的 SQL 单独统计，不能占据偏好对的大多数。

## 4. Prompt 与 schema 协议

正式基线只使用两个 Prompt 版本。

### Base

```text
Database schema:
{schema}

Question:
{question}

Return one executable SQLite SQL query. Return SQL only.
```

### Prompt v2

```text
Database schema:
{schema}

Question:
{question}

Write one executable SQLite SQL query. Use only the tables and columns provided in the schema. Do not explain your answer. Return SQL only.
```

两版使用同一套 schema 序列化：表名、字段名、字段类型、主键和外键。训练和评测使用同一 Prompt 协议。Prompt 版本写入每次运行的 manifest，不能在不同实验单元之间夹带额外示例或人工改写。

## 5. 环境、精度与可复现性

### 5.1 基线推理

4090 上的 3B 和 7B 正式基线统一使用 FP16 权重，避免把模型规模差异和量化差异混在一起。3B 与 7B 必须使用相同的 tokenizer、chat template、schema、生成参数和 SQL 后处理。

正式基线固定：

- greedy decoding，`do_sample=False`。
- 相同的输入和输出 token 上限。
- batch size 1。
- 相同的 SQL 提取、解析和预测文件格式。
- 固定模型 revision、代码 commit 和 Python 依赖版本。

推理脚本需要提供显式 dtype 选项，不能默认强制 NF4。若 7B FP16 的显存不足，四个基线单元统一调整到同一种精度并重新运行。3B 使用量化只适合作为独立的效率实验，不能与 7B FP16 结果直接合并比较。

### 5.2 训练精度

SFT、DPO、OPD 和 GRPO 的训练配置单独记录。QLoRA 使用 NF4 4-bit 作为训练显存优化方案，LoRA adapter、base model、optimizer 和 scheduler 必须分别保存。训练精度不改变 FP16 基线的定义。

如果在多卡实验中使用 BF16、FP16、ZeRO-2 或 ZeRO-3，必须把 dtype、梯度累积、global batch、训练 token 数和 checkpoint 格式写入 manifest。

### 5.3 实验 manifest

每个实验目录包含 `manifest.json`，至少记录：

- 模型名称和 revision。
- tokenizer 名称、revision 和 chat template。
- Prompt 版本和完整 Prompt 文本。
- 数据划分、样本数量、样本 ID checksum 和 schema checksum。
- dtype、量化、LoRA、optimizer、学习率和训练步数。
- GPU 型号、数量、CUDA、PyTorch、Transformers、TRL 和 DeepSpeed 版本。
- 生成参数、评测脚本 commit 和 Git commit。
- 开始时间、结束时间、峰值显存和失败重试记录。

## 6. SQL 执行与安全边界

模型输出是不可信输入。候选 SQL 的执行使用 `scripts/run_sql_executor.py` 和其只读策略：

- SQLite 只读 URI 和 `PRAGMA query_only`。
- SQLite authorizer 拒绝写操作、DDL、临时表、ATTACH/DETACH、事务控制和写 PRAGMA。
- 单语句解析、SQL 语法检查和危险函数拦截。
- progress handler、指令预算和 worker deadline，限制递归 CTE、笛卡尔积和深层查询。
- 低权限子进程或容器，限制 CPU、内存、文件系统和网络访问。
- 超时后终止 worker，重建连接，验证后续查询不受污染。

安全测试使用仓库现有的完整 `tests/test_sql_sandbox.py`，覆盖只读查询、写操作、DDL、多语句、资源耗尽、超时、连接恢复、结果限制和数据库无副作用。模型候选执行的结果和安全错误单独记录。

官方 Spider Test Suite evaluator 保持官方执行语义，不直接替换为本项目沙箱。报告中分别说明官方 TSA 和本项目执行器的安全验证范围。

### 安全测试与错误口径

安全测试覆盖写操作和 DDL、多语句、ATTACH/DETACH、事务控制、危险函数、递归 CTE、笛卡尔积、超深嵌套、畸形 SQL、正常只读 SELECT、结果行数和结果字节数上限。每类测试都记录 parser、policy、authorizer、execution、timeout 和 database-unchanged 状态。

错误至少分为安全策略拒绝、SQL 语法错误、schema/table/column 错误、SQLite 执行错误、超时/资源限制和评测器/数据库基础设施错误。基础设施故障单列并重试，不从评测样本中静默删除。语法合法但被安全策略拒绝的 SQL 保留 parse 状态，不能直接归为语法错误。

## 7. 阶段一：全量 Base 与 Prompt 基线

这一阶段是所有后续训练和系统实验的共同基线，使用 Spider Dev 全量 1,034 条。

### 目标

- 得到 3B/7B × Base/Prompt v2 的完整预测。
- 建立官方 TSA、难度、数据库和错误类型基线。
- 确定 Prompt v2 的真实提升和回退样本。
- 为 SFT、DPO、OPD、GRPO 和部署实验提供固定比较对象。

### 产物

每个单元保存：

- 1,034 行 `pred.sql`。
- 1,034 行 JSONL 元数据。
- 完整 Prompt、原始输出、清理 SQL 和错误状态。
- 官方 evaluator 输出。
- manifest、环境记录和运行日志。

### 分析

除了 All TSA，报告 Easy、Medium、Hard、Extra，按数据库的准确率，SQL 解析率，表字段错误，JOIN 错误，聚合和分组错误，过滤条件错误，嵌套查询错误，以及输入截断和超时数量。

## 8. 阶段二：Prompt 与 schema 误差分析

对四组基线做逐样本配对分析，不凭总分推断 Prompt 作用。

重点分析：

- Prompt v2 是否造成多余 JOIN。
- 是否改变字段归属判断。
- 是否把显示字段当成分组键而忽略主键。
- 是否在已有直接字段时引入额外表。
- 7B 是否能修复 3B 的 schema linking 错误。
- Prompt 效果是否只集中在某个数据库或某个难度。

保存 Base 通过而 Prompt v2 失败、Prompt v2 修复 Base 失败、两者都失败和两者都通过的样本。该分析结果用于确定 SFT 数据中的 hard negative 类型，不能直接把 Prompt 结果写成训练收益。

## 9. 阶段三：全量 QLoRA-SFT

### 目标

使用固定划分中的完整 `sft_train` 完成 3B 学生模型的正式指令微调，比较 Base、阶段一选定 Prompt 和 SFT 的质量与泛化。

### 训练配置

- QLoRA NF4 4-bit base model，LoRA rank `16`、alpha `32`、dropout `0.05`，主实验 target modules 固定为 attention 投影层。
- 在完整 `sft_train`、相同 optimizer 和有效训练 token 下比较 attention 投影层与 attention 加 MLP 投影层，报告可训练参数量、显存、tokens/s 和 Spider/BIRD 指标。该消融使用同一个冻结的 `stage1_selected_3b_prompt`。
- 对完整训练集统计 prompt、schema 和 SQL 的 token 长度，固定可容纳完整 completion 的最大长度，并使用一致的 schema 裁剪策略处理超长输入；保留每条样本的截断与丢弃记录。
- 完整 `sft_train` 训练 1 个 epoch，固定学习率、global batch 和训练 token 数。
- gradient checkpointing、gradient accumulation 和 optimizer 配置写入 manifest。
- 保存完整 adapter、tokenizer、optimizer、scheduler、RNG state 和 trainer state。

### 训练数据处理

训练样本使用统一 Prompt 模板，completion 只保留可执行 SQL。监督 loss 只作用在 completion，不对 schema 和问题计算监督损失。记录每条样本的序列长度、监督 token 数、截断状态和丢弃原因。

### 评测

SFT 完成后使用同一套 Spider Dev 全量 TSA 和错误分类。随后在完整 `bird_dev` 上评测，分析长 schema、多数据库、JOIN、聚合、嵌套查询和数据库内容依赖带来的变化。

SFT checkpoint 的选择规则必须在评测前固定，例如按 Spider Dev 的验证指标、训练 loss 和跨数据集表现综合确定。不能根据 BIRD holdout 反复选择 checkpoint。

## 10. 阶段四：BIRD 跨数据集泛化

BIRD 阶段不是额外的演示数据，而是正式泛化评测。

### 对比单元

- 3B Base。
- 3B Prompt v2。
- 3B SFT。
- 后续 DPO、OPD、GRPO 的最终 checkpoint。
- 7B Base 和 7B Prompt v2 作为模型规模参考。

### 分析维度

- schema token 长度和截断率。
- 单数据库与多数据库切换。
- JOIN 数量、嵌套深度、聚合和集合操作。
- 需要数据库内容理解的查询。
- SQL 方言差异和执行超时。
- Spider 提升是否在 BIRD 上保持，或出现泛化回退。

`bird_dev` 用于开发阶段的错误分析，`bird_holdout` 在 Prompt、训练配置、checkpoint 和模型选择规则冻结后只评测一次。两个集合的样本 ID 和数据库清单必须互斥。

在每个数据库完全留出的设置下，报告两个集合的数据库数、样本数和难度分布。若 BIRD 的数据库数导致 80/20 划分无法代表整体，按固定分层规则调整数据库分组并在评测前记录，不能根据模型结果移动数据库。

## 11. 阶段五：DPO 偏好优化

### 数据生成

使用完整 `algorithm_prompt_pool`，每个问题生成 8 个候选 SQL。候选通过语法、权限和只读执行检查后，依据执行结果与 gold result 形成偏好对：

- `chosen`：优先使用候选中执行结果正确、语法合法、无危险操作的 SQL。若 8 个候选都没有正确结果，先用同一只读执行器确认该题 gold SQL，再将 gold SQL 作为 chosen，并在 manifest 标记 `chosen_source=gold`，不能把错误候选标成 chosen。
- `rejected`：优先使用同题中语法合法但结果错误的 SQL，尤其是只错一个过滤条件、JOIN 条件或聚合字段的 hard negative。若没有可执行的语义 hard negative，才使用执行失败或字段错误候选，并记录 `rejected_source` 和错误类别。

候选生成使用固定的 temperature、top-p、最大输出长度和 seed。过滤文本相同、执行结果相同或已确认语义等价的候选对。每条偏好对保存候选、执行结果、错误类别、过滤原因和选择理由。候选数量、有效 pair yield、执行耗时和最终 pair 数全部记录，不以预设 pair 数掩盖无效候选比例。
如果同题没有同时满足 chosen 和 rejected 条件的两个不同候选，则丢弃该题的偏好对并记录原因，不构造伪 hard negative。

### 训练与评测

DPO 从固定的 SFT checkpoint 开始，使用全量有效偏好对训练。主实验 beta=`0.1`，并在相同初始化、偏好对、训练 token、更新步数和 adapter 配置下做 beta=`0.05`/`0.2` 敏感性对照。`3b_continue_sft` 使用相同 prompt pool、相同训练 token 预算、相同更新步数和相同初始化 checkpoint。训练完成后评测 Spider Dev 和 `bird_dev`，比较：

- SFT 与 SFT→DPO 的 TSA/Execution Accuracy。
- chosen/rejected 的 log-prob 和 reward margin。
- schema linking、JOIN、聚合和过滤错误变化。
- 输出长度、超时率和 SQL 格式回归。

没有同 token 预算的继续 SFT 对照时，只报告观测到的顺序实验差异，不把全部提升归因于 DPO 目标。

## 12. 阶段六：OPD 在线策略蒸馏

OPD 使用 SFT 3B 作为学生，7B 作为冻结教师。学生根据自己的 rollout 生成 SQL，教师对学生实际生成的 token 前缀提供 token-level 分布，学生优化蒸馏损失。

### 正式流程

1. 学生在完整 `algorithm_prompt_pool` 上按当前策略生成 rollout，每个问题每个训练轮次生成固定数量的样本。
2. 教师对对应 Prompt 和学生生成序列计算 logits 或 top-k 分布。
3. 只在 SQL completion token 上计算 masked KL 或等价蒸馏损失。
4. 固定蒸馏温度、top-k、rollout 长度、adapter 配置和更新预算。
5. 按固定 checkpoint 规则评测 Spider Dev 和 `bird_dev`。`bird_holdout` 留到全部算法和 checkpoint 选择规则冻结后统一评测。

### 工程要求

- 校验学生和教师 tokenizer、special token、chat template 与 token ID 对齐。
- 学生 rollout 必须使用当前学生 checkpoint，不能使用滞后的旧策略。
- 教师只推理，不更新参数。
- 记录 teacher/student 显存、rollout 时间、KL、SQL 执行准确率和失败类别。
- 若单张 4090 无法同时容纳学生训练和 FP16 教师，使用多卡角色分离或明确记录教师量化/CPU offload 配置，不把不同教师精度的结果混为一组。

## 13. 阶段七：GRPO 执行反馈优化

GRPO 不使用目标 SQL 作为直接监督，模型针对同一个问题生成一组候选，通过只读 SQL 执行器计算奖励。

### Reward 设计

正式训练使用两种预先定义的 reward 配置，在相同的完整 `algorithm_prompt_pool`、group size、训练 token 和优化预算下比较：

| 配置 | reward |
|---|---|
| `execution_only` | 官方执行结果等价 `+1`；可执行但结果错误 `0`；解析失败、schema 错误、超时或策略拒绝 `-0.2` |
| `execution_plus_format` | 使用 `execution_only` 分数；多条 SQL 或包含解释文字额外 `-0.1`；输出超过 512 个 completion token 后按每超出 1 个 token `-0.001` 线性扣分，阈值和系数在训练前固定 |

官方结果等价比较复用与 Spider TSA 一致的执行语义。可用测试变体时，在多个变体上计算 reward，降低单一 SQLite 数据库偶然结果造成的错误标签。奖励计算必须保存候选 SQL、各测试库执行结果、reward 分项和最终 group reward。

### 训练与评测

使用完整 `algorithm_prompt_pool`，每题生成固定 group size 为 8 的候选，固定 temperature、top-p、KL 系数和训练 token 预算。group size 8 用于降低 group-relative advantage 的方差，代价是 rollout 显存和时间增加。分别完整训练 `execution_only` 与 `execution_plus_format` 两种 reward 配置，比较 SFT、DPO、OPD 和 GRPO 的：

- 平均 reward、group 内最高 reward 和正确 SQL 比例。
- Spider Dev TSA 和 BIRD Execution Accuracy。
- 超时率、SQL 错误率和输出长度。
- reward 与正式 Execution Accuracy 的相关性。

只有执行 reward 和正式准确率同时记录，才能判断 GRPO 是否真的改善模型能力。

## 14. 阶段八：分布式训练与效率优化

### DDP 正式对照

使用正式 SFT 或 DPO 训练任务，固定模型、训练 token 数、sequence length、optimizer、learning rate、global batch 和 seed，在同一台双卡主机上运行 1 卡与 2 卡 DDP 对照。两种配置使用相同的有效 global batch 和训练 token 数。

记录：

- step time、samples/s、tokens/s 和总训练时间。
- 每卡峰值显存、GPU 利用率和 CPU 数据加载时间。
- all-reduce 通信时间、通信占比和扩展效率。
- loss、checkpoint 恢复状态和 Spider Dev TSA。

global batch 必须在不同 GPU 数下保持一致。用 `DistributedSampler` 正确处理样本分片、epoch seed、尾批和 checkpoint 保存，只有 rank 0 写公共产物。

在训练配置兼容时，对比 PyTorch SDPA 与 FlashAttention 2，固定模型、dtype、sequence length、batch 和训练 token 数，记录吞吐、峰值显存、loss 差异和最终 Dev 指标。

### DeepSpeed ZeRO

在相同训练 token、global batch 和 dtype 下比较 DDP 与 ZeRO-2。记录梯度和 optimizer state 分片带来的显存、通信和吞吐变化。若运行 ZeRO-3 或全参数训练，使用独立 manifest、checkpoint 和质量表，不与 QLoRA 结果混合。

### 分布式评测与 rollout

将 Spider/BIRD 样本按 rank 分片，GPU 负责 SQL 生成，CPU worker 负责只读执行、超时和结果缓存。每个 rank 写独立 JSONL，rank 0 合并并运行统一统计。OPD/GRPO 的 teacher、student 和 rollout 服务按 GPU 角色分配，记录权重同步和服务等待时间。

## 15. 阶段九：vLLM 推理部署与压测

将 Base、SFT、DPO、OPD 或 GRPO 的最终模型分别部署为可调用服务，保持 Prompt、tokenizer、generation config 和 SQL 后处理一致。对完整 Spider Dev 请求集和固定 BIRD 请求集进行压测。

测试并发数 1、4、16、32，记录：

- requests/s、input tokens/s、output tokens/s。
- TTFT、TPOT、p50/p95 latency。
- GPU 显存、GPU 利用率、CPU 利用率。
- 超时率、服务错误率和 SQL 质量变化。

对比 Transformers `generate` 和 vLLM 的吞吐与延迟。质量评测与服务压测分开保存，不能用 vLLM 的速度结果替代 TSA。`tensor_parallel_size` 依据模型配置和 vLLM 版本约束确定，不能只根据 GPU 数量设置。

## 16. 统一评测指标

### Spider

主指标是官方 Test Suite Accuracy，Exact Set Match 只作为结构参考，不替代执行准确率：

- All。
- Easy、Medium、Hard、Extra。

辅助指标包括 Exact Set Match、SQL 解析率、可执行率、表字段错误率、JOIN 错误率、聚合/分组错误率、过滤条件错误率、嵌套查询错误率、超时率、输出长度和推理耗时。

### BIRD

报告 BIRD 官方可用的 Execution Accuracy、效率指标和按数据库/难度分组结果。BIRD Dev 与 Holdout 分开报告，不与 Spider 分数求平均。

### 训练与系统

报告训练 loss、有效 token、训练时长、峰值显存、tokens/s、checkpoint 大小、恢复时间、通信占比和服务延迟。

## 17. 统计和错误分析

所有 Prompt、模型、训练算法比较都使用同一样本的配对结果：

- Base 与 Prompt v2 的胜、负、平样本。
- 3B 与 7B 的胜、负、平样本。
- SFT/DPO/OPD/GRPO 相对同一初始化模型的变化。

按 `db_id` 做 cluster bootstrap，计算 95% 置信区间，保留同一数据库内样本的相关性。报告每个数据库的样本数，避免少数数据库主导结论。Spider Dev 有 1,034 条样本、20 个 `db_id`，按样本量加权后的有效 cluster 数约 15.1；原始样本数本身不能证明对 3 个百分点差异有足够功效。

正式基线前在 CPU 上运行统计功效敏感性分析：基于实际 cluster 大小，对配对不一致率和 cluster 内相关性设多个假设，模拟检测 3 个百分点 TSA 差异的经验 power。完整基线的配对结果产生后，再用观测到的不一致率更新估计。当前尚无足够配对全量结果，因此项目不声明 3 个百分点差异已有足够统计功效。结果写入统计 manifest，不能看过结果后改变分组。

失败分类至少包含：

- schema linking 和字段归属。
- 表选择和无必要 JOIN。
- JOIN 条件和外键方向。
- WHERE、LIKE、NULL 和日期条件。
- 聚合、GROUP BY、HAVING 和排序。
- 子查询、集合操作和多步逻辑。
- SQL 格式、解析失败和输出截断。
- 超时、安全策略拒绝和基础设施错误。

每个错误分类保存代表性样例、Base/Prompt 或训练前后 SQL、gold SQL、执行结果和修复建议。

## 18. 项目产物

```text
outputs/
├── spider_dev_full/
│   ├── 3b_base/
│   ├── 3b_prompt_v2/
│   ├── 7b_base/
│   └── 7b_prompt_v2/
├── sft/
├── dpo/
├── opd/
├── grpo/
├── distributed/
└── vllm/

reports/
├── spider_2x2_baseline.csv
├── spider_training_comparison.csv
├── bird_generalization.csv
├── error_breakdown.csv
├── efficiency_comparison.csv
├── paired_cases.jsonl
└── final_report.md
```

每个实验目录保存预测或 checkpoint、完整配置、manifest、日志、评测输出、数据 checksum 和失败记录。生成的报告只能引用实际存在的产物。

## 19. 硬件与资源安排

### CPU 准备工作

数据下载与校验、训练/评测划分、schema 预处理、SQL 安全执行器、评测脚本、Prompt 模板、manifest、统计功效敏感性分析和报告汇总均可在 CPU 环境完成。基线入口已支持 FP16/BF16/NF4 选择，正式租卡前仍需在目标 CUDA 环境验证 FP16 模型加载与输出完整性。还需准备 BIRD 固定版本并生成 Spider 合并训练集的固定划分。SQL 执行和结果汇总依赖 CPU、内存与磁盘，建议主机至少 64GB 内存和 200GB 持久化 SSD。

### 单张 RTX 4090：质量主线

先租一张 24GB RTX 4090，顺序完成以下全量任务：

| 工作 | 单卡可行性 | 说明 |
|---|---|---|
| Spider 3B/7B × Base/Prompt 全量基线 | 可完成 | FP16、batch size 1、固定输入/输出长度；3B 和 7B 顺序运行 |
| Schema 表示消融和错误分析 | 可完成 | 完整 Spider Dev；SQL 执行与统计主要占用 CPU |
| 3B SFT 和 Continue-SFT | 可完成 | 使用完整固定划分 `sft_train` 完成既定训练周期，采用 LoRA/QLoRA |
| DPO 候选生成与训练 | 可完成 | 完整 `algorithm_prompt_pool`，每题 8 个候选；生成耗时和 SQL 执行量较大 |
| Spider 与 BIRD 全量评测 | 可完成 | BIRD holdout 等最终选择规则冻结后再统一评测 |
| GRPO 两组 reward 训练 | 可完成 | 3B LoRA/QLoRA，rollout 与更新在单卡共置；运行时间会明显长于 SFT |
| Transformers 与 vLLM 单卡对照 | 可完成 | 3B/7B 单卡服务及固定并发压测 |

7B FP16 batch size 1 通常可放入 24GB 显存，但要锁定最大输入/输出长度并记录峰值显存。若实际 schema 上下文导致 OOM，四个基线单元应统一调整精度后重跑，不能只对 7B 单独量化。

### 同机双卡 RTX 4090：系统与并行主线

质量主线完成后，再租一台同机双卡、同型号 RTX 4090 主机，完成：

| 工作 | 双卡分工 | 实验目的 |
|---|---|---|
| DDP 扩展对照 | 同一训练任务分别使用 1 卡和 2 卡 | 比较吞吐、通信开销和扩展效率 |
| DeepSpeed ZeRO-2 | 双卡共同训练，与同配置 DDP 对照 | 记录显存、通信、吞吐和 checkpoint 恢复 |
| OPD | 一卡运行 7B FP16 teacher，另一卡运行 3B student | 在不量化教师的配置下完成 teacher/student 分卡 |
| 分布式评测 | 两卡分别生成不同样本分片，CPU 执行并合并结果 | 验证分片、去重与结果汇总的完整性 |
| GRPO rollout 分离 | 一卡训练，另一卡生成候选 | 比较 rollout 与训练共置、分离的等待时间和吞吐 |
| vLLM 多副本 | 每卡一个 TP=1 服务副本 | 比较单实例与双实例并发吞吐；当前 3B/7B 不以多卡 TP 为前提 |

双卡任务必须在同一主机、相同 GPU 型号上运行。DDP 会在每张卡复制模型，显存不会合并。ZeRO-2 与 QLoRA 的兼容性依赖框架版本；建议 DDP/ZeRO-2 效率对照使用同一套 BF16 LoRA 配置，QLoRA 质量结果单独报告。

### 租赁顺序

1. 先租单张 4090，完成四组基线、SFT、DPO、GRPO、BIRD 和单卡 vLLM 结果，保存 checkpoint、配置与数据产物。
2. 再租同机双卡 4090，完成 OPD、1/2 卡 DDP、ZeRO-2、分布式评测、rollout 分离和 vLLM 双副本对照。
3. 每次租用前确认实例提供持久化磁盘或可回传完整 checkpoint、预测文件和日志。

本计划中的“全量”指运行完整 Spider Dev、完整固定 `sft_train` 或完整 `algorithm_prompt_pool`。训练方法采用 LoRA/QLoRA adapter。若增加 3B 全参数微调，需要另设 ZeRO-3/FSDP 实验并单独测算优化器状态和显存，当前质量主线使用 adapter 微调。

### 资源记录

每一阶段记录 GPU 小时、峰值显存、主机内存、CPU 利用率、磁盘占用、模型下载和 checkpoint 大小。训练与推理成本按完整数据和完整运行报告。

## 20. 风险与实验控制

| 风险 | 控制方式 | 需要保留的证据 |
|---|---|---|
| Prompt 与模型规模效果混淆 | 完成 3B/7B × Base/Prompt v2 四组完整 Spider Dev 对照，统一 dtype、schema、tokenizer 和生成配置 | 四组 manifest、paired cases 和 TSA |
| Schema 内容与 Prompt 指令混淆 | 基线后单独做 schema 表示消融，固定提示词和模型，只改变 schema 信息量 | schema checksum、token 长度、输入截断率和每组预测 |
| SFT 与 Dev 数据污染 | Spider Train 与 Dev 按原始数据隔离，训练样本 ID 和 Dev 样本 ID 做去重检查 | 划分 manifest、样本 ID 和 checksum |
| DPO 提升来自额外训练量 | 加入相同初始化、相同 prompts、相同训练 token 和更新预算的 Continue-SFT 对照 | DPO/Continue-SFT 训练 token、loss、时长和 Dev/BIRD 指标 |
| DPO 偏好标签质量差 | 优先选取执行成功但语义错误的 hard negative，过滤相同 SQL 和执行结果等价对 | 每对 chosen/rejected、执行结果、错误类别和过滤原因 |
| BIRD holdout 泄漏 | 按 `db_id` 固定划分 `bird_dev` 和 `bird_holdout`，holdout 在所有选择规则冻结后统一评测 | 不重叠 db_id 清单、seed、checksum 和最终一次评测记录 |
| 中断运行伪装成全量结果 | `.partial` 输出、行数/内容/index 校验和 per-run manifest 的 `incomplete` 状态共同控制发布 | expected/completed rows、index checksum、失败状态和残留 partial 文件 |
| Sandbox 与官方 TSA 口径混淆 | 本地沙箱只用于候选数据构造和安全边界验证，官方 TSA 使用官方 evaluator | 两种执行流程、数据库版本和结果分别归档 |
| GRPO 奖励投机 | 分项保存正确性、格式、执行错误、超时和长度 reward，并计算 reward 与 TSA 的关联 | 每条 rollout、执行结果、reward 分项和正式 Dev 结果 |
| OPD tokenizer 或策略错位 | 固定校验 tokenizer、special tokens、chat template、rollout policy 和权重同步 | 对齐报告、policy revision、KL mask 和教师/学生配置 |
| 多卡结果不可比 | 固定训练 token、有效 global batch、优化器、学习率和 sampler 口径 | per-rank 日志、全局 loss、吞吐、通信和恢复记录 |
| vLLM 输出质量改变 | 同模型、Prompt、采样参数和请求集对比 Transformers 与 vLLM，并分别报告质量和服务效率 | SQL 预测差异、TSA、吞吐、延迟和失败率 |

## 21. 阶段完成条件

### 质量主线

1. 3B/7B × Base/Prompt v2 的 Spider Dev 全量基线完成。
2. 完整固定划分 `sft_train` 的 3B QLoRA-SFT 完成，并完成 Spider/BIRD 开发集评测。
3. DPO 偏好对来自真实 SQL 执行结果，DPO 训练和评测完成。
4. OPD 完成学生 rollout、教师 token 分布、训练和评测闭环。
5. GRPO 完成执行 reward、训练、评测和 reward-accuracy 分析。
6. BIRD Dev 与冻结后的 Holdout 结果均已归档。

### 系统主线

1. DDP 1/2 卡训练效率对照完成。
2. DeepSpeed ZeRO 训练、恢复和质量对照完成。
3. 分布式评测或 rollout 分片完成，结果可合并且不丢样本。
4. Transformers 与 vLLM 的吞吐、延迟和质量对照完成。

## 22. 执行顺序

1. 锁定数据、模型 revision、Prompt、依赖、评测数据库和安全执行器。
2. 完成四组全量基线和 Prompt/模型规模配对分析。
3. 完成 schema 表示消融，锁定后续训练使用的 schema 和 Prompt。
4. 用完整固定划分 `sft_train` 完成 QLoRA-SFT，并运行 Spider/BIRD 开发集评测。
5. 运行 Continue-SFT 对照，随后构造全量 DPO 偏好数据并完成 DPO。
6. 在固定 SFT checkpoint 上完成 OPD 和 GRPO，分别评测质量与 reward。
7. 冻结模型选择规则后，对 BIRD holdout 做统一最终评测。
8. 对正式 SFT/DPO 任务完成 DDP、DeepSpeed、FlashAttention 和分布式评测效率分析。
9. 部署各阶段最终模型，完成 vLLM 服务压测和质量回归检查。
10. 汇总质量、稳定性、训练效率、推理效率和失败案例，形成面试项目报告。

任一阶段失败时保留完整日志、配置和失败样本，修复后从该阶段重新运行。不同数据、精度、模型 revision 或 evaluator 的结果不能拼接成同一张对照表。
