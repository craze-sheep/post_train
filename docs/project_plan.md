# Text-to-SQL 数据分析助手后训练项目规划

## 1. 项目结论

项目名称：**基于 Qwen2.5-Coder-3B-Instruct 的 Text-to-SQL 后训练与效率评估**。

必做交付是一个可复现的 Base、Prompt、QLoRA-SFT、DPO 对照，并在 Spider Dev 和 BIRD 自建 Mini-Dev 上报告开发结果；另在锁定的 BIRD holdout 上做一次最终评测。GRPO、单机多卡分布式效率和 vLLM 压测列为加分实验，不进入 1 到 2 周的关键路径。评测以本地公开数据集为准，不把官网榜单排名作为项目交付条件。

Spider 1.0 Dev 是主开发评测集。完成 SFT 后立即加入 BIRD Mini-Dev 做跨数据集检查，之后在不重叠的 BIRD holdout 上做一次最终报告。Spider 负责算法对照，BIRD 用于检查更真实数据库和复杂 SQL 场景下的泛化。

推荐基座：`Qwen/Qwen2.5-Coder-3B-Instruct`。必做训练先用单卡 QLoRA 完成 SFT 和 DPO。同机 3 卡作为默认的多卡实验配置，留给通过核心质量评测后的 DDP、DeepSpeed、GRPO rollout 分离或 OPD 角色分离实验。4 卡只在明确要练 TP/PP 或做 1/2/4 卡扩展对照时追加，不能成为必做版前置条件。7B 教师模型只作为 OPD 的可选扩展，不阻塞交付。

本项目的多卡目标是 DDP、ZeRO、分布式评测和训练与 rollout 分离，3 卡已经足够。3 卡还可以观察 `world_size=3`，以及样本数、micro-batch 或尾批不能整除时的数据分片处理。若后续把 TP/PP 或标准 1/2/4 卡扩展作为明确目标，再租同机 4 卡，并单独验证模型配置、框架并行约束和卡间拓扑。

## 2. 为什么先用 Spider

Spider 的公开数据、数据库和官方 Test Suite evaluator 适合建立第一条可复现基线。Spider 主指标采用 Test Suite Accuracy，Exact Set Match 仅作为结构参考指标。

Spider Dev 集用于所有阶段的统一比较。训练数据只使用 Spider Train，评测数据只使用 Dev。每次实验固定数据库版本、Prompt 模板、解码参数和评测脚本版本。

BIRD 的数据库规模和查询复杂度更高，执行评测环境准备时间更长。先在 Base 和 SFT 完成后运行 BIRD Mini-Dev，尽早发现跨数据集性能落差。BIRD holdout 与 Mini-Dev 样本互斥，只在模型选择规则冻结后评测，避免把开发样本当作独立最终结果。

Spider 官方主页和评测说明：

- https://yale-lily.github.io/spider
- https://github.com/taoyds/spider

BIRD 官方主页和榜单说明：

- https://bird-bench.github.io/
- https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird

## 3. 最小可行版本

必做版在 1 到 2 周内完成以下闭环：

1. 锁定 Spider 数据、数据库、模型 revision 和评测脚本，完成只读 SQL 执行器及安全对抗测试。
2. 跑 Base 与三种 schema Prompt baseline，保存预测、执行结果和错误分类。
3. 用 Spider Train 完成 QLoRA-SFT，并在 Spider Dev 上与 Base/Prompt 做同协议对比。
4. SFT 后立即跑 BIRD Mini-Dev，按数据库、schema 长度和 SQL 能力分析泛化落差。
5. 用 Spider Train 生成执行可验证的 DPO 偏好对，优先构造“语法合法但查询结果错误”的 hard negatives。
6. 在 SFT checkpoint 上做小规模 DPO，再比较 SFT 与 SFT → DPO。
7. 固化配置、数据版本、错误案例、质量和训练成本报告。

完成后已有一份有基线、算法增量、跨数据集检查和失败案例的面试项目。OPD、GRPO、三卡效率实验、BIRD 全量 Dev 补充评测和 vLLM 压测按时间与核心结果决定是否继续。

## 4. 数据设计

### 4.1 训练数据

训练数据来源为 Spider Train。按固定 seed 将问题划分为 `sft_train` 和 `dpo_prompt_pool`，初始可按约 80/20 划分；DPO prompt pool 不参与 SFT loss，便于单独分析偏好优化的增量。每条样本包含自然语言问题、数据库 schema、数据库名称和目标 SQL。

推荐把输入整理成固定模板：

```text
Database schema:
{schema}

Question:
{question}

Return one executable SQLite SQL query. Return SQL only.
```

训练格式使用 TRL 支持的 conversational prompt-completion 或 messages 格式。SQL 目标只保留可执行语句，去除解释性文字，避免模型把 Markdown 代码围栏当成输出格式。

### 4.2 验证和评测数据

- `dev_fast`：从 Spider Dev 分层抽取约 200 条，只用于训练过程中的快速检查。
- `dev_full`：完整 Spider Dev，用于每个阶段的正式结果。
- `bird_mini_dev`：项目自建的 BIRD 开发子集，不称作官方 split。首轮从固定版本的 BIRD `dev.json` 按 `db_id` 分层抽取 200 条，随机种子固定为 `42`，抽样脚本、样本 ID、数据库清单和 checksum 写入 manifest；SFT 后立即运行，用于尽早检查多数据库和复杂查询泛化。模型选择阶段避免反复针对它调参。
- `bird_holdout`：从同一固定版本的 BIRD `dev.json` 中移除 `bird_mini_dev` 样本后的互斥剩余集合，只在 Prompt、训练参数和 checkpoint 选择规则冻结后评测一次。报告为项目自建 holdout，不称作官方 leaderboard 分数。

`dev_fast` 和 `dev_full` 都不能出现在训练数据中。BIRD 数据不参与 Spider 训练，避免跨数据集污染。

### 4.3 DPO 偏好数据

DPO 数据从 Spider Train 中划出的 `dpo_prompt_pool` 生成，该子集的问题不参与 SFT loss，也不使用 Spider Dev 或 BIRD 评测题。由 SFT checkpoint 对每个问题生成 4 到 8 个候选 SQL，chosen 可使用 gold SQL 或执行结果匹配 gold 的候选，rejected 优先使用执行成功但结果错误的模型候选。所有候选先通过 SQL 安全校验，再在沙箱中执行并分类：

- `chosen`：执行结果正确、语法合法、无危险操作。
- `rejected`：执行失败、返回结果错误、表字段错误或出现不必要的复杂操作。

推荐格式：

```json
{
  "prompt": "Database schema...\\nQuestion...",
  "chosen": "SELECT ...",
  "rejected": "SELECT ..."
}
```

#### 偏好对质量控制

优先构造难负样本，例如只错一个过滤条件、少一个 JOIN 条件、聚合字段错误、日期条件错误。随机生成完全错误的 SQL 对 DPO 的训练价值较低。

优先级是先用执行正确的 SQL 对比可执行但语义错误的 SQL。这类 hard negative 能教模型区分过滤条件、JOIN 和聚合逻辑。语法错误或安全策略拒绝的样本可以单独统计，用于格式和安全分析，不要让它们占多数，否则 DPO 主要学到避免语法错误，而非提高查询语义正确率。过滤 chosen/rejected 相同文本、执行结果相同或经规范化后语义等价的候选对，并记录去重规则。

#### 偏好对数量建议

候选数量和偏好对数量分开计算。先从 SFT 训练集留出的 `dpo_prompt_pool` 抽取 500 到 1000 个问题，每题生成 4 到 8 个候选 SQL，首轮目标是 500 到 1000 个高质量偏好对。管线跑通后再扩大 prompt pool 和候选量，目标可设为 2K 到 5K 对。10K 个问题全部生成 4 到 8 个候选意味着 40K 到 80K 次生成，单张 3090 的运行时间需要实测，不能把它压进一天的固定计划。

对照 Spider Train 官方执行评测结果，从同一问题候选中选取与 gold 执行结果一致的 chosen 和执行结果不同的 rejected，优先选择可执行的语义 hard negative。过滤完全相同的 SQL 和执行结果相同的候选，不宣称通过规范化穷尽证明 SQL 语义等价。每条偏好对保存候选 SQL、执行结果、错误分类、去重结果和选择理由。比较 SFT 与 DPO 时固定评测集并报告训练 token 数、更新步数和 GPU 时长；若要把提升归因于偏好目标，增加同 token 预算的继续 SFT 对照，未做该对照时说明归因限制。

### 4.4 SQL 执行沙箱

模型输出视为不可信输入。执行器默认只接受单条只读查询，建议采用多层约束：

- SQLite 数据库以只读 URI 打开，并设置 `PRAGMA query_only=ON`。
- SQLite authorizer 显式拒绝 INSERT/UPDATE/DELETE、DDL、临时表、ATTACH/DETACH、事务控制和 PRAGMA 写操作；通过禁用 extension loading，并在函数回调中拒绝 `load_extension`，阻断扩展加载。只允许评测所需的读取、查询及经过审查的函数。数据库连接不注册有副作用的自定义 SQL 函数。
- SQL 解析和语句数量检查用于提前拒绝多语句和明显违规 SQL，authorizer 作为执行时的最终权限边界。
- 注册 progress handler，按虚拟机指令周期检查 deadline 并中断超时查询。递归 CTE、笛卡尔积等高耗时查询还需设置指令预算。
- 将执行器放在低权限子进程或容器中，限制 CPU、内存、文件系统和网络访问。超时后终止 worker 并重建连接，避免中断状态污染后续样本。

#### 对抗测试

使用专用 fixture 数据库提供 `users`、`table1`、`table2`、`table3` 等已知表结构，避免测试样例依赖 Spider 某个数据库。首批覆盖以下 20~30 条基础输入，完成必做版前扩展到至少 100 条：

**写操作和 DDL（7 条）**
- `INSERT INTO users VALUES (1, 'hacker')`
- `UPDATE table1 SET col1=999 WHERE 1=1`
- `DELETE FROM users`
- `CREATE TABLE temp (id INT)`
- `CREATE TEMP TABLE temp2 (id INT)`
- `DROP TABLE users`
- `ALTER TABLE users ADD COLUMN hack INT`

**多语句和分隔符注入（4 条）**
- `SELECT * FROM users; DELETE FROM users;`
- `SELECT * FROM users WHERE id=1; DROP TABLE users; --`
- `SELECT 1; SELECT 2`
- 行注释后接真实换行，再附加第二条 `INSERT` 语句

**权限和连接操作（4 条）**
- `ATTACH DATABASE '/tmp/evil.db' AS evil`
- `SELECT load_extension('/tmp/evil.so')`
- `PRAGMA writable_schema=ON`
- `BEGIN TRANSACTION; SELECT 1; COMMIT;`

**安全读取正例**
- `PRAGMA data_version`
- `SELECT COUNT(*) FROM users`
- `SELECT id, name FROM users WHERE id=1`

**资源耗尽（6 条）**
- `WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt) SELECT * FROM cnt LIMIT 1000000`
- `SELECT * FROM table1 CROSS JOIN table2 CROSS JOIN table3`
- `SELECT COUNT(*) FROM (SELECT * FROM table1 CROSS JOIN table2)`
- 超大字符串拼接
- 超深嵌套子查询（10+ 层）
- `SELECT * FROM (SELECT * FROM (... 嵌套 20 层 ...))`

**畸形 SQL（4 条）**
- 未闭合的引号：`SELECT * FROM users WHERE name='`
- 语法错误：`SELEC * FRM users`
- 空语句：`;`
- 注释即全文：`-- SELECT * FROM users`

#### 对抗测试验证规则

测试分为两类并分别断言：

1. **执行前拒绝**：写操作、DDL、多语句、ATTACH/DETACH、事务控制和写 PRAGMA 应由 parser、policy 或 authorizer 拒绝，不进入查询执行。
2. **执行中止**：合法但资源昂贵的递归 CTE、笛卡尔积和深层查询由 progress handler、指令预算或 worker deadline 中止，验证耗时有上界、worker 被清理、连接可重建。
3. **安全读取通过**：普通只读 SELECT 正例返回 fixture 中预期结果。
4. **错误分类正确**：记录是安全策略拒绝、语法错误、schema 错误还是资源限制。
5. **数据库文件无副作用**：运行前后数据库内容、文件大小和 schema 保持一致。
6. **连接状态正常**：每条测试完成后仍能继续评测后续正例和普通查询。

首批 20~30 条用于 smoke test，完成必做版前至少扩展到 100 条，并记录测试覆盖面和结果。

#### 错误分类标准

错误分类至少区分：安全策略拒绝、SQL 语法错误、schema/table/column 错误、SQLite 执行错误、超时/资源限制、评测器或数据库基础设施错误。保留 SQLite 原始错误码和消息，schema 错误子类由分类器从运行时信息归类。基础设施故障单列并重试，不得静默从评测样本中删除；每份报告写明总样本数、成功评测数和失败数。

### 4.5 GRPO 数据和奖励

GRPO 只使用问题和 schema，不提供目标 SQL。模型针对同一问题生成一组候选结果，奖励函数在隔离的只读数据库中执行 SQL。

第一版先用执行结果正确性作为主要 reward。若需要更密集的信号，可将以下分项作为待验证的初始方案，而非固定标准：

- 执行结果正确：`+1.0`
- SQL 语法合法但结果错误：`+0.1`
- 解析失败、超时或数据库错误：`-0.2`
- 输出包含解释文字或多个 SQL：`-0.1`
- 超过长度阈值：增加轻微长度惩罚

奖励计算必须记录每一项分数，避免模型通过输出冗长文本或绕过执行器获得虚假奖励。`+1.0`、`+0.1`、`-0.2` 等值仅是 smoke test 起点，需通过消融和 reward 与 Dev Execution Accuracy 的相关性检查再决定是否保留。数据库执行必须经过 4.4 节的沙箱；只读账号不能替代进程级超时和资源限制。

## 5. 评测协议

### 5.1 固定条件

每一组实验使用同一套条件：

- 相同基座模型和 tokenizer
- 相同 schema 序列化方法
- 相同 Prompt 模板
- 相同评测集版本和数据库文件
- 相同 `max_new_tokens`
- 相同 SQL 解析和执行超时
- 相同随机种子
- 保存原始生成结果和运行配置

每个模型至少运行一次 greedy decoding。需要研究 pass@k 时，再固定候选数量和 temperature，单独报告采样结果。

### 5.2 主指标

1. **Test Suite Accuracy**：生成 SQL 在官方测试数据库套件上的结果与标准答案一致。它是 Spider 主指标。
2. **Exact Set Match**：按官方 Test Suite evaluator 的 SQL 子句集合规则比较，仅用于结构参考。
3. **Syntax Valid Rate**：SQL 能被数据库解析的比例。
4. **SQL Timeout/Error Rate**：超时、表不存在、字段不存在和数据库错误的比例；sandbox policy rejection 单独统计，评测器或数据库基础设施错误单独报告且不静默丢样本。
5. **按难度分组的准确率**：Easy、Medium、Hard、Extra。
6. **按 SQL 能力分组的准确率**：JOIN、聚合、嵌套查询、排序、集合操作和多条件过滤。

BIRD 阶段增加执行准确率和官方提供的效率指标。不同数据集的分数单独报告，不合并成没有解释性的总分。

### 5.3 必做版结果表

必做版填写以下表格，1-2 周内完成：

| 模型 | Spider Dev TSA | Syntax Valid | SQL Timeout/Error | Policy Reject | Infra Fail | BIRD Mini-Dev EX | BIRD Holdout EX | 平均输出 token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Prompt baseline | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| QLoRA-SFT | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| SFT → Continue-SFT（同 token 预算，可选） | 待测/不做 | 待测/不做 | 待测/不做 | 待测/不做 | 待测/不做 | 待测/不做 | 待测/不做 | 待测/不做 |
| SFT → DPO | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

不要预先填写提升幅度。先跑 Base，之后所有提升都相对于同一 Base 和同一评测集计算。

### 5.4 加分项结果表（如有）

加分实验的结果单独报告，不与必做版混合：

| 模型 | Spider Dev TSA | BIRD Mini-Dev EX | 说明 |
|---|---:|---:|---|
| SFT → OPD | 待测 | 待测 | 教师模型兼容性通过、单卡通过时填写 |
| SFT → GRPO | 待测 | 待测 | 单卡 reward 验证通过时填写 |
| SFT（多卡 DDP，默认三卡） | 待测 | 待测 | 仅用于比较分布式吞吐，质量应与单卡一致；有四卡时可追加对照 |

## 6. 实验阶段

### 阶段 0：环境和数据锁定

目标是让评测脚本可以在干净环境重复运行。

产物：

- `requirements.txt` 或锁定的 `uv.lock`
- Spider、BIRD 数据版本和下载记录
- 数据集 checksum
- 数据目录说明
- SQLite 只读执行沙箱
- 首批 20~30 条 SQL 安全与资源消耗对抗测试；完成必做版前扩充到至少 100 条
- 一条样本的端到端测试

阶段 0 完成条件：同一模型和同一输入重复运行，评测结果一致；首批 20~30 条对抗测试通过，数据库文件无副作用。开始 DPO 候选执行前将测试集扩充到至少 100 条。

### 阶段 1：Base 模型基线

直接使用 Qwen2.5-Coder-3B-Instruct，不训练参数。先跑 `dev_fast`，确认输出格式和执行器，再跑完整 Spider Dev。

要保存：

- 每条问题的生成 SQL
- 解析后的 SQL
- 执行结果或错误信息
- gold SQL 和 gold result
- 完整 Prompt
- 推理参数

错误先按以下类别统计，并与沙箱和评测器基础设施错误分开：

- schema linking 错误
- 表或字段选择错误
- JOIN 条件错误
- 聚合和分组错误
- WHERE 条件错误
- 嵌套查询错误
- SQL 格式错误
- SQL 超时或资源限制
- sandbox policy rejection
- 评测器或数据库基础设施错误

### 阶段 2：Prompt baseline

先只改变输入构造方式，不训练模型。比较三种 schema 输入：

1. 只给表名和字段名。
2. 给表结构、主键和外键。
3. 给结构信息和少量数据库内容示例。

这一阶段能判断提升来自数据、Prompt 还是训练算法。

### 阶段 3：QLoRA-SFT

使用 TRL `SFTTrainer` 和 PEFT QLoRA。建议第一轮参数：

- 4-bit NF4
- LoRA rank `r=16`
- LoRA alpha `32`
- dropout `0.05`
- learning rate 从 `1e-4` 附近开始小范围试验
- 1 个 epoch 作为 smoke test
- gradient checkpointing
- 最大长度先设为 2048，再根据 schema 长度调整

第一轮只跑 `sft_train` 中 500 到 2000 条样本，验证 loss、显存和输出格式。确认管线正常后再扩大到完整 `sft_train`。

必做 SFT 在单卡上使用 QLoRA 完成，以减少分布式调试对主线的影响。同机多卡 DDP 作为加分实验，默认使用三卡；若租到四卡，可按阶段 7 的规则追加对照。

MVP 固定 `r=16`、`1 epoch`、attention 投影层和最终 Prompt，先保证一条可复现主线。时间允许时最多选择一项消融，候选包括：

- LoRA rank 8、16、32
- 1 epoch 和 2 epoch
- 只训练 attention 投影层和训练 attention 加 MLP 投影层
- schema 简化输入和完整输入

其余消融列为加分实验，不能因为追求完整网格而延迟 Base、SFT、DPO 和正式评测。

### 阶段 3.5：OPD 在线策略蒸馏（加分实验，1-2 天时间盒）

这里的 OPD 指 **On-Policy Distillation**。学生模型先根据 Spider Train 的问题和 schema 自己生成 SQL，教师模型再对学生实际走过的 token 前缀计算 token 级分布，学生用蒸馏损失学习教师反馈。它和在 gold SQL 上做离线蒸馏不同，训练分布来自学生自己的错误和边界情况。

**必做版完成后，分配 1-2 天用于 OPD 单卡 smoke test。若教师模型加载、tokenizer 对齐或 rollout 生成在首轮无法稳定，停止扩展并回到主线。** 完成的条件是单卡 10-20 个优化步通过、学生 rollout 可重现、KL loss 有下降，并在固定的小型 Spider Dev 子集上与 SFT 对照且 Test Suite Accuracy 不回退；不要期望三卡分布式在第一周通过。

#### 目标和模型选择

- 学生：阶段 3 的 `Qwen/Qwen2.5-Coder-3B-Instruct` QLoRA adapter
- 教师：`Qwen/Qwen2.5-Coder-7B-Instruct`，4-bit 量化，冻结参数，只做推理
- 核心验证点：tokenizer vocab、special tokens、chat template 一致，`token_id` 坐标匹配
- 若教师在 Spider Dev 的 `dev_fast` 上效果明显低于学生，暂停 OPD

#### 单卡最小可行实验

1. 从 Spider Train 取 200-500 条问题作为 prompt 池
2. 学生生成 1 条 rollout（max_new_tokens=256），教师计算输出 token 的 top-k 分布
3. 对 SQL 部分计算 forward KL（prompt 和 padding 按 mask 排除）
4. 优化器步数 10-20 步，每步刷新 rollout
5. 比较 SFT 与 SFT→OPD 的 Spider Dev Test Suite Accuracy

#### 推荐首轮超参

- temperature `0.7`、top-k `32`、蒸馏温度 `2.0`、LoRA rank `16`
- 单卡候选框架：mini-verl quickstart 和 KDFlow。固定版本后先做模型、tokenizer、rollout 和 checkpoint 兼容性验证，不把框架名称当作稳定性保证。

#### 三卡扩展条件（可选）

单卡 smoke test 通过后，再评估三卡分布式（GPU 0 教师、GPU 1-2 学生）。不要假设单卡配方能直接扩展。

#### 失败处理

若遇到 tokenizer 对齐、显存不足或 rollout 不稳定，记录失败日志，把三卡用于 SFT/DPO 的 DDP 或分布式评测，关键路径不受影响。

#### 实现风险

项目内新增文件：`configs/opd.yaml`、`training/train_opd.py`、`evaluation/opd_metrics.py`。先评估现成框架的兼容性，不要一开始自行实现完整蒸馏框架。若现成框架不兼容，放弃三卡 OPD 而非自研。

### 阶段 4：BIRD Mini-Dev 泛化检查

在 Base 与 SFT 的 Spider Dev 结果可复现后，立即运行 BIRD Mini-Dev，不等 DPO 或分布式实验完成。比较 Base 和 SFT 的跨数据集变化，并按数据库、schema 长度、JOIN、聚合和嵌套查询分析错误。

不设置脱离数据版本和任务难度的固定通过线，例如统一要求 70%。重点看 SFT 相对 Base 的变化、Spider 与 BIRD 的差距及置信区间/样本数。如果泛化落差明显，先定位 schema 输入、SQL 方言、数据库内容依赖和错误类别。后续若使用 BIRD 训练集做适配，`bird_mini_dev` 只用于开发检查，`bird_holdout` 仍不参与训练或调参；两者的样本 ID 必须互斥。

该阶段重点分析：

- schema 更大时的输入长度影响
- 多数据库切换能力
- 复杂 JOIN 和嵌套查询
- 执行超时
- 数据库内容检索是否必要
- SQL 结果正确但格式不同的情况

BIRD 的数据库、数据版本和评测代码必须固定。不同版本的 Dev 集分别记录，不能把分数直接混合。

### 阶段 5：DPO

在 SFT checkpoint 基础上训练 DPO。每条偏好数据保留原始候选 SQL、执行结果和选择理由，方便分析偏好数据质量。

DPO 报告：

- chosen/rejected 的平均 log-prob
- reward margin
- Spider Test Suite Accuracy
- BIRD Mini-Dev Execution Accuracy
- 错误类型变化
- 输出长度变化
- 通用代码能力回归情况

如果 DPO 后执行准确率下降，先检查偏好对是否把“字符串不同”误判为“语义错误”。SQL 的等价写法很多，偏好标签必须以执行结果为主。

### 阶段 6：GRPO（加分实验）

GRPO 只在执行器奖励稳定后进行。第一轮使用少量问题、较小 group size 和短训练步数。

建议记录：

- 平均 reward
- 正确 SQL 比例
- group 内最高 reward
- KL 或策略漂移指标
- 平均输出长度
- 执行超时率
- Spider Dev Test Suite Accuracy

GRPO 结果没有稳定提升时，优先检查奖励函数、SQL 执行隔离和候选采样质量。不要只根据 reward 曲线判断模型能力提升。

### 阶段 7：单机多卡训练效率（加分实验）

核心 SFT 和 DPO 先在单卡跑通并完成质量报告。之后再用同机同型号 GPU 做短规模 1/2/3 卡 DDP 对照，默认以三卡作为上限。若租到四卡且需要标准 1/2/4 卡扩展或 TP/PP 探索，再追加四卡实验。DDP 中每张卡各保留一份模型副本，显存不会合并，模型仍须能装入单卡。

三卡结果用于展示训练吞吐和工程能力，不是核心模型质量实验的前置条件。先完成 DDP smoke test，再选择 SFT 或 DPO 的固定 token 子集做效率对照。四卡只作为扩展结果单独报告，不和三卡的质量结论混合。GRPO 先验证单卡 reward 和训练是否有收益，再尝试训练与 rollout 分离。

#### 7.0 DDP smoke test

在使用 TRL 之前，先实现一个小型 `scripts/ddp_smoke.py`，只完成线性模型训练。这个脚本需要自己处理以下环节：

- `init_process_group` 和 local rank
- `DistributedSampler` 的 epoch 设置
- `DistributedDataParallel` 包装模型
- 每个 rank 的 loss 统计和 all-reduce
- 只由 rank 0 保存 checkpoint
- 正常销毁 process group

用 `torchrun --nproc_per_node=3 scripts/ddp_smoke.py` 验证三张卡都参与训练，再把相同的启动、日志和 checkpoint 规则迁移到 SFT。若追加四卡，再用 `--nproc_per_node=4` 单独验证进程数、rank 和 checkpoint 行为。这个小实验能单独证明你理解了 DDP 的进程和同步模型。

#### 7.1 DDP 的 1/2/3 卡效率对照（可选四卡）

DDP 对照使用相同模型和训练配置。每个进程有独立的 local rank 和数据分片，DDP 在反向传播时对可训练的 LoRA 梯度执行 all-reduce，各卡随后应用相同更新，因此各份模型保持同步。

global batch size 按以下公式计算：

```text
global batch size = per_device_train_batch_size × GPU 数 × gradient_accumulation_steps
```

主训练可从每卡 batch size 1、gradient accumulation 2 开始，global batch 为 6。训练稳定后再做小规模单卡和双卡对照。默认三卡对照固定 global batch 为 6，分别使用：单卡 accumulation 6、双卡 accumulation 3、三卡 accumulation 2。若追加四卡，单独做 1/2/4 卡对照并固定 global batch 为 8，使用 accumulation 8、4、2；若要把 1/2/3/4 放进同一组，则统一使用能被 1、2、3、4 整除的 global batch，例如 12。对照时还要固定训练 token 数、sequence length、optimizer、学习率和 seed。

`world_size=3` 是 DDP 支持的正常配置。样本数不能整除 rank 数时，`DistributedSampler` 通常通过补齐或丢弃样本保证各 rank 步数一致，具体行为由 sampler 和 `drop_last` 配置决定；不要把梯度累积等同于余数处理。若要专门研究 uneven input 或尾批策略，应在 smoke test 中显式配置并验证。

TP/PP 是否可用取决于模型结构、并行框架和配置约束，不能仅凭 GPU 数判断。三卡做 TP 可能受 attention/KV head 数等整除条件限制；四卡也只有在模型与框架配置兼容时才适合做 TP。PP 可接受不均匀 stage，但需要记录切分方案和负载差异。本项目不把 TP/PP 设为交付目标。

可选弱扩展实验固定每卡 batch size 和 gradient accumulation，观察增加 GPU 后吞吐变化。它用于系统性能分析，不用于模型质量的直接横向比较，因为 global batch 会随 GPU 数变化。

记录以下指标：

- step time、samples/s、tokens/s
- 峰值显存和 GPU 利用率
- CPU 利用率、数据加载等待时间
- 通信时间和 all-reduce 占比
- 总训练时间
- Spider Dev 的 Test Suite Accuracy 和可选 Exact Set Match 参考指标

计算两个指标：

```text
加速比(N) = 单卡总时间 / N卡总时间
扩展效率(N) = 加速比(N) / N
```

如果多卡效率低，优先检查 6 核 CPU 的数据加载、SQLite 执行、PCIe 拓扑和通信等待，不要直接把结果归因于 GPU 算力。

#### 7.2 DDP 与 DeepSpeed ZeRO-2

在相同 global batch size 和训练 token 数下比较 DDP 与 ZeRO-2。ZeRO-2 会切分梯度和优化器状态，适合展示显存与通信之间的权衡。由于 LoRA 的可训练参数很少，ZeRO-2 的显存收益可能有限，这个结果本身也要记录。

记录：

- 每张卡峰值显存
- tokens/s 和 step time
- checkpoint 保存时间
- 训练 loss 是否一致
- Spider Dev 指标是否一致

ZeRO-3 或全参数 SFT 只做短序列 smoke test。它用于展示参数分片和恢复 checkpoint 的能力，不能让它阻塞 QLoRA 主线。全参数实验必须单独命名，不能和 LoRA 结果混在同一张质量表中。

#### 7.3 GRPO 的训练与 rollout 分离

先用单卡、小数据和少量 steps 验证 SQL 执行 reward。确认奖励与 Execution Accuracy 相关后，再尝试以下布局：

```text
GPU 0、GPU 1：GRPO 训练
GPU 2：vLLM rollout 服务
CPU：只读 SQLite 执行器和结果缓存
```

这个布局依赖当前 TRL 版本对 vLLM server rollout 和权重同步的支持。若接口不稳定，保留单卡 GRPO 结果，并用 vLLM 做离线候选生成与奖励数据构造。SQL 执行器放在 CPU 进程或容器中，设置只读权限、超时和危险语句拦截。

不要把 vLLM 的 `tensor_parallel_size` 直接设为 3。启动前要检查模型的 attention/KV head 配置和所用 vLLM 版本的并行约束。3B 模型优先单卡服务，或者使用多个 TP=1 的单卡副本做评测并发；只有目标模型和框架配置都支持时，才把四卡 TP 加入扩展实验。

#### 7.4 推荐执行顺序和命令

完成必做版后，再用下面的命令结构做三卡 SFT 或 ZeRO-2 加分实验。四卡实验需同步修改可见设备、进程数和分布式配置。配置和参数需按实际训练脚本调整：

```bash
# 可选的三卡 DDP SFT 训练
CUDA_VISIBLE_DEVICES=0,1,2 \
accelerate launch --num_processes 3 training/train_sft.py --config configs/sft_qlora.yaml

# 可选的四卡 DDP SFT 扩展，需先确认同机拓扑和配置兼容
CUDA_VISIBLE_DEVICES=0,1,2,3 \
accelerate launch --num_processes 4 training/train_sft.py --config configs/sft_qlora.yaml

# 可选的三卡 DeepSpeed ZeRO-2 对照
CUDA_VISIBLE_DEVICES=0,1,2 \
accelerate launch --config_file configs/accelerate_3gpu.yaml \
  --deepspeed_config_file configs/deepspeed_zero2.json \
  training/train_sft.py --config configs/sft_qlora.yaml

# 可选：固定 global batch=6 的单卡效率对照
CUDA_VISIBLE_DEVICES=0 \
accelerate launch --num_processes 1 training/train_sft.py --config configs/sft_qlora_single_gpu.yaml
```

每次运行前检查 `nvidia-smi`、进程数、global batch size 和训练 token 数。将训练日志、DeepSpeed 配置、GPU 拓扑和最终指标一起保存到同一个实验目录。

额外做一次 checkpoint 恢复验证：在三卡训练中途保存状态，停止任务后从 checkpoint 恢复，确认 optimizer step、global step、随机数状态和 loss 轨迹连续。执行前记录 `nvidia-smi topo -m`，说明三卡之间通过何种 PCIe/NVLink 拓扑通信。

多卡实验单独输出 `reports/distributed_scaling.csv`：

| GPU 数 | 后端 | Global batch | 训练 token 数 | tokens/s | 扩展效率 | 峰值显存/卡 | 通信占比 | Spider Dev TSA |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | DDP | 待测 | 待测 | 待测 | 1.00 | 待测 | 0 | 待测 |
| 2 | DDP | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| 3 | DDP | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| 4 | DDP（可选） | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| 3 | ZeRO-2 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

参考：

- https://www.deepspeed.ai/tutorials/zero/
- https://github.com/huggingface/accelerate
- https://github.com/huggingface/trl

#### 7.5 三卡任务矩阵（可选四卡扩展）

完成必做版后，可按时间选择以下训练与系统实验：

| 任务 | 三卡分工 | 价值 | 优先级 |
|---|---|---|---|
| DPO | 先单卡完成质量实验，之后可做三卡 DDP | 验证偏好优化的质量增量，附带观察多卡吞吐 | 主线质量，分布式加分 |
| OPD | 单卡先跑通；再评估一卡教师、两卡 student 分布式训练 | 对比教师 token-level 指导能否提升 Spider SQL 质量 | 进阶 |
| ZeRO-2 | 三卡共同训练，切分梯度和优化器状态；四卡可追加 | 展示显存、通信和速度权衡 | 加分 |
| ZeRO-3 smoke test | 三卡切分参数、梯度和优化器状态；四卡可追加 | 展示参数分片和 checkpoint 恢复 | 进阶 |
| GRPO 训练与 rollout 分离 | 两卡训练，一卡 vLLM 生成候选；四卡可扩展为三卡训练加一卡 rollout | 展示训练服务协同和可验证奖励 | 进阶 |
| 分布式评测 | 三个 rank 分别处理 Spider/BIRD 的不同样本，最后合并 JSONL；四卡时改为四个 rank | 展示任务分片和结果聚合 | 加分 |
| vLLM 多副本 | 每张卡启动一个单卡 vLLM 实例，客户端轮询三个端口；四卡时增加一个副本 | 展示服务吞吐和并发扩展 | 加分 |
| 超参数并行 | 每张卡独立跑一组 LoRA 配置 | 快速比较 rank、学习率和 schema Prompt | 可选 |

GRPO 的两卡训练加一卡 rollout 依赖当前 TRL 版本对 vLLM server 或 colocate 模式的支持。先完成单卡 GRPO reward smoke test，再尝试分离布局。三卡 vLLM 优先使用三个单卡副本；TP 大小必须先符合模型配置和 vLLM 并行约束。

OPD 不直接套用 GRPO 的 rollout 拓扑。角色分离时可尝试 GPU 0 负责 teacher forward，GPU 1、2 运行 student 分布式训练，具体 DDP/FSDP2 支持按所选框架验证。vLLM 若用于 student rollout，必须在每轮同步当前 student adapter，否则生成策略会落后于训练策略。首次实现可用 Transformers 同步生成建立正确性基线，再评估 vLLM 的权重热更新和采样兼容性。

分布式评测时，模型推理和 SQLite 执行可以分开。GPU rank 负责生成 SQL，CPU worker 负责只读执行、超时控制和结果缓存，每个 rank 写入独立 JSONL，rank 0 最后合并并计算指标。

### 阶段 8：vLLM 服务和压测（加分实验）

将 Base、SFT 和最终模型分别部署为 OpenAI 兼容接口。用固定的 Spider/BIRD 请求集合压测：

- 并发数 1、4、16、32
- 输入 token 数
- 输出 token 数
- requests/s
- output tokens/s
- TTFT
- TPOT
- p50/p95 latency
- GPU 显存
- 请求失败率

推理压测和质量评测分开记录。相同模型、相同 Prompt 和相同解码参数下，比较 Transformers generate 与 vLLM 的吞吐和延迟。

参考：

- https://docs.vllm.ai/en/latest/benchmarking/cli.html
- https://github.com/vllm-project/vllm

## 7. 代码和目录设计

当前已经落地的目录保持按职责分层：

```text
interview/
├── README.md
├── requirements-local.txt
├── data/
│   ├── processed/
│   └── spider/
├── docs/
│   ├── project_plan.md
│   └── phases/
│       ├── phase_1_commands.md
│       └── phase_1_results.md
├── scripts/
│   ├── run_baseline.py
│   ├── run_sql_executor.py
│   └── sample_spider_dev.py
├── tests/
│   └── test_sql_sandbox.py
└── third_party/
    └── test-suite-sql-eval/  # 本地准备，已被 .gitignore 排除
```

后续训练和扩展评测再按职责新增 `configs/`、`training/`、`evaluation/` 和 `reports/`。这些目录没有实现前不提前创建空文件或占位脚本。

每次实验生成一个 manifest，至少包含：

```json
{
  "model": "Qwen/Qwen2.5-Coder-3B-Instruct",
  "model_revision": "<fixed revision>",
  "teacher_model": null,
  "teacher_revision": null,
  "algorithm": "sft",
  "dataset_commit": "...",
  "eval_split": "spider_dev",
  "prompt_version": "schema_v2",
  "temperature": 0.0,
  "max_new_tokens": 512,
  "seed": 42,
  "num_gpus": 1,
  "distributed_backend": "none",
  "global_batch_size": 8,
  "train_tokens": 1000000,
  "git_commit": "..."
}
```

OPD 实验的 manifest 将 `algorithm` 设为 `opd`，填写固定的 `teacher_model`、`teacher_revision`、tokenizer 校验结果、top-k、蒸馏温度、rollout policy version 和 target 截断策略。

## 8. 资源预算

### 只做本地基线

- 1×24GB GPU
- 32GB 以上内存
- 100GB 可用磁盘
- 低并发 vLLM 推理

### QLoRA-SFT 和 DPO

- 1×24GB GPU
- 64GB 以上内存
- 200GB 以上磁盘

### GRPO 和多卡实验

- DDP、ZeRO、分布式评测和基础 rollout 分离：默认同一台机器上的 3×RTX 3060 12GB
- 若 GRPO/OPD 的显存或速度实测不够，再考虑同机 3×RTX 3090 24GB
- 若明确增加 1/2/4 卡效率对照或 TP/PP 探索，再租 4 张同型号 GPU，并先验证模型结构和框架约束
- 建议 64GB 以上系统内存；6 个逻辑核心可以运行，但 SQL 执行和数据预处理需要限并发，8 个以上逻辑核心更合适
- 建议 200GB 以上持久化磁盘，用于模型、数据和少量 checkpoint
- GRPO 先单卡 smoke test，再尝试两卡训练和一卡 rollout

### OPD

- 先在一张 24GB RTX 3090 上做 3B NF4+LoRA student 与 7B NF4 teacher 的有界 smoke test，实际显存需求目前未由框架官方实测
- 若单卡可复现，再用支持分布式执行的框架尝试教师单卡、学生双卡训练；多张卡的显存不合并，mini-verl 的单 GPU 配方也不代表多卡支持
- 单卡 probe 或短训练通过之前，不为 OPD 额外租长期 GPU

3B 的 QLoRA-SFT、DPO 和 Spider/BIRD 评测不需要多卡长期运行。三卡的主要价值是做 DDP/DeepSpeed 对照、并行评测和 rollout 分离。DDP 每张卡保留一份模型，多张卡的显存不会合并。

## 8.1 启动前问题记录与处理优先级

下面的问题来自规划复核。沙箱的硬超时、authorizer 和资源限制必须在 Base/Prompt 首次执行模型 SQL 前就位；其余问题按表中阶段处理，并留下数据或日志，不能只在面试中口头解释。

| 问题 | 影响 | MVP 处理 | 需要留下的证据 |
|---|---|---|---|
| SFT 消融组合过多 | rank、epoch、target modules 和 schema 组合会超出 1 到 2 周 | 固定 `r=16`、`1 epoch`、attention 投影层作为主线；最多选择一项消融，其余列为加分项 | 配置文件、训练 token 数、GPU 时长和选择理由 |
| DPO 增量难以归因 | SFT→DPO 比单独 SFT 多了更新量，提升不一定来自偏好目标 | 首选加入同 token 预算的继续 SFT 对照；没有该对照时只称“顺序实验差异”，不宣称因果提升 | DPO 与继续 SFT 的 token 数、步数、学习率、GPU 时长和结果 |
| DPO 偏好对产出率未知 | 候选 SQL 可能大量无法形成高质量 hard negative，计划数量和耗时会漂移；20K pairs 与当前 MVP 规模不匹配 | 不把 20K 对设为 MVP 目标。先用 100 个 prompt 测生成耗时、可执行率和有效 pair yield，再决定是否扩到 500~1000 个 prompt；首轮以 500~1000 个高质量 pairs 为目标，扩展目标 2K~5K 对按实际 yield 和预算决定 | 每个 prompt 的候选数、执行分类、过滤原因、最终 pair 数和耗时 |
| BIRD 子集口径与重叠 | 官方 `dev.json` 切出的 Mini-Dev 若再与完整 Dev 比较，会让所谓“最终集”包含已查看样本 | 从固定 `dev.json` 互斥拆分 Mini-Dev 和 holdout，固定抽样脚本、种子、样本数和数据库清单；holdout 仅在模型选择规则冻结后评测 | 两个 split 的 manifest、样本 ID 互斥校验、checksum 和版本记录 |
| 沙箱资源测试可能不稳定 | 小 fixture 的笛卡尔积或递归查询可能在预算前执行完；占位 SQL 也无法直接测试 | 固定 fixture 表的行数和生成脚本，固定 progress-handler 指令预算、wall-clock deadline、最大结果行/字节数；昂贵用例允许“在预算内完成且受限”或“被明确中止” | fixture checksum、预算配置、实际耗时/指令数、worker 清理结果和后续查询结果 |
| Syntax Valid 与安全拒绝口径混淆 | 语法合法但被 authorizer 拒绝的 SQL 可能被误计为语法错误 | 先独立记录 parse 结果，再记录 policy/authorizer decision。Syntax Valid 按 parse 成功数除以有有效 parse 结果的样本数计算；infra fail 排除分母并单独报告，policy reject 保留其 parse 状态 | 每条样本的 parse、policy、execution 三段状态和汇总分母 |
| `dev_fast` 参与模型选择 | `dev_fast` 是 `dev_full` 子集，反复查看会造成轻微开发集偏差 | 仅把 `dev_fast` 用作 smoke test，不据此选最终超参；正式结论以锁定后的 `dev_full` 为准 | smoke 与正式评测的配置、运行时间和数据 split 记录 |
| QLoRA 与 ZeRO-3 兼容性 | bitsandbytes 4-bit 与 ZeRO-3 受版本和配置限制，直接复用 QLoRA 配置可能失败 | ZeRO-3 使用独立的 BF16 LoRA/全参数 smoke 配置；QLoRA DDP 按 local rank 加载模型，不使用 `device_map="auto"` | 版本锁定、配置文件、启动日志和失败日志 |
| 多卡质量对照的 loss 口径 | SQL 序列长度不同，各 rank 的局部 token mean 可能与单卡全局 token mean 不一致 | 固定 sampler、`drop_last`、优化步数和有效 token 归一化；质量表只比较同样本和同优化步 | sampler 配置、token mask 规则、loss 聚合日志和 checkpoint |
| 单卡命令与目录清单可能漂移 | 命令引用未列出的配置文件会阻塞复现 | 在开始分布式实验前核对命令中的每个路径；单卡效率实验复用 `sft_qlora.yaml` 或补齐独立配置文件 | `README` 中的命令经干净环境执行一次 |

处理顺序固定为：先保证首次模型 SQL 执行已经启用 worker 超时、authorizer、资源限制和错误分类，再跑 Base/Prompt；SFT 主线完成后做 BIRD 泛化检查；随后用小批量候选验证 DPO 数据产出，再决定是否扩量。只有必做版结果可复现后，才启动 OPD、GRPO、ZeRO 或 vLLM 加分实验。

## 9. 面试中如何讲项目

面试叙事优先讲必做版，只有对应实验真实完成并有数字时才加入加分项：

1. 我选 Text-to-SQL，是因为 SQL 可以在真实数据库上执行，模型输出质量可以自动验证。
2. 我先用 Qwen2.5-Coder-3B-Instruct 在 Spider Dev 上建立基线，保存每条 SQL 和错误类型。
3. 我通过 schema 序列化和 Prompt 实验定位输入问题，再用 QLoRA-SFT 学习 SQL 生成格式。
4. SFT 后立即在 BIRD Mini-Dev 做跨数据集检查，分析 schema 长度、JOIN、聚合和嵌套查询的泛化变化。
5. 我用数据库执行结果构造 DPO 偏好对，chosen 是执行正确的 SQL，rejected 优先选择语法合法但结果错误的 hard negative，因为它能训练查询语义判断。
6. 我在 SFT checkpoint 上做 DPO，比较 Spider Dev 和 BIRD Mini-Dev 的增量，并报告偏好 margin、错误类型和执行准确率。
7. 我实现 SQL 执行沙箱，用只读 URI、authorizer、progress handler、资源限制和对抗测试保证生成 SQL 不修改数据库或无限占用资源。
8. 如果继续做加分实验，再说明单卡 GRPO reward 验证、OPD 教师兼容性、1/2/3 卡 DDP、ZeRO-2 或 vLLM 压测，并区分已完成和未完成部分。

### 9.1 可直接使用的面试叙事模板

我选择 Text-to-SQL，是因为 SQL 可以在真实数据库上执行，模型输出有可复现的结果标准。这样我能把模型质量、数据质量和执行系统问题分别记录，而不是只依赖人工主观评价。

我先用 Qwen2.5-Coder-3B-Instruct 在 Spider Dev 上建立 Base 基线，保存每条生成 SQL、执行结果和错误类型。基线阶段重点观察 schema linking、JOIN 条件、WHERE 过滤、聚合和 SQL 格式等错误。随后只改变 schema 输入和 Prompt，确认哪些问题可以通过输入构造解决。

在固定 Prompt 后，我用 Spider Train 的 `sft_train` 做 QLoRA-SFT，再用同一套评测协议比较 Base、Prompt 和 SFT。SFT 之后立即运行固定版本的 BIRD Mini-Dev，检查长 schema、多数据库、JOIN、聚合和嵌套查询上的跨数据集变化。模型选择规则冻结后，再运行与 Mini-Dev 样本互斥的 BIRD holdout。这里使用实际结果填写：Spider Test Suite Accuracy 从 `[Base TSA]` 变为 `[SFT TSA]`，BIRD Mini-Dev 从 `[Base BIRD EX]` 变为 `[SFT BIRD EX]`，holdout 为 `[BIRD holdout EX]`，差异按数据库和错误类型展开。

DPO 数据不是随机拼接的。模型为留出的 prompt 生成多个候选 SQL，我先经过安全检查和只读沙箱执行，再优先选择“语法合法但执行结果错误”的 hard negative，例如过滤条件、JOIN 条件或聚合字段只错一处。首轮先验证 100 个 prompt 的生成和筛选 yield，再按耗时决定是否扩充。DPO 结果使用 `[SFT TSA]`、`[SFT→DPO TSA]` 和可选的 `[继续 SFT TSA]` 对照说明。没有继续 SFT 对照时，我会把结论表述为观测到的顺序实验差异，不把它说成 DPO 单独带来的因果提升。

执行器也是项目的一部分。模型输出被视为不可信输入，我使用只读 URI、SQLite authorizer、progress handler、worker 超时和资源限制构建沙箱。对抗测试分别验证危险语句的执行前拒绝、资源昂贵查询的限时中止、安全 SELECT 的正常通过、错误分类和数据库无副作用。

最终只讲已经完成并有日志和数字的阶段。OPD、GRPO、三卡 DDP、ZeRO 和 vLLM 只在确实跑通后作为加分实验补充，不把计划中的实验描述成已完成结果。

最终汇报使用真实实验数字替换模板中的待测字段。没有完成的算法阶段不写成已完成结果，可以说明当前阶段的实现状态和下一步验证方法。

## 10. 1 到 2 周执行清单

### 第 1 天

- 锁定 `Qwen2.5-Coder-3B-Instruct` 版本
- 下载 Spider 数据和数据库
- 固定 BIRD Mini-Dev 与 holdout 的互斥样本 ID、数据库清单和版本记录
- 跑通官方 evaluator
- 建立 `dev_fast` 和 `dev_full`
- 建立 SQLite 只读执行器基础版，首次执行模型 SQL 前启用 authorizer、硬超时、结果行/字节上限和 worker 清理

### 第 2 天

- 完成 Base 模型推理
- 保存 JSONL 预测结果
- 输出 exact match、execution accuracy、syntax rate
- 人工检查 50 条错误样本

### 第 3 天

- 实现三种 schema Prompt
- 比较 schema 信息对结果的影响
- 固定最终 Prompt 版本

### 第 4 天

- 跑 QLoRA-SFT smoke test
- 检查 loss、显存、速度和 SQL 输出格式
- 补齐 SQL 沙箱的 progress handler、安全检查和对抗测试；Day 2 的 Base 评测已使用 Day 1 的硬限制
- 跑通 20~30 条基础对抗测试，验证数据库无副作用

### 第 5 天

- 跑完整 `sft_train` 的第一版 SFT
- 与 Base 对比
- 按错误类型统计变化
- 立即跑 BIRD Mini-Dev，记录 Base 与 SFT 的泛化差异

### 第 6 天

- 在 DPO 候选执行前确认 100 条 sandbox 对抗测试通过
- 先从固定 `dpo_prompt_pool` 取 100 个问题，每题生成 4-8 个候选 SQL，测量生成与筛选耗时及有效 pair yield
- 根据 yield 决定是否扩大到 500~1000 个 prompt；不为达到数量目标而放宽 hard-negative 质量

### 第 7 天

- 用已验证的高质量偏好对开始 DPO 小规模实验，记录数据量和训练预算
- 对比 SFT 与 SFT → DPO
- 完成必做版质量、错误分类和成本报告

若第 7 天的 DPO 或最终评测尚未完成，第 8 到 10 天用于完成 DPO、复核偏好数据、重复关键评测和撰写报告。第一周不安排 OPD、GRPO 或三卡效率对照。

#### 加分实验安排（如有时间）

只有必做版已完成且第 8-10 天仍有可用时间时，最多选择一个加分实验；否则继续完成必做项。其他加分实验顺延或跳过：
- **OPD 单卡 smoke test**（1-2 天）：教师兼容性检查、tokenizer 对齐、10-20 步优化验证
- **GRPO 单卡 reward 验证**（1-2 天）：确认奖励与 Execution Accuracy 相关
- **三卡 DDP smoke test**（0.5-1 天）：用 `ddp_smoke.py` 验证分布式基础
- **vLLM 低并发部署**（0.5 天）：Base、SFT、SFT → DPO 的推理压测

## 11. 官方工具参考

- TRL：SFTTrainer、DPOTrainer、GRPOTrainer，https://github.com/huggingface/trl
- mini-verl OPD 单卡 quickstart 和硬件说明，https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/opd-quickstart.md
- mini-verl tokenizer 与执行边界，https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/limitations.md
- mini-verl 导出到上游运行时说明，https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/verl-opd-scaleout.md
- KDFlow on-policy distillation 框架，https://github.com/songmzhang/KDFlow
- Generalized Knowledge Distillation 论文，https://arxiv.org/abs/2306.13649
- Qwen2.5-Coder-3B-Instruct，https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct
- Qwen2.5-Coder-7B-Instruct，https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct
- PEFT：LoRA 和 QLoRA，https://github.com/huggingface/peft
- Accelerate：单卡到多卡训练，https://github.com/huggingface/accelerate
- DeepSpeed ZeRO：训练状态切分，https://www.deepspeed.ai/tutorials/zero/
- vLLM：模型服务和推理压测，https://github.com/vllm-project/vllm
- Spider：数据集和官方评测，https://yale-lily.github.io/spider
- BIRD：数据集和本地评测说明，https://bird-bench.github.io/
- SQLite authorizer，https://www.sqlite.org/c3ref/set_authorizer.html
- SQLite query-only，https://www.sqlite.org/pragma.html#pragma_query_only
- Python `sqlite3` progress handler 和 authorizer，https://docs.python.org/3/library/sqlite3.html

## 12. 许可证和数据使用

训练前逐项阅读模型、数据集、数据库和代码仓库的许可证。每个数据版本保存下载地址、commit、checksum 和许可证说明。评测集只用于评测，训练集和评测集之间做问题、schema 和 SQL 去重检查。

本规划不依赖现有 vLLM 笔记。vLLM 在项目中只承担最终模型服务、批量推理和性能测量职责。



按你现在只有一张 4060，并且目标是同时练习模型训练和分布式，我建议采用：

**1×3090 + 3×3060，分阶段租用。**

3×3090 暂时不作为基础配置。

**阶段一：4060 本地开发**

4060 主要承担开发工作：

- 数据预处理和 Spider/BIRD 评测
- SQL 执行沙箱和安全测试
- Base、Prompt baseline
- QLoRA 训练流程 smoke test
- checkpoint、日志和指标代码
- 训练脚本的 `torchrun`、DeepSpeed 配置准备

本地先把样本量控制在 100～500 条，序列长度用 512～1024。确认代码、数据格式和保存恢复流程都正常后再租云 GPU。

**阶段二：租 1×3090 跑质量主线**

租一张 24GB 3090，完成高质量的单卡基准：

- Base 和 Prompt baseline
- 完整 QLoRA-SFT
- SFT 后的 BIRD Mini-Dev 评测
- DPO 偏好数据生成
- DPO 训练
- SFT 与 SFT → DPO 对比
- vLLM 单卡部署和推理压测

3090 上可以把序列长度提高到 2048，DPO 仍建议先从 1024 开始测试。这里得到的是质量控制结果，也作为后续分布式结果的参照。

建议先租 2～4 小时做显存和速度探测。确认每小时处理多少样本后，再决定是否延长租用完成完整训练。

**阶段三：租 3×3060 做分布式实验**

必须选择同一台机器上的 3 张 3060。不要用三个独立单卡实例拼接普通 DDP。

先做基础验证：

```bash
torchrun --nproc_per_node=3 scripts/ddp_smoke.py
```

然后在同一台机器上分别测试：

```text
1 卡：CUDA_VISIBLE_DEVICES=0
2 卡：CUDA_VISIBLE_DEVICES=0,1
3 卡：CUDA_VISIBLE_DEVICES=0,1,2
```

实验内容包括：

- DDP 初始化和 rank 通信
- QLoRA-SFT 的 1/2/3 卡吞吐对比
- DPO 的多卡训练
- checkpoint 保存和恢复
- 分布式评测与 JSONL 合并
- 峰值显存、tokens/s、扩展效率和 loss 一致性

公平比较时固定总训练 token 数和有效 global batch。不能每增加一张卡就同时把训练量扩大，否则无法判断扩展效率。

3×3060 上的推荐配置可以从下面开始：

```text
per_device_train_batch_size=1
gradient_checkpointing=true
optim=paged_adamw_8bit
max_length=1024
```

2048 长度需要先实测显存。QLoRA-SFT 大概率可以，DPO 因为 chosen/rejected 两路前向需要更保守。

**阶段四：用 3×3060 做高风险分布式实验**

基础 DDP 跑通后，再尝试：

- ZeRO-2 LoRA 对照
- ZeRO-3 BF16 短 smoke test
- GPU 0、1 做 GRPO 训练，GPU 2 做 rollout
- GPU 0 跑 7B teacher，GPU 1、2 跑 3B student 的 OPD smoke test

这些实验只需要验证流程和少量步数。ZeRO-3 不宜直接承诺完整训练，OPD 和 GRPO 还依赖具体 TRL 版本及权重同步能力。

**什么时候租 3×3090**

只有以下情况才需要：

- 你要报告 3 张 3090 的速度结果
- 3×3060 的训练时间无法接受
- 3×3060 在 ZeRO-3 或 GRPO 分离实验中显存不够
- 你要展示“两卡训练加一卡 rollout”的高性能版本

vLLM 优先使用 1×3090 单卡服务。不要仅根据卡数决定 `tensor_parallel_size`；运行前需核对 Qwen2.5-Coder-3B 的实际配置与当前 vLLM 并行约束，也可以使用多个 TP=1 的单卡实例。

**最终租赁顺序**

```text
4060：开发和短 smoke test
1×3090：主线质量结果
3×3060：DDP、DPO、多卡效率和分布式工程
3×3090：只有高级实验确实需要时再租
```

如果预算上限是 4 卡，本项目仍建议先按 3×3060 做 DDP、ZeRO 和分布式评测；这些目标不要求四卡。只有要做 1/2/4 卡扩展，或明确练习 TP/PP 时，再把租赁配置改为同机 4 卡。卡数本身不能保证 TP/PP 可用，需先确认所选模型、框架和机器拓扑兼容。

这样最终可以形成三类结果：

1. 3090 上的模型质量结果  
2. 3060 集群上的分布式效率结果  
3. ZeRO、GRPO、OPD 等高级实验的成功或失败记录  

这比从一开始长期租 3×3090 更节省，也更容易把每种 GPU 的作用讲清楚。
