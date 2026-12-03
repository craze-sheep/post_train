# 问题发现记录

这是本项目最重要的实验文档。它记录实验过程中发现的具体问题，以及问题如何被证据支持、如何验证和如何影响后续设计。分数只是结果，问题发现体现模型优化和实验工程能力。

## 记录规则

每个问题必须包含：

1. 现象。模型或系统具体做了什么。
2. 证据。原始 SQL、JSONL、日志、配置或测试结果的路径。
3. 影响。它影响了质量、归因、可复现性还是安全边界。
4. 根因假设。说明当前认为为什么发生。
5. 验证。使用什么对照或检查确认根因。
6. 控制或修复。代码、Prompt、数据或实验协议如何调整。
7. 面试表达。用两三句话说明发现、行动和结果。

状态只允许使用 `observed`、`investigating`、`controlled`、`resolved`、`rejected`。没有原始证据的内容只能写成假设，不能写成结论。

## 问题总览

| ID | 阶段 | 问题 | 状态 | 面试价值 |
|---|---|---|---|---|
| P-001 | Prompt 基线 | Prompt v2 在当前 50 条样本上低于 Base，且样本分布高度集中 | observed | 说明不能用小样本直接选择 Prompt，必须回到全量配对评测 |
| P-002 | Prompt 基线 | 增强约束可能诱导模型增加无关 JOIN，产生字段归属错误 | investigating | 说明 Prompt 改写会改变 schema linking 行为 |
| P-003 | Prompt 基线 | 分组键从稳定 ID 变成姓名，重复姓名时语义发生变化 | observed | 说明 SQL 正确性不能只看表面字段和可执行性 |
| P-004 | Prompt 基线 | 宠物类型字段被放到错误的表，导致 SQL 执行失败 | observed | 说明 schema linking 错误需要按字段归属定位 |
| P-005 | 评测系统 | SQL 沙箱与官方 TSA evaluator 的执行路径分离 | controlled | 说明安全验证和质量评测必须分别声明边界 |
| P-006 | 推理入口 | 基线脚本曾硬编码 NF4，与正式 FP16 基线协议冲突 | resolved | 说明实验计划必须落实到可配置入口 |
| P-007 | 训练工程 | QLoRA 恢复链路已验证，但短训练不能证明正式质量提升 | controlled | 说明训练可用性、收敛和任务质量是不同验证层 |
| P-008 | 结果追溯 | Base 预测文件不完整，文件名仍声称覆盖 1,034 条，且缺少 manifest 和 evaluator 输出 | observed | 说明文件名不能替代完整性校验和运行追溯 |
| P-009 | 结果追溯 | 中断运行会留下看似完整的预测文件，旧入口没有完整性自校验 | controlled | 说明正式入口必须以行数、索引和 manifest 状态共同发布结果 |

## P-001 Prompt v2 退化且存在样本偏差

### 现象

在相同的 50 条 Spider Dev 前缀样本上，Prompt v2 的 TSA 为 `0.500`，Base 为 `0.580`。Prompt v2 少通过 4 条。该样本中 `concert_singer` 占 45 条，`pets_1` 占 5 条，结果不能代表完整 Spider Dev。

按难度分组，easy、hard、extra 的 TSA 完全相同，分别为 `0.667`、`0.615`、`0.250`；medium 从 Base 的 `0.593` 降至 Prompt v2 的 `0.444`。这说明当前 8 个百分点总差异完全来自 medium 样本，但仍不能据此推出全量上的难度交互。

### 证据

- `outputs/dev_fast/base/test_suite_evaluation.txt`
- `outputs/dev_fast/prompt_v2/test_suite_evaluation.txt`
- `outputs/dev_fast/base/base_0_50.jsonl`
- `outputs/dev_fast/prompt_v2/prompt_v2_0_50.jsonl`
- 原始记录中的完整评测规模为 Spider Dev 1,034 条，见 `docs/experiment_protocol.md`

### 根因假设

Prompt v2 增加“只能使用 schema 中的表和字段”“不要解释”等约束后，可能改变模型原有的 schema linking 和查询规划行为。当前 50 条样本的数据库分布又会放大 `concert_singer` 上的行为，不能区分 Prompt 效应和样本效应。

### 验证与控制

在 1,034 条 Spider Dev 上运行 3B/7B × Base/Prompt v2 四组完整基线，保存逐样本配对结果。按数据库、难度、JOIN、聚合、字段错误和多余 JOIN 分类。后训练 Prompt 只能根据预先声明的 3B TSA 规则选择，并在 SFT 开始前冻结。

### 面试表达

“我最初看到 Prompt v2 在 50 条样本上比 Base 低 8 个百分点，但发现样本 90% 来自同一个数据库，所以没有直接下结论。我把评测扩展到完整 Spider，并做逐样本错误分类，区分 Prompt 的真实影响和样本分布造成的波动。”

## P-002 Prompt 约束诱导无关 JOIN 和字段归属错误

### 现象

在 `concert_singer` 样本中，Prompt v2 对“平均入场人数最高的体育场”加入了 `concert` JOIN。另一条预测使用 `AVG(T2.Average)`，但 `Average` 实际属于 `stadium`。

### 证据

- `outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql:19`
- `outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql:20`
- `outputs/dev_full/gold.sql:19`
- 对应 schema 位于 Spider `tables.json` 和 `concert_singer` 数据库

### 根因假设

模型把问题中的“入场人数”与 `concert` 表关联，并在 JOIN 后重新推断字段归属。约束型 Prompt 没有阻止模型使用错误表，反而使模型更倾向于补充关系路径。

### 验证与控制

“无必要 JOIN”按可执行规则标记候选，而不是凭 SQL 文本判断：预测 SQL 的表集合必须是 gold SQL 表集合的真超集；删除多出的表及其关联列和 JOIN 后，改写 SQL 必须仍能执行，并在该数据库的测试变体上得到与原预测相同的结果。无法安全改写或结果不等价的样本只记录为 JOIN 差异，不计入无必要 JOIN。Schema 消融分别提供字段列表、主外键关系和内容示例，固定指令后比较变化。

### 面试表达

“Prompt v2 不是单纯让模型更听话。它在部分问题上会引入无必要 JOIN，甚至把 `stadium.Average` 归到 `concert`。我因此把错误分析从字符串匹配扩展到表选择、字段归属和 JOIN 路径。”

## P-003 分组键从 Singer_ID 变成姓名

### 现象

“每位歌手的演唱会数量”需要按 `Singer_ID` 分组。一个预测按歌手姓名分组。如果姓名重复，按姓名聚合会把不同实体合并，结果与按主键分组不同。

### 证据

- `outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql:36`
- `outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql:37`
- 对应 gold SQL 位于 `outputs/dev_full/gold.sql` 的同一题记录

### 根因假设

模型倾向于使用 SELECT 中的可读字段作为 GROUP BY 键，没有把“每位”映射为实体主键。当前开发预测中，Base 对两条近似问题都按 `Singer_ID` 分组，Prompt v2 的一条按 `Name` 分组，另一条仍按 `Singer_ID` 分组。SQL 文本可执行，但第一条 Prompt v2 预测在姓名重复时会改变实体粒度。

### 验证与控制

在错误分类中加入实体粒度和分组键类别。对含重复名称的数据库构造执行对照，比较按主键和按显示字段分组的结果差异。训练数据中的 hard negative 需要保留这种“可执行但粒度错误”的样本。

### 面试表达

“我发现有些 SQL 语法正确、也能执行，但聚合粒度已经错了。比如歌手统计应该按 `Singer_ID`，模型却按姓名分组。我把这类错误单独归为实体粒度错误，而不是普通格式错误。”

## P-004 宠物类型字段放错表

### 现象

“每种宠物的最大重量”对应 `Pets.PetType` 和 `Pets.Weight`。预测把 `pet_type` 写成 `Has_Pet` 的字段，SQL 会因为列不存在而失败。

### 证据

- `outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql:50`
- `outputs/dev_full/gold.sql:50`
- Spider `pets_1` 的 schema 和 SQLite 数据库

### 根因假设

模型识别到了实体关系，但没有保留属性所属表。`Has_Pet` 是关联表，`PetType` 和 `Weight` 属于 `Pets` 实体表。

### 验证与控制

把 schema linking 拆成表选择、列选择、列所属表和 JOIN 路径四个字段。对候选 SQL 先做 schema 校验，再进入执行器。DPO hard negative 优先保留这种语法合法但字段归属错误的候选。

### 面试表达

“我没有把执行失败简单归因于模型太小，而是定位到属性所属表错误。之后在错误标签和偏好数据里单独记录字段归属，让后续训练目标对应具体失败模式。”

## P-005 官方 evaluator 与 SQL 沙箱边界分离

### 现象

SQL 沙箱测试可以验证只读权限、authorizer、超时、连接恢复和数据库无副作用。官方 Spider Test Suite evaluator 使用自己的 SQLite 执行流程，并没有调用本项目沙箱。

### 证据

- `tests/test_sql_sandbox.py`
- `scripts/run_sql_executor.py`
- `third_party/test-suite-sql-eval/evaluation.py`
- 当前沙箱测试产物与官方 TSA 产物分别归档

### 影响

不能把沙箱测试通过描述成官方 TSA 执行过程已经受到同样的安全限制。两者的目的不同，前者验证候选执行边界，后者保持官方质量指标语义。

### 控制

结果报告分开写安全测试和 TSA。若后续把沙箱接入 evaluator，必须单独验证 Test Suite 的执行语义没有改变。

### 面试表达

“我发现安全执行器和官方质量评测不是同一条执行路径，所以没有把沙箱测试结果包装成 TSA 安全保证。报告中把安全边界和质量指标分开，避免实验结论越过证据范围。”

## P-006 基线脚本精度配置与协议冲突

### 现象

正式计划要求 3B/7B 基线使用 FP16。核验时 `scripts/run_baseline.py` 在模型加载处硬编码 `load_in_4bit=True` 和 NF4 配置。

### 证据

- `scripts/run_baseline.py` 的 `--dtype` 选项和模型加载配置
- `docs/project_plan.md` 的基线精度协议

### 影响

如果直接运行脚本，得到的是量化基线，无法与计划中的 FP16 3B/7B 规模对照混合使用。模型规模变化和精度变化会同时发生。

### 修复与当前状态

入口现在提供 `--dtype {fp16,bf16,nf4}`，默认 FP16。只有明确指定 `nf4` 时才构造 BitsAndBytes 量化配置，运行 manifest 记录 dtype。正式四组基线仍未运行，修复解决的是入口配置混淆，不代表质量结果已经产生。

### 面试表达

“我在正式租卡前做了实验协议和代码入口的交叉检查，发现脚本默认 NF4，而计划要求 FP16。这个问题如果不修，会把模型规模效应和量化效应混在一起，所以我先增加显式精度配置和运行状态记录，再开始四组对照。”

## P-007 训练恢复可用不等于任务质量已验证

### 现象

本地 QLoRA 训练和 checkpoint 恢复链路已经跑通，20 步训练的 loss 为有限值，恢复后 global step 连续。但该运行使用 100 条样本和 512 token 配置，不能证明完整 SFT 收敛或 SQL 质量提升。

### 证据

- `outputs/qlora_resume_test/run_summary.json`
- `outputs/qlora_resume_test/dataset_stats.json`
- `outputs/qlora_resume_test/checkpoint-20/`

### 控制

把训练可用性、数据覆盖、正式收敛和 Spider/BIRD 质量分成不同状态。正式结果必须来自完整固定 `sft_train`，并在 Spider Dev 和 BIRD 上按协议评测。

### 面试表达

“我把 checkpoint 恢复验证当成工程闭环证据，把它和模型质量证据分开。这样可以明确说明训练系统已经可恢复，但不会把短训练 loss 下降误说成任务效果提升。”

## P-008 预测文件不完整且文件名误导

### 现象

文件名 `base_0_1034` 声称覆盖 Spider Dev 全量，但核验发现 `outputs/dev_full/base/base_0_1034.jsonl` 只有 34 行，`outputs/dev_full_user/base/base_0_1034.jsonl` 只有 39 行，后者的 `.pred.sql` 为空。两个目录共同的 0-33 index 逐条相同，历史运行配置无法从现有文件确认。

### 证据

- `outputs/dev_full/base/base_0_1034.jsonl`
- `outputs/dev_full/base/base_0_1034.pred.sql`
- `outputs/dev_full_user/base/base_0_1034.jsonl`
- `outputs/dev_full_user/base/base_0_1034.pred.sql`

### 影响

预测既没有覆盖完整开发集，运行条件和正式评分也未闭环，不能直接与后续四组正式基线放在同一结果表中。

### 根因假设

实验产物曾按预测文件保存，配置和 evaluator 输出没有以 manifest 为中心绑定到同一次运行。

### 验证与控制

旧文件保留为原始证据，不合并两个目录，也不删除无法确认来源的目录。正式运行时每个单元独立保存预测、逐样本 JSONL、完整 Prompt、per-run manifest、运行日志和 evaluator 输出。发布正式文件前必须通过 JSONL 行数、预测行数和连续样本 index 校验。

### 面试表达

“我发现文件名声称覆盖完整开发集，但实际只写出了 34 或 39 条，说明中断运行不能靠文件名识别。我把逐项完整性校验、失败状态 manifest 和评分产物作为正式结果的入库条件，避免把部分预测当成全量结果。”

## P-009 中断运行留下看似完整的预测文件

### 现象

旧版入口在启动时按 `--offset` 和 `--limit` 生成目标文件名，运行中断后文件名不会变化。`dev_full` 和 `dev_full_user` 因此都留下了 `base_0_1034` 文件名，但实际行数分别为 34 和 39。

### 证据

- `outputs/dev_full/base/base_0_1034.jsonl`：34 行
- `outputs/dev_full_user/base/base_0_1034.jsonl`：39 行
- `outputs/dev_full_user/base/base_0_1034.pred.sql`：0 行
- 两个 JSONL 的共同 index 0-33 逐条相同，缺少 manifest 不能确认两个目录的配置差异

### 修复与边界

新入口先写 `.partial` 文件，完成后校验 JSONL 行数、预测行数、预测内容和样本 index，校验通过才发布正式文件；每次运行同时写 per-run manifest，失败时明确 `incomplete: true`。旧产物无法补回缺失的推理过程，仍不进入正式结果表。两个历史目录的配置来源无法从仓库证据确认，因此暂不删除任何一个。

### 面试表达

“我发现推理中断后文件名仍然是 `0_1034`，导致部分结果看起来像全量结果。我把输出发布改成临时文件加完整性校验，并把中断状态写进 manifest，使评测入口能够区分 complete 和 incomplete。”

## 新问题记录模板

后续发现问题时复制下面的结构，分配下一个编号：

```text
## P-XXX 标题

### 现象

### 证据

### 影响

### 根因假设

### 验证与控制

### 面试表达
```
