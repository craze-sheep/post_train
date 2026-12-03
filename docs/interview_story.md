# 面试叙事

本文档区分已经验证的材料与待完成的正式实验。正式全量实验完成前，只使用“当前观察到”“正在验证”这类表述，不使用未完成阶段的结果句式。

## 项目概述

我选择 Text-to-SQL 作为垂直任务，因为模型输出可以在真实数据库上执行，错误能够被细分为 schema linking、JOIN、聚合、过滤条件和格式问题。项目计划比较 Prompt、SFT、DPO、OPD、GRPO 对 SQL 执行正确性的影响，并测量训练和推理效率。

## 问题驱动的实验过程

当前已有的 50 条 Spider Dev 前缀试验中，Prompt v2 的 TSA 是 0.500，Base 是 0.580。样本中 `concert_singer` 有 45 条、`pets_1` 有 5 条，因此这组结果只能说明当前样本上出现了回退信号。我把完整 Spider Dev 的 3B/7B × Base/Prompt v2 配对评测列为正式基线，完成前不据此选择最终 Prompt。

现有 SQL 案例显示，模型的失败不只是语法错误。Prompt v2 会引入无必要 JOIN，把 `stadium.Average` 归到错误表；一个近似问题的预测会从按 `Singer_ID` 分组改为按姓名分组；宠物类型预测把 `Pets.PetType` 写到 `Has_Pet`。这些案例形成了后续错误分析的标签设计，包含实体粒度、字段所属表、JOIN 路径和聚合逻辑。完整基线完成后，再确认这些错误在不同模型、Prompt 和数据库上的分布。

执行系统也需要单独验证。已有沙箱测试覆盖只读 URI、SQLite authorizer、progress handler、worker deadline 和连接恢复。当前发现官方 Spider evaluator 没有调用这个沙箱，因此安全边界和 TSA 结果分开报告，不把一组测试的结论扩展到另一条执行路径。

## 算法主线

接下来的训练主线是在冻结 Prompt 和 schema 后，用完整固定的 `sft_train` 做 3B QLoRA-SFT。DPO 将使用 `algorithm_prompt_pool` 生成执行可验证的偏好对，并加入同 token 预算的 Continue-SFT 对照。OPD 计划使用 7B 教师指导 3B 学生，GRPO 计划使用 SQL 执行结果作为奖励。各阶段完成后在 Spider 和 `bird_dev` 上评测，`bird_holdout` 留到模型选择规则冻结后使用。

## 系统主线

租卡安排为先用单张 RTX 4090 顺序完成质量主线，再用同机双卡 4090 做 1/2 卡 DDP、ZeRO-2、OPD 分卡、rollout 分离、分布式评测和 vLLM 多副本。对照将固定训练 token、global batch、模型精度和评测协议，分别报告质量、吞吐、显存和延迟。

## 当前已验证的工程事实

- 50 条样本上 Prompt v2 的 TSA 低于 Base，且样本集中在两个数据库。
- SQL 沙箱测试有 185 项通过，安全测试路径与官方 TSA evaluator 分离。
- QLoRA checkpoint 可从 step 10 恢复并继续到 step 20。
- 这些材料尚未证明完整数据上的 Prompt 排名、正式训练收敛或 SQL 质量提升。

正式租卡实验完成后，先更新 `experiment_log.md`、`problem_discovery.md` 和 `results.md`，再将已验证数字补入面试表述。
