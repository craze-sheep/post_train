# 阶段一运行结果

## 当前状态

本阶段已完成本地推理产物生成、SQL 沙箱验证和 Base/Prompt v2 的官方 Test Suite Accuracy（TSA）评测。

旧 Spider evaluator 产生的 EX、EM、`eval_err_num` 和 normalized evaluator 结果不再作为项目结果保留。旧 evaluator 的归一化预测、评分输出和 staging 目录已清理。

## Base 与 Prompt v2 预测

两组运行使用相同的 50 条 Spider Dev 前缀样本和解码参数：

- `limit=50`
- `offset=0`
- `max-input-tokens=1024`
- `max-new-tokens=128`
- 模型：`Qwen/Qwen2.5-Coder-3B-Instruct`

预测文件和 JSONL 元数据已生成，各 50 行：

```text
outputs/dev_fast/base/base_0_50.pred.sql
outputs/dev_fast/base/base_0_50.jsonl
outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql
outputs/dev_fast/prompt_v2/prompt_v2_0_50.jsonl
```

正式 TSA 命令如下。下载并解压官方 `testsuitedatabases.zip` 后分别运行两次：

```bash
.venv/bin/python third_party/test-suite-sql-eval/evaluation.py \
  --gold outputs/dev_fast/gold.sql \
  --pred outputs/dev_fast/base/base_0_50.pred.sql \
  --etype exec \
  --db third_party/test-suite-sql-eval/database

.venv/bin/python third_party/test-suite-sql-eval/evaluation.py \
  --gold outputs/dev_fast/gold.sql \
  --pred outputs/dev_fast/prompt_v2/prompt_v2_0_50.pred.sql \
  --etype exec \
  --db third_party/test-suite-sql-eval/database
```

评分结果如下：

| 难度 | 样本数 | Base TSA | Prompt v2 TSA |
|---|---:|---:|---:|
| Easy | 6 | 0.667 | 0.667 |
| Medium | 27 | 0.593 | 0.444 |
| Hard | 13 | 0.615 | 0.615 |
| Extra | 4 | 0.250 | 0.250 |
| All | 50 | **0.580** | **0.500** |

Base 有 29 条通过，Prompt v2 有 25 条通过。这个 smoke test 中 Base 多 4 条。样本是 Spider Dev 前 50 条，其中 `concert_singer` 45 条、`pets_1` 5 条，结果不能代表完整 Spider Dev，也不足以得出稳定的 Prompt 优劣结论。

原始 evaluator 输出保存在：

```text
outputs/dev_fast/base/test_suite_evaluation.txt
outputs/dev_fast/prompt_v2/test_suite_evaluation.txt
```

官方压缩包 SHA-256：`9ec24ea8debc6bd04abfe137b5f1a739b5a8836f32c0464e4dfc94eb7f41da96`。

## SQL 沙箱

沙箱实现位于 [`scripts/run_sql_executor.py`](../../scripts/run_sql_executor.py)，安全测试位于 [`tests/test_sql_sandbox.py`](../../tests/test_sql_sandbox.py)。

验证结果：

- `185 passed`，覆盖只读 URI、`PRAGMA query_only`、SQLite authorizer、单语句检查、progress handler、写操作拒绝、DDL 拒绝、多语句拒绝、超时、指令预算、连接恢复、结果限制和子进程模式。
- CLI 示例 `SELECT COUNT(*) FROM film` 返回 `5`，并报告 `db_unchanged=True`。
- 测试数据库在拒绝、超时和正常查询后均保持不变。

当前边界是沙箱已独立验证，但官方 Test Suite evaluator 自己直接使用 SQLite 执行预测，没有调用本项目沙箱。因此，TSA 结果与沙箱安全测试是两组独立验证，不能把沙箱限制描述成已经覆盖官方 evaluator 的实际执行过程。后续如需把本项目执行安全保证纳入评测流水线，需要另行实现并验证 evaluator 适配层，同时确保 Test Suite 的执行语义不变。

## QLoRA 单卡 smoke test 与 checkpoint 恢复

训练入口位于 [`training/train_sft.py`](../../training/train_sft.py)。本次使用 RTX 4060 Laptop 8 GB、`Qwen/Qwen2.5-Coder-3B-Instruct`、bf16、4-bit NF4、`paged_adamw_8bit` 和 LoRA。配置为：

- 100 条样本，最大长度 512
- micro-batch 1，gradient accumulation 8
- gradient checkpointing，学习率 `1e-4`
- 总计 20 个 optimizer steps，保存 step 10 和 step 20

数据预处理结果如下：

- 100 条读取，100 条保留，0 条丢弃
- 1 条 schema 被裁短以适配 512 token 上限
- 序列 token 数 p50 为 181，最大值为 512
- 监督 token 比例为 `16.4%`

20 步首跑完成且没有 OOM。所有 loss 都是有限值，首步 loss 为 `0.5114`，末步 loss 为 `0.1887`。峰值显存为 `3.04 GiB`，reserved 峰值为 `3.33 GiB`。输出包含 `checkpoint-10`、`checkpoint-20`、adapter、tokenizer、`dataset_stats.json` 和带 20 条逐步指标记录的 `run_summary.json`。首跑验证产物位于临时目录 `/tmp/interview-qlora-verify-20261203/full20-fallback`。

恢复验证从 step 10 继续到 step 20，日志连续记录 step 11 到 step 20，最终 global step 为 20，末步 loss 为 `0.1899`，峰值显存为 `3.24 GiB`。恢复后的产物位于 `outputs/qlora_resume_test`，`checkpoint-20` 中包含：

```text
adapter_model.safetensors
optimizer.pt
scheduler.pt
rng_state.pth
trainer_state.json
```

最终 adapter 已重新加载并完成最小 SQL 生成调用。当前工作区没有 `outputs/qlora_smoke_512/checkpoint-10`，因此本次恢复使用同配置验证产生的临时 step 10 checkpoint 作为来源，结果目录仍按文档命令写入 `outputs/qlora_resume_test`。

Transformers 5.25 的可选 Hub kernel 会触发外部仓库信任校验。训练脚本已显式设置 `use_kernels=False`，避免训练启动依赖该网络检查。上述 20 步结果使用 PyTorch fallback 路径，训练流程、loss、显存和 checkpoint 恢复均已验证。

这个 smoke test 证明单卡训练和恢复链路可用，不代表正式训练收敛、SQL 质量提升或 1024 token 配置已经验证。正式训练前仍需单独跑 1024 token smoke 和 Spider 评测。
