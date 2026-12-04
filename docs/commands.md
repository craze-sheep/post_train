# 命令入口

本文档只列出每个阶段的命令入口和产物约束。具体参数以运行时 manifest 和阶段记录为准，避免在文档中维护多份容易漂移的完整命令。

## 环境检查

```bash
source .venv/bin/activate
python --version
nvidia-smi
python -m compileall scripts training tests
pytest -q
```

记录 Python、CUDA、PyTorch、Transformers、TRL、PEFT、bitsandbytes 和 DeepSpeed 版本。

## 数据和评测器

CPU 阶段先确认 Spider JSON、schema、数据库文件和 Test Suite evaluator 数据库。BIRD 数据目前未就位，需准备固定版本、数据库文件、`db_id` 清单和 checksum 后再解除阶段四阻塞。所有数据和 evaluator 都要记录 checksum。

### Spider 训练集划分（已生成）

运行 `scripts/prepare_sft_data.py` 生成 `/home/featurize/data/processed/sft_train.jsonl`、`/home/featurize/data/processed/algorithm_prompt_pool.jsonl` 和 `/home/featurize/data/processed/split_manifest.json`。划分已完成（见 manifest），重新生成须保持 `--seed 42 --sft-ratio 0.8`，结果须与 manifest 中的 sha256 一致：

```bash
python scripts/prepare_sft_data.py --spider-dir /home/featurize/data/spider --output-dir /home/featurize/data/processed
```

当前结果：4,727 条唯一样本（3,782 sft_train / 945 algorithm_prompt_pool）。

### BIRD 数据集下载

BIRD 官方下载需要填写表单后获取链接：<https://bird-bench.github.io/>。下载后：

```bash
# 解压到 /home/featurize/data/bird/（实例销毁会删除，重要产物及时备份）
unzip bird_dev.zip -d /home/featurize/data/bird/
# 记录文件 checksum，写入 docs/experiment_log.md
sha256sum /home/featurize/data/bird/dev.json /home/featurize/data/bird/dev_databases/*/  > /home/featurize/data/bird/checksum.txt
# 确认 db_id 清单（阶段四协议要求按 db_id 划分 bird_dev / bird_holdout）
python -c "import json; rows=json.load(open('/home/featurize/data/bird/dev.json')); dbs=sorted({r['db_id'] for r in rows}); print(len(dbs),'databases,', len(rows),'rows')"
```

BIRD 数据就位后解除 `docs/experiments/phase_04_bird.md` 中的阻塞标记。

### 克隆后恢复 evaluator

`/home/featurize/data/third_party/test-suite-sql-eval/` 由上游独立仓库提供，固定 commit 为 `e97acc546ecbee8fa27fa8dbf025ef61493a876c`。该目录位于实例本地高速盘，实例销毁后需重新克隆：

```bash
mkdir -p /home/featurize/data/third_party
git clone https://github.com/taoyds/test-suite-sql-eval.git /home/featurize/data/third_party/test-suite-sql-eval
git -C /home/featurize/data/third_party/test-suite-sql-eval checkout e97acc546ecbee8fa27fa8dbf025ef61493a876c
```

## 基线推理

使用 `scripts/run_baseline.py` 依次运行 3B/7B 的 Base 与 Prompt v2。正式运行必须使用完整 Spider Dev、`--dtype fp16`、greedy decoding、固定最大输入/输出长度和独立输出目录。`--dtype nf4` 只用于单独的量化效率实验。

每个单元保存预测 SQL、逐样本 JSONL、完整 Prompt、原始输出、错误状态、per-run manifest 和日志。入口先写 `.partial` 文件，完整性校验通过后才发布正式文件。运行后使用官方 Test Suite evaluator 生成 TSA，并把 evaluator 输出复制到该实验目录。

## 开发阶段快速验证

需要检查 schema 渲染、Prompt、模型输出提取或评测入口时，可以运行 `scripts/sample_spider_dev.py` 生成按数据库和难度分层的快速样本。默认输出为 `/home/featurize/data/outputs/dev_fast/sample_200/`，样本带有源 index、difficulty 和 manifest，使用与完整 Spider Dev 相同的 schema 和 evaluator。快速样本只用于调试和定位问题，不能进入 `docs/results.md`，正式质量结论必须回到完整 1,034 条 Dev。

## SQL 执行器

使用 `scripts/run_sql_executor.py` 和 `tests/test_sql_sandbox.py` 验证只读权限、危险语句拒绝、超时、结果限制、连接恢复和数据库无副作用。安全测试结果与官方 TSA 分开保存。

## SFT

使用 `training/train_sft.py` 运行完整固定 `sft_train`。正式训练必须加 `--max-length 1024`（协议固定值，默认 512 会截断约 25% 的 Hard/Extra 样本）。正式训练需要保存 adapter、tokenizer、optimizer、scheduler、RNG state、trainer state、dataset stats 和训练日志。Continue-SFT 必须从同一 SFT checkpoint 开始，并固定额外训练 token 预算。

## DPO、OPD 和 GRPO

这些阶段需要在训练入口稳定后运行：

- DPO 从完整 `algorithm_prompt_pool` 生成 8 个候选，经过安全检查和执行分类后写入偏好数据。
- OPD 使用 7B teacher 和 3B student，双卡主机按角色分配 GPU，记录 tokenizer 对齐和权重同步。
- GRPO 使用固定 group size 和 reward 配置，保存每条 rollout、SQL 执行状态和 reward 分项。

每个阶段单独保存配置、checkpoint、候选数据、评测结果和问题编号。

## 分布式和服务

- DDP：同机同型号双卡，分别运行 1 卡和 2 卡，保持有效 global batch 与训练 token 相同。
- ZeRO-2：使用独立配置和 manifest，与 QLoRA 质量结果分开记录。
- 分布式评测：每个 rank 写独立 JSONL，rank 0 合并并检查样本不重不漏。
- vLLM：先做单卡 TP=1，再做双卡多副本吞吐对照，不能用速度结果替代 TSA。

每条命令执行后更新 `docs/experiment_log.md`。发现异常先登记 `docs/problem_discovery.md`，修复后重新运行并关联前后产物。
