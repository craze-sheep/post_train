# 阶段一：全量 Base 与 Prompt 基线

## 状态

`running`（3b_base、3b_prompt_v2 已运行；7b 两个单元待模型下载完成）

## 目标

在完整 Spider Dev 1,034 条样本上运行 3B/7B × Base/Prompt v2 四个单元，固定 dtype、schema、tokenizer、生成参数和 evaluator。

## 运行信息

- 代码 commit：`295d8978e68e331f0c569a7ac2a717e1f4131eb1`（`use_kernels` 调试后还原为原始加载路径）
- 模型来源：ModelScope 镜像下载，`Qwen/Qwen2.5-Coder-3B-Instruct`，本地路径 `/home/featurize/models/models/Qwen--Qwen2.5-Coder-3B-Instruct/snapshots/master`
- 数据 checksum：`dev.json` `30d64a3fccde493226df79687aed9a4a1c0129525baf44f29c0573d914d758a4`；`tables.json` `61bb20aa401f03164e2d7f3b16509b7b5f79cc9c943ca7bd159046df1159e2ed`
- GPU：单张 RTX 4090，峰值显存待记录
- 最大输入/输出 token：2048 / 256（脚本默认值）
- 产物根目录：`/home/featurize/data/outputs/spider_dev_full/`
- 生成参数：greedy（`do_sample=false`），batch size 1，FP16

## 结果

| 单元 | TSA | Exact Set Match | Syntax Valid | Timeout/Error | 状态 |
|---|---:|---:|---:|---:|---|
| `3b_base` | - | - | 1034/1034 (100%) | 0 | 推理完成，待 TSA 评测 |
| `3b_prompt_v2` | - | - | - | - | 推理运行中 |
| `7b_base` | - | - | - | - | 待模型下载 |
| `7b_prompt_v2` | - | - | - | - | 待模型下载 |

### `3b_base` 运行记录（2026-12-03）

- 开始：23:13:37 UTC；结束：23:29:31 UTC；耗时约 16 分钟。
- `expected_rows` 1034 / `completed_rows` 1034，index checksum 校验通过（`56876141...`）。
- SQL 提取状态：`ok` 1034/1034，无 `invalid_sql` / `no_sql`。
- 输入截断：0 条（最大输入 2048 token 未触发）。
- 错误：0 条（无 error_stage 记录）。
- 产物：`3b_base/base_0_1034.pred.sql`、`3b_base/base_0_1034.jsonl`、`3b_base/base_0_1034.manifest.json`。

## 问题记录

已有开发阶段问题见 `docs/problem_discovery.md` 的 P-001 至 P-004。正式运行后补充数据库、难度和错误类别的配对分析。
