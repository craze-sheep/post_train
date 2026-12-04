# 阶段一：全量 Base 与 Prompt 基线

## 状态

`completed`（四个单元均完成 1,034 条推理和官方 evaluator 评测，输出日志位于各自单元目录）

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

| 单元 | 样本数 | Execution Acc | Exact Match | 状态 |
|---|---:|---:|---:|---|
| `3b_base` | 1034 | 0.679 | 0.328 | completed |
| `3b_prompt_v2` | 1034 | 0.673 | 0.332 | completed |
| `7b_base` | 1034 | 0.802 | 0.441 | completed |
| `7b_prompt_v2` | 1034 | 0.805 | 0.486 | completed |

| 单元 | Easy | Medium | Hard | Extra | 全部 Execution Acc |
|---|---:|---:|---:|---:|---:|
| `3b_base` | 0.839 | 0.709 | 0.575 | 0.470 | 0.679 |
| `3b_prompt_v2` | 0.831 | 0.702 | 0.592 | 0.446 | 0.673 |
| `7b_base` | 0.919 | 0.827 | 0.782 | 0.578 | 0.802 |
| `7b_prompt_v2` | 0.923 | 0.827 | 0.759 | 0.614 | 0.805 |

评测来自四个单元目录中的 `tsa_eval.log`，命令使用官方 evaluator `--etype exec`。3B Base 的 Execution Acc 为 0.679，高于 Prompt v2 的 0.673，因此冻结 `stage1_selected_3b_prompt=base` 用于 SFT。两者相差 0.006，未触发同分规则。

### `3b_base` 运行记录（2026-12-03）

- 开始：23:13:37 UTC；结束：23:29:31 UTC；耗时约 16 分钟。
- `expected_rows` 1034 / `completed_rows` 1034，index checksum 校验通过（`56876141...`）。
- SQL 提取状态：`ok` 1034/1034，无 `invalid_sql` / `no_sql`。
- 输入截断：0 条（最大输入 2048 token 未触发）。
- 错误：0 条（无 error_stage 记录）。
- 产物：`3b_base/base_0_1034.pred.sql`、`3b_base/base_0_1034.jsonl`、`3b_base/base_0_1034.manifest.json`。

### 全量执行准确率评测（2026-12-04）

使用 `bash trush/commands_phase01.sh tsa UNIT PREFIX` 逐组运行官方 evaluator。该入口执行 `evaluation.py --etype exec`，完整命令和输出保存在四个单元目录的 `tsa_eval.log`。四组预测的 manifest 均为 `status=complete`，`expected_rows=completed_rows=1034`，dtype 为 FP16，index checksum 均为 `56876141ff3a5d19e1c204b74ff6bb659cfa18bbd5eb0e6d63272c278203c4f7`。

| 单元 | 推理时间（UTC） | manifest |
|---|---|---|
| `3b_base` | 2026-12-03 23:13:37–23:29:31 | `/home/featurize/data/outputs/spider_dev_full/3b_base/base_0_1034.manifest.json` |
| `3b_prompt_v2` | 2026-12-03 23:30:05–23:45:42 | `/home/featurize/data/outputs/spider_dev_full/3b_prompt_v2/prompt_v2_0_1034.manifest.json` |
| `7b_base` | 2026-12-04 04:39:45–04:51:39 | `/home/featurize/data/outputs/spider_dev_full/7b_base/base_0_1034.manifest.json` |
| `7b_prompt_v2` | 2026-12-04 05:41:32–05:52:26 | `/home/featurize/data/outputs/spider_dev_full/7b_prompt_v2/prompt_v2_0_1034.manifest.json` |

四组 evaluator 输出分别保存于 `/home/featurize/data/outputs/spider_dev_full/{3b_base,3b_prompt_v2,7b_base,7b_prompt_v2}/tsa_eval.log`。阶段一结果已完成，后训练 Prompt 冻结为 `base`。

## 问题记录

已有开发阶段问题见 `docs/problem_discovery.md` 的 P-001 至 P-004。正式运行后补充数据库、难度和错误类别的配对分析。
