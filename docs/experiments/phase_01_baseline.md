# 阶段一：全量 Base 与 Prompt 基线

## 状态

`planned`

## 目标

在完整 Spider Dev 1,034 条样本上运行 3B/7B × Base/Prompt v2 四个单元，固定 dtype、schema、tokenizer、生成参数和 evaluator。

## 运行信息

- 模型 revision：待填写
- 代码 commit：待填写
- 数据 checksum：待填写
- GPU：单张 RTX 4090，待填写峰值显存
- 最大输入/输出 token：待填写
- 产物根目录：`outputs/spider_dev_full/`

## 结果

| 单元 | TSA | Exact Set Match | Syntax Valid | Timeout/Error | 状态 |
|---|---:|---:|---:|---:|---|
| `3b_base` | - | - | - | - | planned |
| `3b_prompt_v2` | - | - | - | - | planned |
| `7b_base` | - | - | - | - | planned |
| `7b_prompt_v2` | - | - | - | - | planned |

## 问题记录

已有开发阶段问题见 `docs/problem_discovery.md` 的 P-001 至 P-004。正式运行后补充数据库、难度和错误类别的配对分析。
