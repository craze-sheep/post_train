# 阶段四：BIRD 跨数据集泛化

## 状态

`blocked`：当前仓库尚未准备 `data/bird/`。先完成固定版本下载、数据库 checksum 和 `db_id` 划分，再启动 GPU 评测。

## 数据规则

固定 BIRD 版本和数据库文件 checksum。按 `db_id` 划分数据库不重叠的 `bird_dev` 与 `bird_holdout`。`bird_dev` 用于开发分析，`bird_holdout` 在所有模型选择规则冻结后统一评测。

## 结果

| 模型 | `bird_dev` EX | `bird_holdout` EX | 长 schema | JOIN | 聚合 | 超时率 | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| 3B Base | - | - | - | - | - | - | planned |
| 3B SFT | - | - | - | - | - | - | planned |
| 3B DPO | - | - | - | - | - | - | planned |
| 7B Base | - | - | - | - | - | - | planned |
| 7B SFT | - | - | - | - | - | - | planned |
| 最终模型 | - | - | - | - | - | - | planned |
