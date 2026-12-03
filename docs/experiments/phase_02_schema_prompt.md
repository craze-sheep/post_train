# 阶段二：Prompt 与 Schema 表示消融

## 状态

`planned`

## 固定条件

使用阶段一选定的 3B 模型和固定 Prompt 指令，只改变 schema 表示。所有单元运行完整 Spider Dev。

## 实验单元

| 单元 | Schema 内容 | TSA | 输入 token | 截断率 | 状态 |
|---|---|---:|---:|---:|---|
| `schema_names` | 表名和字段名 | - | - | - | planned |
| `schema_relations` | 字段类型、主键和外键 | - | - | - | planned |
| `schema_content` | 关系结构加确定性内容示例 | - | - | - | planned |

## 需要回答的问题

- 关系结构是否改善字段和表的选择。
- 内容示例是否改善过滤条件和值匹配。
- 输入变长是否造成截断和质量回退。
