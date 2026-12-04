# 阶段四：BIRD 跨数据集泛化

## 状态

`completed`：全部 6 模型 × 2 分割（bird_dev + bird_holdout）已评测完成。

## 数据规则

固定 BIRD dev 2024-06-27 版本，1,534 条问题（11 个数据库）。按 `db_id` 不重叠划分：
- `bird_dev`：1,020 条，7 个数据库（card_games / codebase_community / debit_card_specializing / european_football_2 / student_club / superhero / thrombosis_prediction）
- `bird_holdout`：514 条，4 个数据库（california_schools / financial / formula_1 / toxicology）

评测脚本：`scripts/eval_bird.py`（subprocess 超时，30 秒 / 题）；推理脚本：`scripts/run_bird_baseline.py`；运行脚本：`trush/06_eval_bird.sh`。

## 工程要点

1. **BIRD primary_keys 复合主键**：BIRD `dev_tables.json` 的 `primary_keys` 可包含嵌套 list（Spider 无此情况），需在 `run_bird_baseline.py` 中扁平化后再传入 `render_schema()`。
2. **SQLite 超时**：SIGALRM 无法中断 SQLite C 扩展；改为子进程执行，`subprocess.run(timeout=N)` 强制 kill，解决 571 MB 大库（european_football_2）的卡死问题。
3. **Gold 缓存**：`eval_bird.py` 支持 `--gold-cache`，第一次评测后缓存金标 SQL 执行结果，后续模型直接复用（1,017 条 bird_dev 金标均成功缓存）。

## 结果

| 模型 | `bird_dev` EX (1,020q) | `bird_holdout` EX (514q) | 状态 |
|---|---:|---:|---|
| 3B Base | 0.2480 | 0.1070 | completed |
| 3B SFT | 0.2441 | 0.1323 | completed |
| 3B Continue-SFT | 0.2373 | 0.1167 | completed |
| 7B Base | 0.2990 | 0.1809 | completed |
| 7B SFT | 0.2990 | 0.1459 | completed |
| 7B Continue-SFT | 0.2990 | 0.1440 | completed |

### bird_dev 难度分布（3B Base 参考）

| 难度 | 正确/总数 | EX |
|---|---:|---:|
| Simple | 204/616 | 0.3312 |
| Moderate | 42/316 | 0.1329 |
| Challenging | 7/88 | 0.0795 |

### 主要发现

- **Spider→BIRD 迁移**：3B base 在 Spider dev 上 EX 0.679，在 bird_dev 上仅 0.248，跨数据集泛化差距约 43 pp。
- **SFT 效果**：在 bird_dev 上，SFT 对 3B 略有退化（-0.4 pp），对 7B 无影响；SFT 在训练集（Spider）外几乎不提供泛化收益。
- **bird_holdout 更难**：4 个保留数据库（含 california_schools `%` 列名、formula_1 多表 JOIN）使 `__NO_PREDICTION__` 率更高，所有模型 holdout EX 均比 dev 低约 10–13 pp。
- **7B 明显强于 3B**：bird_dev 差距 +5.1 pp，bird_holdout 差距 +7.4 pp（base 对比），scale 在跨域泛化上效果更明显。
- **SFT 在 holdout 上的异常**：3B SFT holdout +2.5 pp（相对 base），7B SFT holdout -3.5 pp，可能与 7B 在 Spider 训练后过拟合 Spider 句法相关。

## 产物

- 预测文件：`/home/featurize/data/outputs/bird/{model_tag}/{split}_base_0_{N}.pred.sql`
- 详细结果：`/home/featurize/data/outputs/bird/{model_tag}/{split}_base_ex_results.json`
- 评测日志：`/home/featurize/data/outputs/bird/{model_tag}/{split}_base_ex_eval.log`
- 金标缓存：`/home/featurize/data/bird/gold_cache_bird_dev.json`（1,017 条）
