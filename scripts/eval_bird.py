#!/usr/bin/env python3
"""BIRD execution accuracy evaluation.

Runs both gold and predicted SQL queries on SQLite databases,
compares result sets, and reports execution accuracy.
"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

WORKER_CODE = """
import json, sqlite3, sys
db_path, sql = sys.argv[1], sys.argv[2]
conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute(sql)
result = cursor.fetchall()
rows = sorted(tuple(str(v) for v in row) for row in result)
print(json.dumps(rows))
"""


def execute_sql(db_path: Path, sql: str, timeout_seconds: int = 30):
    """Execute SQL and return normalized result set or error.

    Rows are sorted for order-insensitive comparison; column order inside
    each row is preserved (the official BIRD evaluator compares tuples).

    Runs in a subprocess so a hung query (SQLite holding the GIL during a
    long table scan) can be killed hard — SIGALRM cannot interrupt the
    sqlite3 C extension once it stops yielding to the interpreter.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", WORKER_CODE, str(db_path), sql],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "unknown"
        return f"ERROR: {err}"
    try:
        return [tuple(r) for r in json.loads(proc.stdout)]
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"


def evaluate_bird(
    gold_json: Path,
    pred_file: Path,
    db_dir: Path,
    tables_json: Path,
    timeout: int = 30,
    gold_cache: Path | None = None,
):
    """Evaluate BIRD execution accuracy.

    gold_cache: optional JSON file; if present, gold execution results are
    loaded from it (and written to it on first run) so multi-model evaluations
    don't re-execute gold SQL against each database repeatedly.
    """
    gold_data = json.loads(gold_json.read_text())
    pred_lines = pred_file.read_text().strip().split("\n")

    if len(pred_lines) != len(gold_data):
        print(f"ERROR: prediction count mismatch. Expected {len(gold_data)}, got {len(pred_lines)}", file=sys.stderr)
        sys.exit(1)

    # Load or build gold cache
    cached_gold: dict = {}
    if gold_cache and gold_cache.exists():
        cached_gold = json.loads(gold_cache.read_text())
        print(f"Loaded gold cache: {len(cached_gold)} entries from {gold_cache}")

    results = []
    correct = 0
    timeout_count = 0
    pred_error_count = 0
    gold_error_count = 0

    for idx, (gold_row, pred_sql) in enumerate(zip(gold_data, pred_lines)):
        db_id = gold_row["db_id"]
        gold_sql = gold_row.get("SQL") or gold_row.get("query", "")
        question = gold_row.get("question", "")
        difficulty = gold_row.get("difficulty", "unknown")

        db_path = db_dir / db_id / f"{db_id}.sqlite"
        if not db_path.exists():
            print(f"WARNING: Database not found: {db_path}", file=sys.stderr)
            results.append({
                "index": idx,
                "db_id": db_id,
                "difficulty": difficulty,
                "correct": False,
                "reason": "db_not_found",
            })
            continue

        # Use gold cache when available; fall back to live execution
        cache_key = hashlib.sha256(f"{db_id}\x00{gold_sql}".encode()).hexdigest()
        if cache_key in cached_gold:
            gold_result = cached_gold[cache_key]
            # Stored as list-of-list; convert back to list-of-tuple for comparison
            if isinstance(gold_result, list):
                gold_result = [tuple(r) for r in gold_result]
        else:
            gold_result = execute_sql(db_path, gold_sql, timeout)
            cached_gold[cache_key] = (
                gold_result if isinstance(gold_result, str)
                else [list(r) for r in gold_result]
            )
        pred_result = execute_sql(db_path, pred_sql, timeout)

        is_correct = False
        reason = None

        if isinstance(pred_result, str):
            if pred_result == "TIMEOUT":
                timeout_count += 1
                reason = "timeout"
            else:
                pred_error_count += 1
                reason = "pred_error"
        elif isinstance(gold_result, str):
            if gold_result == "TIMEOUT":
                reason = "gold_timeout"
                gold_error_count += 1
            else:
                reason = "gold_error"
                gold_error_count += 1
        elif gold_result == pred_result:
            is_correct = True
            correct += 1
            reason = "match"
        else:
            reason = "mismatch"

        results.append({
            "index": idx,
            "db_id": db_id,
            "difficulty": difficulty,
            "question": question,
            "gold_sql": gold_sql,
            "pred_sql": pred_sql,
            "correct": is_correct,
            "reason": reason,
        })

        if idx % 100 == 0:
            print(f"[{idx}/{len(gold_data)}] {db_id}: {reason}")

    # Report overall stats
    total = len(results)
    execution_accuracy = correct / total if total > 0 else 0.0

    print("\n" + "=" * 60)
    print("BIRD Execution Accuracy Evaluation")
    print("=" * 60)
    print(f"Total questions: {total}")
    print(f"Correct: {correct}")
    print(f"Execution Accuracy: {execution_accuracy:.4f}")
    print(f"Timeouts: {timeout_count}")
    print(f"Prediction errors: {pred_error_count}")
    print(f"Gold errors: {gold_error_count}")

    # Difficulty breakdown
    difficulty_stats = Counter(r["difficulty"] for r in results)
    difficulty_correct = Counter(r["difficulty"] for r in results if r["correct"])

    print("\nDifficulty Breakdown:")
    for diff in sorted(difficulty_stats.keys()):
        count = difficulty_stats[diff]
        corr = difficulty_correct[diff]
        acc = corr / count if count > 0 else 0.0
        print(f"  {diff.capitalize()}: {corr}/{count} = {acc:.4f}")

    # DB breakdown
    db_stats = Counter(r["db_id"] for r in results)
    db_correct = Counter(r["db_id"] for r in results if r["correct"])

    print("\nDatabase Breakdown:")
    for db_id in sorted(db_stats.keys()):
        count = db_stats[db_id]
        corr = db_correct[db_id]
        acc = corr / count if count > 0 else 0.0
        print(f"  {db_id}: {corr}/{count} = {acc:.4f}")

    # Write gold cache if requested
    if gold_cache and cached_gold:
        gold_cache.write_text(json.dumps(cached_gold, ensure_ascii=False))
        print(f"Gold cache written: {gold_cache} ({len(cached_gold)} entries)")

    return execution_accuracy, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="BIRD gold JSON (dev.json or split)")
    parser.add_argument("--pred", type=Path, required=True, help="Prediction .pred.sql file")
    parser.add_argument("--db", type=Path, required=True, help="BIRD database directory")
    parser.add_argument("--tables", type=Path, help="BIRD tables.json (optional, for reference)")
    parser.add_argument("--timeout", type=int, default=30, help="SQL execution timeout in seconds")
    parser.add_argument("--gold-cache", type=Path, help="Cache file for gold SQL execution results")
    parser.add_argument("--output", type=Path, help="Output detailed results JSON")
    args = parser.parse_args()

    execution_acc, results = evaluate_bird(
        args.gold,
        args.pred,
        args.db,
        args.tables,
        args.timeout,
        gold_cache=args.gold_cache,
    )

    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\nDetailed results: {args.output}")

    return 0 if execution_acc > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
