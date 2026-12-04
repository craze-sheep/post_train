#!/usr/bin/env python3
"""Build DPO preference pairs from rollout candidates.

For each question:
  - Execute each candidate against the Spider SQLite database.
  - Execute the gold SQL to get the reference result set.
  - chosen = a candidate whose result set matches gold (prefer the one that
    differs most textually from other correct candidates, e.g. first correct).
  - rejected = an executable candidate whose result set differs (hard
    negative). If none available, fall back to a non-executable candidate.

Outputs a JSONL ready for DPO training with fields:
  prompt, chosen, rejected, db_id, question, gold_sql, metadata
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_bird import execute_sql  # subprocess-timeout executor

SPIDER_DB_DIR = Path("/home/featurize/data/spider/database")


def db_path(db_id: str) -> Path:
    return SPIDER_DB_DIR / db_id / f"{db_id}.sqlite"


def normalize(sql: str) -> str:
    return " ".join(sql.lower().split()).replace(";", "").strip()


def build_pairs(
    rollouts: list[dict],
    timeout: int,
) -> tuple[list[dict], dict]:
    pairs = []
    stats = Counter()

    for rec in rollouts:
        db = db_path(rec["db_id"])
        if not db.exists():
            stats["db_missing"] += 1
            continue

        gold_sql = rec["gold_sql"]
        gold_res = execute_sql(db, gold_sql, timeout)
        if isinstance(gold_res, str):
            stats["gold_error"] += 1
            continue

        correct, wrong_exec, nonexec = [], [], []
        for cand in rec["candidates"]:
            if not cand or not cand.strip():
                continue
            res = execute_sql(db, cand, timeout)
            if isinstance(res, str):
                nonexec.append(cand)
            elif res == gold_res:
                correct.append(cand)
            else:
                wrong_exec.append(cand)

        if not correct:
            stats["no_correct"] += 1
            continue
        chosen = correct[0]

        # Prefer hard negative: executable but wrong result
        if wrong_exec:
            rejected = wrong_exec[0]
            pair_type = "hard_negative"
        elif nonexec:
            rejected = nonexec[0]
            pair_type = "non_executable"
        else:
            stats["no_rejected"] += 1
            continue

        stats[f"pair_{pair_type}"] += 1
        stats["total_pairs"] += 1
        pairs.append({
            "prompt": rec["prompt"],
            "chosen": chosen,
            "rejected": rejected,
            "db_id": rec["db_id"],
            "question": rec["question"],
            "gold_sql": gold_sql,
            "pair_type": pair_type,
            "index": rec["index"],
        })

    return pairs, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True, help="gen_dpo_rollouts.py output")
    parser.add_argument(
        "--output", type=Path,
        default=Path("/home/featurize/data/processed/dpo_pairs.jsonl"),
    )
    parser.add_argument("--timeout", type=int, default=10)
    args = parser.parse_args()

    rollouts = [json.loads(l) for l in args.rollouts.read_text().splitlines() if l.strip()]
    print(f"Loaded {len(rollouts)} rollout records")

    pairs, stats = build_pairs(rollouts, args.timeout)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\nPairs written: {len(pairs)} -> {args.output}")
    print("Stats:")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
