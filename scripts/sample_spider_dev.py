#!/usr/bin/env python3
"""Create a reproducible, difficulty- and database-stratified Spider Dev sample."""

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


SPIDER_DIR = Path("/home/featurize/data/spider")
OUTPUT_ROOT = Path("/home/featurize/data/outputs")
ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_ROOT = Path("/home/featurize/data/third_party/test-suite-sql-eval")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def apportion(capacities, total, rng):
    """Allocate an integer total in proportion to capacities using largest remainders."""
    available = sum(capacities.values())
    if total < 0 or total > available:
        raise ValueError(f"Cannot allocate {total} items from capacity {available}")
    if total == 0:
        return {key: 0 for key in capacities}

    quotas = {key: total * capacity / available for key, capacity in capacities.items()}
    allocations = {key: math.floor(quota) for key, quota in quotas.items()}
    remaining = total - sum(allocations.values())
    tie_breakers = {key: rng.random() for key in capacities}
    ranked = sorted(
        capacities,
        key=lambda key: (quotas[key] - allocations[key], tie_breakers[key]),
        reverse=True,
    )
    for key in ranked[:remaining]:
        allocations[key] += 1
    return allocations


def classify_difficulty(rows, db_dir):
    sys.path.insert(0, str(EVALUATOR_ROOT))
    from evaluation import Evaluator
    from process_sql import Schema, get_schema, get_sql

    evaluator = Evaluator()
    schemas = {}
    for row in rows:
        db_id = row["db_id"]
        if db_id not in schemas:
            database = db_dir / db_id / f"{db_id}.sqlite"
            if not database.is_file():
                raise FileNotFoundError(f"Missing Spider database: {database}")
            schemas[db_id] = Schema(get_schema(str(database)))
    return [evaluator.eval_hardness(get_sql(schemas[row["db_id"]], row["query"])) for row in rows]


def stratified_indices(rows, difficulties, target, seed):
    rng = random.Random(seed)
    cells = defaultdict(list)
    rows_by_db = defaultdict(list)
    for index, (row, difficulty) in enumerate(zip(rows, difficulties, strict=True)):
        cells[(row["db_id"], difficulty)].append(index)
        rows_by_db[row["db_id"]].append(index)

    if target < len(rows_by_db):
        raise ValueError(f"Target {target} is smaller than the {len(rows_by_db)} databases")
    if target > len(rows):
        raise ValueError(f"Target {target} exceeds the {len(rows)} available dev questions")

    # Reserve one question from every database, then distribute the remainder
    # proportionally over the remaining database-by-difficulty cells.
    selected = []
    remaining_capacity = {}
    for db_id, indices in rows_by_db.items():
        db_cells = [key for key in cells if key[0] == db_id]
        reserve_cell = max(db_cells, key=lambda key: (len(cells[key]), key[1]))
        reserve_index = rng.choice(cells[reserve_cell])
        selected.append(reserve_index)
        for key in db_cells:
            remaining_capacity[key] = len(cells[key]) - (key == reserve_cell)

    allocations = apportion(remaining_capacity, target - len(selected), rng)
    for key, amount in allocations.items():
        candidates = [index for index in cells[key] if index not in selected]
        selected.extend(rng.sample(candidates, amount))

    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=SPIDER_DIR / "dev.json")
    parser.add_argument("--db-dir", type=Path, default=SPIDER_DIR / "database")
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "dev_fast/sample_200")
    args = parser.parse_args()
    if args.target < 1:
        parser.error("--target must be positive")

    source_dev = args.dev.resolve()
    db_dir = args.db_dir.resolve()
    output_dir = args.output_dir.resolve()
    rows = json.loads(source_dev.read_text(encoding="utf-8"))
    difficulties = classify_difficulty(rows, db_dir)
    indices = stratified_indices(rows, difficulties, args.target, args.seed)

    sampled = []
    manifest_samples = []
    for index in indices:
        row = rows[index]
        difficulty = difficulties[index]
        row_hash = sha256_json(row)
        sampled.append({**row, "source_index": index, "difficulty": difficulty})
        manifest_samples.append(
            {
                "sample_id": f"dev-{index:04d}",
                "source_index": index,
                "db_id": row["db_id"],
                "difficulty": difficulty,
                "row_sha256": row_hash,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dev_fast.json").write_text(
        json.dumps(sampled, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "dev_fast.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sampled), encoding="utf-8"
    )
    (output_dir / "gold.sql").write_text(
        "".join(f"{row['query']}\t{row['db_id']}\n" for row in sampled), encoding="utf-8"
    )

    sample_counts = Counter(row["difficulty"] for row in sampled)
    db_counts = Counter(row["db_id"] for row in sampled)
    manifest = {
        "source": str(source_dev.relative_to(ROOT) if source_dev.is_relative_to(ROOT) else source_dev),
        "source_sha256": sha256_file(source_dev),
        "database_root": str(db_dir.relative_to(ROOT) if db_dir.is_relative_to(ROOT) else db_dir),
        "sampling_method": "one reserved row per db_id, then proportional largest-remainder allocation across remaining db_id x Spider difficulty cells",
        "target": args.target,
        "actual_size": len(sampled),
        "seed": args.seed,
        "difficulty_source": "official Test Suite evaluator Evaluator.eval_hardness over each gold SQL",
        "difficulty_counts": dict(sorted(sample_counts.items())),
        "db_counts": dict(sorted(db_counts.items())),
        "samples": manifest_samples,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(sampled)} samples to {output_dir}")
    print(f"Difficulty counts: {dict(sorted(sample_counts.items()))}")
    print(f"Database count: {len(db_counts)} ({dict(sorted(db_counts.items()))})")


if __name__ == "__main__":
    main()
