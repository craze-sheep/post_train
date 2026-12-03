#!/usr/bin/env python3
"""Merge, deduplicate, and split Spider training data into sft_train and algorithm_prompt_pool.

Reads train_spider.json and train_others.json, deduplicates by (db_id, normalised SQL),
then writes two JSONL files and a manifest with checksums.

Usage:
    python scripts/prepare_sft_data.py [--spider-dir PATH] [--output-dir PATH]

The normalisation rule applied to SQL for deduplication is:
    lowercase + collapse consecutive whitespace to a single space + strip

This matches the rule used in the preliminary audit recorded in experiment_protocol.md.
The manifest records the rule verbatim so the split can be audited later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SPIDER_DIR = Path("/home/featurize/data/spider")
PROCESSED_DATA_DIR = Path("/home/featurize/data/processed")


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalise_sql(sql: str) -> str:
    """Lowercase and collapse consecutive whitespace."""
    return re.sub(r"\s+", " ", sql.lower()).strip()


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_rows(rows: list[dict]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def deterministic_split(rows: list[dict], sft_ratio: float, seed: int):
    """Return (sft_train, algorithm_prompt_pool) with no randomness beyond seed."""
    import random
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    split = round(len(indices) * sft_ratio)
    sft_indices = sorted(indices[:split])
    pool_indices = sorted(indices[split:])
    return [rows[i] for i in sft_indices], [rows[i] for i in pool_indices]


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json_atomic(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spider-dir", type=Path, default=SPIDER_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--sft-ratio", type=float, default=0.8,
                        help="Fraction of deduplicated rows assigned to sft_train")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    spider_path = args.spider_dir / "train_spider.json"
    others_path = args.spider_dir / "train_others.json"

    for p in (spider_path, others_path):
        if not p.exists():
            sys.exit(f"ERROR: required file not found: {p}")

    # --- load ---------------------------------------------------------------
    spider_raw = json.loads(spider_path.read_text(encoding="utf-8"))
    others_raw = json.loads(others_path.read_text(encoding="utf-8"))
    all_raw = spider_raw + others_raw

    print(f"train_spider.json : {len(spider_raw):>5} rows")
    print(f"train_others.json : {len(others_raw):>5} rows")
    print(f"combined          : {len(all_raw):>5} rows")

    # --- deduplicate --------------------------------------------------------
    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for row in all_raw:
        key = (row["db_id"], normalise_sql(row["query"]))
        if key not in seen:
            seen.add(key)
            unique.append(row)

    n_dupes = len(all_raw) - len(unique)
    print(f"duplicates removed: {n_dupes:>5} rows")
    print(f"unique rows       : {len(unique):>5} rows")

    # cross-check with protocol audit numbers (soft warning only)
    expected_unique = 4727
    if len(unique) != expected_unique:
        print(f"WARNING: expected {expected_unique} unique groups per protocol audit, "
              f"got {len(unique)}; verify normalisation rule or audit numbers.")

    # --- split --------------------------------------------------------------
    sft_train, algorithm_pool = deterministic_split(unique, args.sft_ratio, args.seed)
    print(f"sft_train         : {len(sft_train):>5} rows")
    print(f"algorithm_pool    : {len(algorithm_pool):>5} rows")

    # --- write --------------------------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.output_dir / "sft_train.jsonl"
    pool_path = args.output_dir / "algorithm_prompt_pool.jsonl"
    manifest_path = args.output_dir / "split_manifest.json"

    write_jsonl_atomic(sft_path, sft_train)
    write_jsonl_atomic(pool_path, algorithm_pool)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "sft_ratio": args.sft_ratio,
        "normalisation_rule": "lowercase + collapse_whitespace + strip",
        "sources": {
            "train_spider.json": {
                "path": str(spider_path),
                "sha256": sha256_file(spider_path),
                "raw_rows": len(spider_raw),
            },
            "train_others.json": {
                "path": str(others_path),
                "sha256": sha256_file(others_path),
                "raw_rows": len(others_raw),
            },
        },
        "combined_raw_rows": len(all_raw),
        "duplicates_removed": n_dupes,
        "unique_rows": len(unique),
        "splits": {
            "sft_train": {
                "file": sft_path.name,
                "rows": len(sft_train),
                "sha256": sha256_rows(sft_train),
            },
            "algorithm_prompt_pool": {
                "file": pool_path.name,
                "rows": len(algorithm_pool),
                "sha256": sha256_rows(algorithm_pool),
            },
        },
    }
    write_json_atomic(manifest_path, manifest)

    print(f"\nOutput files written to {args.output_dir}/")
    print(f"  {sft_path.name}")
    print(f"  {pool_path.name}")
    print(f"  {manifest_path.name}")


if __name__ == "__main__":
    main()
