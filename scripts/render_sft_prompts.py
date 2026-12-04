#!/usr/bin/env python3
"""Render sft_train.jsonl and algorithm_prompt_pool.jsonl into prompt/completion format.

Reads the raw Spider split produced by prepare_sft_data.py (fields: db_id, question, query, …)
and writes a new JSONL where each row has:
  - prompt     : user-message content (schema + question + instruction), without chat template
  - completion : the gold SQL
  - db_id      : preserved for analysis
  - question   : preserved for analysis
  - gold_sql   : same as completion, for clarity

The prompt version (base | prompt_v2) must match the stage1_selected_3b_prompt decided after
phase-1 baseline evaluation. Pass it with --prompt-version.

Usage:
    python scripts/render_sft_prompts.py \\
        --input  /home/featurize/data/processed/sft_train.jsonl \\
        --tables /home/featurize/data/spider/tables.json \\
        --prompt-version base \\
        --output /home/featurize/data/processed/sft_train_prompted.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SPIDER_DIR = Path("/home/featurize/data/spider")
PROCESSED_DATA_DIR = Path("/home/featurize/data/processed")


# ---------------------------------------------------------------------------
# Schema rendering  (identical logic to run_baseline.py)
# ---------------------------------------------------------------------------

def load_tables(path: Path) -> dict:
    return {row["db_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


def render_schema(table: dict) -> str:
    table_names = table["table_names_original"]
    columns = table["column_names_original"]
    column_types = table.get("column_types", [])
    table_columns: list[list[str]] = [[] for _ in table_names]
    qualified_names: dict[int, str] = {}
    for index, (owner, name) in enumerate(columns):
        if not 0 <= owner < len(table_names):
            continue
        qualified_names[index] = f"{table_names[owner]}.{name}"
        col = f"{name} {column_types[index]}" if index < len(column_types) else name
        table_columns[owner].append(col)

    lines = [
        f"{name}({', '.join(entries)})"
        for name, entries in zip(table_names, table_columns)
    ]
    primary_keys = [
        qualified_names[i]
        for i in table.get("primary_keys", [])
        if i in qualified_names
    ]
    foreign_keys = [
        f"{qualified_names[src]} -> {qualified_names[tgt]}"
        for src, tgt in table.get("foreign_keys", [])
        if src in qualified_names and tgt in qualified_names
    ]
    if primary_keys:
        lines.append("Primary keys: " + ", ".join(primary_keys))
    if foreign_keys:
        lines.append("Foreign keys: " + ", ".join(foreign_keys))
    return "\n".join(lines)


def make_prompt(question: str, schema: str, version: str) -> str:
    if version == "base":
        instruction = "Return one executable SQLite SQL query. Return SQL only."
    elif version == "prompt_v2":
        instruction = (
            "Write one executable SQLite SQL query. Use only the tables and columns "
            "provided in the schema. Do not explain your answer. Return SQL only."
        )
    else:
        raise ValueError(f"Unknown prompt version: {version!r}")
    return (
        f"Database schema:\n{schema}\n\n"
        f"Question:\n{question}\n\n{instruction}"
    )


# ---------------------------------------------------------------------------
# IO helpers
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

def render_file(
    input_path: Path,
    output_path: Path,
    tables: dict,
    prompt_version: str,
) -> dict:
    rows_in = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_rows: list[dict] = []
    skipped = 0
    for row in rows_in:
        db_id = row.get("db_id", "")
        question = (row.get("question") or "").strip()
        sql = (row.get("query") or "").strip()
        if not db_id or not question or not sql:
            skipped += 1
            continue
        if db_id not in tables:
            print(f"  WARNING: db_id {db_id!r} not found in tables.json — skipping row", file=sys.stderr)
            skipped += 1
            continue
        schema = render_schema(tables[db_id])
        prompt = make_prompt(question, schema, prompt_version)
        out_rows.append({
            "prompt": prompt,
            "completion": sql,
            "db_id": db_id,
            "question": question,
            "gold_sql": sql,
        })
    write_jsonl_atomic(output_path, out_rows)
    return {"input_rows": len(rows_in), "output_rows": len(out_rows), "skipped": skipped}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=PROCESSED_DATA_DIR / "sft_train.jsonl",
                        help="Raw split JSONL from prepare_sft_data.py")
    parser.add_argument("--tables", type=Path, default=SPIDER_DIR / "tables.json")
    parser.add_argument("--prompt-version", choices=["base", "prompt_v2"], required=True,
                        help="Must match stage1_selected_3b_prompt")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output path; default: <input_stem>_prompted.jsonl")
    args = parser.parse_args(argv)

    if args.output is None:
        args.output = args.input.with_name(args.input.stem + "_prompted.jsonl")

    if not args.input.exists():
        sys.exit(f"ERROR: input not found: {args.input}\nRun prepare_sft_data.py first.")
    if not args.tables.exists():
        sys.exit(f"ERROR: tables.json not found: {args.tables}")

    print(f"Input:          {args.input}")
    print(f"Prompt version: {args.prompt_version}")
    print(f"Output:         {args.output}")

    tables = load_tables(args.tables)
    stats = render_file(args.input, args.output, tables, args.prompt_version)

    print(f"Input rows:  {stats['input_rows']}")
    print(f"Output rows: {stats['output_rows']}")
    print(f"Skipped:     {stats['skipped']}")

    # Write a small manifest beside the output
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": args.prompt_version,
        "input_file": str(args.input),
        "input_sha256": sha256_file(args.input),
        "tables_sha256": sha256_file(args.tables),
        "output_file": str(args.output),
        "output_rows": stats["output_rows"],
        "output_sha256": sha256_file(args.output),
        "skipped": stats["skipped"],
    }
    manifest_path = args.output.with_name(args.output.stem + "_manifest.json")
    write_json_atomic(manifest_path, manifest)
    print(f"Manifest:    {manifest_path}")


if __name__ == "__main__":
    main()
