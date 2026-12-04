#!/usr/bin/env python3
"""Generate BIRD SQL predictions.

Thin extension of run_baseline.py for the BIRD benchmark.
Key differences from Spider:
  - Gold SQL is in `row["SQL"]`, not `row["query"]`
  - Questions may include an `evidence` hint (external knowledge)
  - Database path: {db_dir}/{db_id}/{db_id}.sqlite  (unused during inference,
    recorded in manifest for the evaluator's reference)
  - Default paths point at BIRD data
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Re-use all the heavy lifting from run_baseline
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))
from run_baseline import (
    build_model_load_kwargs,
    extract_sql,
    index_checksum,
    load_tables,
    prepare_inputs,
    publish_prediction_files,
    render_schema,
    write_json_atomic,
)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BIRD_DIR = Path("/home/featurize/data/bird")
OUTPUT_ROOT = Path("/home/featurize/data/outputs")


def make_bird_prompt(question: str, schema: str, version: str, evidence: str = "") -> str:
    """Build a BIRD prompt, optionally incorporating the evidence hint."""
    if version == "base":
        instruction = "Return one executable SQLite SQL query. Return SQL only."
    elif version == "prompt_v2":
        instruction = (
            "Write one executable SQLite SQL query. Use only the tables and columns "
            "provided in the schema. Do not explain your answer. Return SQL only."
        )
    else:
        raise ValueError(f"Unknown prompt version: {version}")

    parts = [f"Database schema:\n{schema}\n"]
    if evidence:
        parts.append(f"External knowledge:\n{evidence}\n")
    parts.append(f"Question:\n{question}\n\n{instruction}")
    return "\n".join(parts)


def prepare_bird_inputs(
    tokenizer, question, schema, version, max_input_tokens, metadata, evidence=""
):
    """Wrapper around prepare_inputs that uses the BIRD prompt builder."""
    # Monkey-patch make_prompt in the imported module for this call.
    import run_baseline as _rb

    original = _rb.make_prompt

    def patched(q, s, v):
        return make_bird_prompt(q, s, v, evidence=evidence)

    _rb.make_prompt = patched
    try:
        return prepare_inputs(
            tokenizer, question, schema, version, max_input_tokens, metadata
        )
    finally:
        _rb.make_prompt = original


def predict_row_bird(index, row, tables, tokenizer, model, device, args):
    """BIRD-aware version of predict_row."""
    evidence = row.get("evidence", "") if args.use_evidence else ""
    record = {
        "index": index,
        "db_id": row.get("db_id"),
        "question": row.get("question"),
        "gold_sql": row.get("SQL") or row.get("query", ""),   # BIRD uses SQL, Spider uses query
        "evidence": evidence,
        "difficulty": row.get("difficulty", ""),
        "question_id": row.get("question_id"),
        "input_tokens_original": None,
        "input_tokens_used": 0,
        "input_truncated": None,
        "raw_output": None,
        "pred_sql": None,
        "sql_extraction_status": "not_attempted",
        "error_stage": None,
        "error": None,
    }
    stage = "input"
    try:
        schema = render_schema(tables[row["db_id"]])
        inputs = prepare_bird_inputs(
            tokenizer,
            row["question"],
            schema,
            args.prompt_version,
            args.max_input_tokens,
            record,
            evidence=evidence,
        )
        stage = "generation"
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[0, record["input_tokens_used"]:]
        record["raw_output"] = tokenizer.decode(new_tokens, skip_special_tokens=True)
        stage = "extraction"
        sql, status = extract_sql(record["raw_output"])
        record["pred_sql"] = sql
        record["sql_extraction_status"] = status
    except Exception as exc:
        record["error_stage"] = stage
        record["error"] = f"{type(exc).__name__}: {exc}"
        if stage == "extraction":
            record["sql_extraction_status"] = "error"
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument(
        "--device", default="auto",
        help="Model placement: auto, cuda:0, cpu, etc."
    )
    parser.add_argument(
        "--dev", type=Path, default=BIRD_DIR / "bird_dev.json",
        help="BIRD split JSON (bird_dev.json or bird_holdout.json)"
    )
    parser.add_argument(
        "--tables", type=Path,
        default=BIRD_DIR / "dev_raw/dev_20240627/dev_tables.json",
        help="BIRD dev_tables.json"
    )
    parser.add_argument(
        "--db-dir", type=Path,
        default=BIRD_DIR / "dev_raw/dev_20240627/dev_databases",
        help="BIRD dev_databases directory (for evaluator reference; not read during inference)"
    )
    parser.add_argument(
        "--prompt-version", choices=["base", "prompt_v2"], default="base"
    )
    parser.add_argument(
        "--use-evidence", action="store_true",
        help="Include BIRD evidence hint in the prompt"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=OUTPUT_ROOT / "bird_baseline"
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "nf4"], default="fp16")
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Offset must be non-negative and limit must be positive")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dev_rows = json.loads(Path(args.dev).read_text())
    end = args.offset + args.limit if args.limit is not None else None
    records = dev_rows[args.offset:end]
    tables = load_tables(Path(args.tables))

    # BIRD primary_keys may contain composite key lists, e.g. [14, [21, 22]].
    # render_schema uses `if i in qualified_names` (dict lookup), which raises
    # TypeError for unhashable list items.  Flatten them here.
    for t in tables.values():
        flat = []
        for pk in t.get("primary_keys", []):
            if isinstance(pk, list):
                flat.extend(pk)
            else:
                flat.append(pk)
        t["primary_keys"] = flat

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device_map = "auto" if args.device == "auto" else {"": torch.device(args.device)}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **build_model_load_kwargs(args.dtype),
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    device = model.get_input_embeddings().weight.device

    # Include dataset name in stem so BIRD and Spider outputs never collide
    split_name = Path(args.dev).stem  # bird_dev or bird_holdout
    ev_tag = "_evidence" if args.use_evidence else ""
    stem = f"{split_name}_{args.prompt_version}{ev_tag}_{args.offset}_{args.offset + len(records)}"
    pred_path = output_dir / f"{stem}.pred.sql"
    meta_path = output_dir / f"{stem}.jsonl"
    partial_pred_path = pred_path.with_name(pred_path.name + ".partial")
    partial_meta_path = meta_path.with_name(meta_path.name + ".partial")
    manifest_path = output_dir / f"{stem}.manifest.json"
    expected_indices = list(range(args.offset, args.offset + len(records)))

    manifest = {
        "status": "running",
        "incomplete": True,
        "model": args.model,
        "dataset": split_name,
        "prompt_version": args.prompt_version,
        "use_evidence": args.use_evidence,
        "dtype": args.dtype,
        "offset": args.offset,
        "requested_limit": args.limit,
        "expected_rows": len(records),
        "completed_rows": 0,
        "expected_index_checksum": index_checksum(expected_indices),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "db_dir": str(args.db_dir),
        "tables": str(args.tables),
    }
    write_json_atomic(manifest_path, manifest)

    written = 0
    try:
        with (
            partial_pred_path.open("w", encoding="utf-8") as pred_file,
            partial_meta_path.open("w", encoding="utf-8") as meta_file,
        ):
            for index, row in enumerate(records, start=args.offset):
                record = predict_row_bird(
                    index, row, tables, tokenizer, model, device, args
                )
                prediction = record["pred_sql"] or "__NO_PREDICTION__"
                pred_file.write(prediction.replace("\n", " ") + "\n")
                meta_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                difficulty = record.get("difficulty", "")
                print(
                    f"[{index}] {record['db_id']} [{difficulty}] "
                    f"-> {record['error'] or prediction[:80]}"
                )
            pred_file.flush()
            os.fsync(pred_file.fileno())
            meta_file.flush()
            os.fsync(meta_file.fileno())

        manifest["completed_rows"] = publish_prediction_files(
            partial_pred_path, partial_meta_path,
            pred_path, meta_path,
            expected_indices,
        )
        manifest.update({
            "status": "complete",
            "incomplete": False,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "completed_index_checksum": manifest["expected_index_checksum"],
            "prediction_file": pred_path.name,
            "metadata_file": meta_path.name,
        })
        write_json_atomic(manifest_path, manifest)
    except BaseException as exc:
        manifest.update({
            "status": "failed",
            "incomplete": True,
            "completed_rows": written,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error": f"{type(exc).__name__}: {exc}",
        })
        write_json_atomic(manifest_path, manifest)
        raise

    print(f"Predictions: {pred_path}")
    print(f"Metadata:    {meta_path}")
    print(f"Manifest:    {manifest_path}")


if __name__ == "__main__":
    main()
