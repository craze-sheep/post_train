#!/usr/bin/env python3
"""Generate Spider SQL predictions with configurable model precision."""

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SPIDER_DIR = Path("/home/featurize/data/spider")
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "outputs"

import torch
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_tables(path: Path):
    return {row["db_id"]: row for row in json.loads(path.read_text())}


def render_schema(table):
    table_names = table["table_names_original"]
    columns = table["column_names_original"]
    column_types = table.get("column_types", [])
    table_columns = [[] for _ in table_names]
    qualified_names = {}
    for index, (owner, name) in enumerate(columns):
        if not 0 <= owner < len(table_names):
            continue  # Spider's wildcard has no owning table.
        qualified_names[index] = f"{table_names[owner]}.{name}"
        column = f"{name} {column_types[index]}" if index < len(column_types) else name
        table_columns[owner].append(column)

    lines = [
        f"{name}({', '.join(entries)})" for name, entries in zip(table_names, table_columns)
    ]
    primary_keys = [qualified_names[i] for i in table.get("primary_keys", []) if i in qualified_names]
    foreign_keys = [
        f"{qualified_names[source]} -> {qualified_names[target]}"
        for source, target in table.get("foreign_keys", [])
        if source in qualified_names and target in qualified_names
    ]
    if primary_keys:
        lines.append("Primary keys: " + ", ".join(primary_keys))
    if foreign_keys:
        lines.append("Foreign keys: " + ", ".join(foreign_keys))
    return "\n".join(lines)


def make_prompt(question, schema, version):
    if version == "base":
        instruction = "Return one executable SQLite SQL query. Return SQL only."
    elif version == "prompt_v2":
        instruction = (
            "Write one executable SQLite SQL query. Use only the tables and columns "
            "provided in the schema. Do not explain your answer. Return SQL only."
        )
    else:
        raise ValueError(f"Unknown prompt version: {version}")

    return (
        f"Database schema:\n{schema}\n\n"
        f"Question:\n{question}\n\n{instruction}"
    )


def prepare_inputs(tokenizer, question, schema, version, max_input_tokens, metadata):
    """Keep the question, instructions and chat markers intact when limiting input."""
    def encode(schema_text):
        prompt = make_prompt(question, schema_text, version)
        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return tokenizer(prompt, return_tensors="pt", truncation=False)

    inputs = encode(schema)
    original_length = inputs["input_ids"].shape[1]
    metadata.update(
        input_tokens_original=original_length,
        input_tokens_used=0,
        input_truncated=original_length > max_input_tokens,
    )
    if original_length > max_input_tokens:
        inputs = encode("")
        minimum_length = inputs["input_ids"].shape[1]
        if minimum_length > max_input_tokens:
            raise ValueError(
                f"Question and prompt instructions require {minimum_length} tokens "
                f"with an empty schema, exceeding --max-input-tokens={max_input_tokens}"
            )

        # Re-encode each candidate because tokens can merge across text boundaries.
        lower, upper = 1, len(schema) - 1
        while lower <= upper:
            middle = (lower + upper) // 2
            candidate = encode(schema[:middle])
            if candidate["input_ids"].shape[1] <= max_input_tokens:
                inputs = candidate
                lower = middle + 1
            else:
                upper = middle - 1

    metadata["input_tokens_used"] = inputs["input_ids"].shape[1]
    return inputs


_SQL_MARKERS = re.compile(
    r"""'(?:''|[^'])*(?:'|\Z) | "(?:""|[^"])*(?:"|\Z)
        | `(?:``|[^`])*(?:`|\Z) | \[[^\]]*(?:\]|\Z)
        | (?P<comment>--[^\n]*|/\*.*?(?:\*/|\Z)) | (?P<end>;)""",
    re.DOTALL | re.VERBOSE,
)


def extract_sql(text):
    """Return the first SQLite query and its extraction status."""
    fences = re.findall(r"```(?:sqlite|sql)?\s*(.*?)(?:```|\Z)", text, re.I | re.S)
    status = "no_sql"
    for block in fences or [text]:
        start = re.search(r"(?:^|[:：])\s*(?P<query>SELECT|WITH)\b", block, re.I | re.M)
        if not start:
            continue
        candidate = block[start.start("query"):]
        pieces = []
        offset = 0
        for marker in _SQL_MARKERS.finditer(candidate):
            if marker.lastgroup == "end":
                candidate = candidate[:marker.end()]
                break
            if marker.lastgroup == "comment":
                # A line comment would swallow the next clause in the one-line prediction.
                pieces.extend((candidate[offset:marker.start()], " "))
                offset = marker.end()
        sql = ("".join(pieces) + candidate[offset:]).strip()
        status = "invalid_sql"
        try:
            expression = parse_one(sql, read="sqlite")
        except SqlglotError:
            continue
        if isinstance(expression, exp.Query) and expression.selects:
            return sql, "ok"
    return "", status


def predict_row(index, row, tables, tokenizer, model, device, args):
    record = {
        "index": index,
        "db_id": row.get("db_id"),
        "question": row.get("question"),
        "gold_sql": row.get("query"),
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
        inputs = prepare_inputs(
            tokenizer, row["question"], schema, args.prompt_version, args.max_input_tokens, record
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
        new_tokens = generated[0, record["input_tokens_used"] :]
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


def write_json_atomic(path: Path, value: dict) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def index_checksum(indices) -> str:
    payload = "\n".join(str(index) for index in indices).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_model_load_kwargs(dtype: str) -> dict:
    if dtype not in {"fp16", "bf16", "nf4"}:
        raise ValueError(f"Unsupported dtype: {dtype}")
    compute_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    load_kwargs = {"dtype": compute_dtype}
    if dtype == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    return load_kwargs


def publish_prediction_files(
    partial_pred_path: Path,
    partial_meta_path: Path,
    pred_path: Path,
    meta_path: Path,
    expected_indices,
) -> int:
    expected_indices = list(expected_indices)
    metadata = [
        json.loads(line)
        for line in partial_meta_path.read_text(encoding="utf-8").splitlines()
    ]
    predictions = partial_pred_path.read_text(encoding="utf-8").splitlines()
    actual_indices = [record.get("index") for record in metadata]
    metadata_predictions = [
        (record.get("pred_sql") or "__NO_PREDICTION__").replace("\n", " ")
        for record in metadata
    ]

    if actual_indices != expected_indices:
        raise ValueError(
            f"metadata indices mismatch: expected {len(expected_indices)} rows, "
            f"received {len(actual_indices)}"
        )
    if len(predictions) != len(expected_indices):
        raise ValueError(
            f"prediction row count mismatch: expected {len(expected_indices)}, "
            f"received {len(predictions)}"
        )
    if predictions != metadata_predictions:
        raise ValueError("prediction SQL rows do not match metadata records")

    os.replace(partial_pred_path, pred_path)
    os.replace(partial_meta_path, meta_path)
    return len(expected_indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument(
        "--device", default="auto", help="Model placement, e.g. auto, cuda:0, cuda:1 or cpu"
    )
    parser.add_argument("--dev", type=Path, default=SPIDER_DIR / "dev.json")
    parser.add_argument("--tables", type=Path, default=SPIDER_DIR / "tables.json")
    parser.add_argument("--prompt-version", choices=["base", "prompt_v2"], default="base")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "baseline")
    parser.add_argument(
        "--limit", type=int, default=None, help="Maximum rows; default is the full input"
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "nf4"], default="fp16")
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Offset must be non-negative and limit must be positive")
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("Token limits must be positive")
    device_map = "auto" if args.device == "auto" else {"": torch.device(args.device)}

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    dev_rows = json.loads(Path(args.dev).read_text())
    end = args.offset + args.limit if args.limit is not None else None
    records = dev_rows[args.offset:end]
    tables = load_tables(Path(args.tables))

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **build_model_load_kwargs(args.dtype),
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    device = model.get_input_embeddings().weight.device

    stem = f"{args.prompt_version}_{args.offset}_{args.offset + len(records)}"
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
        "prompt_version": args.prompt_version,
        "dtype": args.dtype,
        "compute_dtype": "bf16" if args.dtype == "bf16" else "fp16",
        "quantization": "nf4_4bit" if args.dtype == "nf4" else None,
        "offset": args.offset,
        "requested_limit": args.limit,
        "expected_rows": len(records),
        "completed_rows": 0,
        "expected_index_checksum": index_checksum(expected_indices),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(manifest_path, manifest)

    written = 0
    try:
        with partial_pred_path.open("w", encoding="utf-8") as pred_file, partial_meta_path.open(
            "w", encoding="utf-8"
        ) as meta_file:
            for index, row in enumerate(records, start=args.offset):
                record = predict_row(index, row, tables, tokenizer, model, device, args)
                # Spider skips blank predictions. Use an invalid statement so failures count.
                prediction = record["pred_sql"] or "__NO_PREDICTION__"
                pred_file.write(prediction.replace("\n", " ") + "\n")
                meta_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                print(f"[{index}] {record['db_id']} -> {record['error'] or prediction}")
            pred_file.flush()
            os.fsync(pred_file.fileno())
            meta_file.flush()
            os.fsync(meta_file.fileno())

        manifest["completed_rows"] = publish_prediction_files(
            partial_pred_path,
            partial_meta_path,
            pred_path,
            meta_path,
            expected_indices,
        )
        manifest.update(
            {
                "status": "complete",
                "incomplete": False,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "completed_index_checksum": manifest["expected_index_checksum"],
                "prediction_file": pred_path.name,
                "metadata_file": meta_path.name,
            }
        )
        write_json_atomic(manifest_path, manifest)
    except BaseException as exc:
        manifest.update(
            {
                "status": "failed",
                "incomplete": True,
                "completed_rows": written,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        write_json_atomic(manifest_path, manifest)
        raise

    print(f"Predictions: {pred_path}")
    print(f"Metadata:    {meta_path}")
    print(f"Run status:  {manifest_path}")


if __name__ == "__main__":
    main()
