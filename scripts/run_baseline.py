#!/usr/bin/env python3
"""Generate Spider SQL predictions with a quantized causal language model."""

import argparse
import json
import re
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument(
        "--device", default="auto", help="Model placement, e.g. auto, cuda:0, cuda:1 or cpu"
    )
    parser.add_argument("--dev", required=True, help="Spider dev.json path")
    parser.add_argument("--tables", required=True, help="Spider tables.json path")
    parser.add_argument("--prompt-version", choices=["base", "prompt_v2"], default="base")
    parser.add_argument("--output-dir", default="outputs/baseline")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("Token limits must be positive")
    device_map = "auto" if args.device == "auto" else {"": torch.device(args.device)}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads(Path(args.dev).read_text())[args.offset : args.offset + args.limit]
    tables = load_tables(Path(args.tables))

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant_config,
        device_map=device_map,
        dtype=torch.float16,
        trust_remote_code=True,
    )
    model.eval()
    device = model.get_input_embeddings().weight.device

    stem = f"{args.prompt_version}_{args.offset}_{args.offset + len(records)}"
    pred_path = output_dir / f"{stem}.pred.sql"
    meta_path = output_dir / f"{stem}.jsonl"
    with pred_path.open("w") as pred_file, meta_path.open("w") as meta_file:
        for index, row in enumerate(records, start=args.offset):
            record = predict_row(index, row, tables, tokenizer, model, device, args)
            # Spider skips blank predictions. Use an invalid statement so failures count.
            prediction = record["pred_sql"] or "__NO_PREDICTION__"
            pred_file.write(prediction.replace("\n", " ") + "\n")
            meta_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{index}] {record['db_id']} -> {record['error'] or prediction}")

    print(f"Predictions: {pred_path}")
    print(f"Metadata:    {meta_path}")


if __name__ == "__main__":
    main()
