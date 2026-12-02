#!/usr/bin/env python3
"""Generate Spider SQL predictions with a quantized causal language model."""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_tables(path: Path):
    return {row["db_id"]: row for row in json.loads(path.read_text())}


def render_schema(table):
    table_names = table["table_names_original"]
    columns = table["column_names_original"]
    lines = []
    for table_id, table_name in enumerate(table_names):
        names = [name for owner, name in columns if owner == table_id]
        lines.append(f"{table_name}({', '.join(names)})")

    if table.get("primary_keys"):
        lines.append("Primary keys: " + ", ".join(str(x) for x in table["primary_keys"]))
    if table.get("foreign_keys"):
        pairs = ", ".join(f"{a}->{b}" for a, b in table["foreign_keys"])
        lines.append("Foreign keys: " + pairs)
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


def extract_sql(text):
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1)
    match = re.search(r"\b(?:SELECT|WITH)\b", text, flags=re.IGNORECASE)
    if match:
        text = text[match.start():]
    text = text.strip()
    if ";" in text:
        text = text.split(";", 1)[0] + ";"
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--dev", required=True, help="Spider dev.json path")
    parser.add_argument("--tables", required=True, help="Spider tables.json path")
    parser.add_argument("--prompt-version", choices=["base", "prompt_v2"], default="base")
    parser.add_argument("--output-dir", default="outputs/local_baseline")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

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
        device_map={"": 0},
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device

    stem = f"{args.prompt_version}_{args.offset}_{args.offset + len(records)}"
    pred_path = output_dir / f"{stem}.pred.sql"
    meta_path = output_dir / f"{stem}.jsonl"
    with pred_path.open("w") as pred_file, meta_path.open("w") as meta_file:
        for index, row in enumerate(records, start=args.offset):
            prompt = make_prompt(
                row["question"], render_schema(tables[row["db_id"]]), args.prompt_version
            )
            messages = [{"role": "user", "content": prompt}]
            if tokenizer.chat_template:
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                rendered = prompt
            inputs = tokenizer(
                rendered,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_input_tokens,
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_tokens = generated[0, inputs["input_ids"].shape[1] :]
            raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
            sql = extract_sql(raw)
            pred_file.write(sql.replace("\n", " ") + "\n")
            meta_file.write(
                json.dumps(
                    {
                        "index": index,
                        "db_id": row["db_id"],
                        "question": row["question"],
                        "gold_sql": row["query"],
                        "raw_output": raw,
                        "pred_sql": sql,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            print(f"[{index}] {row['db_id']} -> {sql}")

    print(f"Predictions: {pred_path}")
    print(f"Metadata:    {meta_path}")


if __name__ == "__main__":
    main()
