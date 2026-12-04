#!/usr/bin/env python3
"""Generate DPO candidate rollouts for each question in a prompted JSONL.

For each question, samples `--num-candidates` SQL outputs using temperature
sampling from the given model. Outputs a JSONL where each row contains the
original fields plus a `candidates` list.

Resumes from an existing partial output file (by skipping already-generated
indices), so it is safe to interrupt and restart.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from run_baseline import build_model_load_kwargs, extract_sql

OUTPUT_ROOT = Path("/home/featurize/data/outputs")
PROCESSED_DATA_DIR = Path("/home/featurize/data/processed")


def generate_candidates(
    tokenizer, model, device, prompt_text: str,
    num_candidates: int, temperature: float,
    max_new_tokens: int, max_input_tokens: int,
) -> list[str]:
    """Sample `num_candidates` SQL strings from the model in one forward pass."""
    enc = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
        padding=False,
    )
    input_len = enc["input_ids"].shape[1]
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            num_return_sequences=num_candidates,
            pad_token_id=tokenizer.pad_token_id,
        )

    results = []
    for i in range(num_candidates):
        new_tokens = out[i, input_len:]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
        sql, _ = extract_sql(raw)
        results.append(sql or raw.strip())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=PROCESSED_DATA_DIR / "algorithm_prompt_pool_prompted.jsonl",
        help="Prompted JSONL with 'prompt', 'completion', 'db_id', 'gold_sql' fields",
    )
    parser.add_argument("--model", default="/home/featurize/data/outputs/sft/3b_sft/merged")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "dpo")
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "nf4"], default="fp16")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in args.data.read_text().splitlines()]
    end = args.offset + args.limit if args.limit else None
    rows = rows[args.offset:end]

    model_stem = Path(args.model).name
    out_path = args.output_dir / f"rollouts_{model_stem}_n{args.num_candidates}_t{args.temperature:.1f}.jsonl"

    # Resume: load already-generated indices
    done_indices: set[int] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_indices.add(r["index"])
        print(f"Resuming: {len(done_indices)} already done, skipping them.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **build_model_load_kwargs(args.dtype),
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    device = model.get_input_embeddings().weight.device
    print(f"Model loaded on {device}", flush=True)

    with out_path.open("a", encoding="utf-8") as fout:
        for i, row in enumerate(rows, start=args.offset):
            if i in done_indices:
                continue

            candidates = generate_candidates(
                tokenizer, model, device,
                row["prompt"],
                args.num_candidates,
                args.temperature,
                args.max_new_tokens,
                args.max_input_tokens,
            )
            record = {
                "index": i,
                "db_id": row.get("db_id", ""),
                "question": row.get("question", ""),
                "gold_sql": row.get("gold_sql") or row.get("completion", ""),
                "prompt": row["prompt"],
                "candidates": candidates,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[{i}/{args.offset + len(rows) - 1}] {row.get('db_id','')} -> {len(candidates)} candidates", flush=True)

    print(f"\nRollouts written to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
