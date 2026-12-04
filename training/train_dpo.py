#!/usr/bin/env python3
"""QLoRA DPO training for Text-to-SQL on a single GPU.

Input JSONL must have: prompt, chosen, rejected fields.
Initialises from a merged SFT checkpoint (or adapter) and applies LoRA DPO.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from transformers.utils.logging import disable_progress_bar as disable_transformers_progress
from trl import DPOConfig, DPOTrainer

PROCESSED_DATA_DIR = Path("/home/featurize/data/processed")
OUTPUT_ROOT = Path("/home/featurize/data/outputs")
GIB = 1024 ** 3

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/home/featurize/data/outputs/sft/3b_sft/merged")
    p.add_argument(
        "--data", type=Path,
        default=PROCESSED_DATA_DIR / "dpo_pairs.jsonl",
    )
    p.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "dpo/3b_dpo")
    p.add_argument("--beta", type=float, default=0.1, help="DPO beta (KL penalty)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=1024,
                   help="Max prompt+response length")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    p.add_argument("--load-in-4bit", action="store_true", default=True)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--resume-from-checkpoint", type=Path, default=None)
    return p.parse_args(argv)


class ConsoleMetricsCallback(TrainerCallback):
    def __init__(self):
        self._t0 = time.time()
        self._step0 = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()
        self._step0 = state.global_step
        print(f"DPO training started — {state.max_steps} steps", flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = state.global_step
        elapsed = time.time() - self._t0
        done = max(1, step - self._step0)
        eta = elapsed / done * (state.max_steps - step)
        parts = [f"step {step}/{state.max_steps}"]
        for k in ("loss", "rewards/chosen", "rewards/rejected", "rewards/margins"):
            if k in logs:
                parts.append(f"{k.split('/')[-1]}={logs[k]:.4f}")
        parts.append(f"eta={eta/60:.1f}m")
        print("  ".join(parts), flush=True)


def report_device():
    if torch.cuda.is_available():
        d = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(d)
        print(f"GPU: {props.name}  VRAM: {props.total_memory / GIB:.1f} GiB", flush=True)
    else:
        print("No GPU found — running on CPU (slow)", flush=True)


def main(argv=None):
    args = parse_args(argv)

    disable_transformers_progress()
    report_device()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()]
    print(f"DPO pairs: {len(rows)}", flush=True)
    dataset = Dataset.from_list([
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in rows
    ])

    # Quantization
    use_4bit = args.load_in_4bit and not args.no_4bit
    bnb_config = None
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16 if args.precision == "fp16" else torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs = dict(trust_remote_code=True, device_map="auto")
    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config
    else:
        model_kwargs["torch_dtype"] = torch.float16 if args.precision == "fp16" else torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )

    total_steps = max(1, (len(rows) // (args.batch_size * args.grad_accum)) * args.epochs)
    warmup = max(1, int(total_steps * args.warmup_ratio))

    dpo_config = DPOConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        max_length=args.max_length,
        fp16=(args.precision == "fp16"),
        bf16=(args.precision == "bf16"),
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        warmup_steps=warmup,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.remove_callback(type("PrinterCallback", (), {}))
    trainer.add_callback(ConsoleMetricsCallback())

    t0 = time.time()
    checkpoint = None if args.resume_from_checkpoint is None else str(args.resume_from_checkpoint)
    trainer.train(resume_from_checkpoint=checkpoint)
    elapsed = time.time() - t0

    trainer.save_model(str(args.output_dir / "checkpoint-final"))
    tokenizer.save_pretrained(str(args.output_dir / "checkpoint-final"))

    # Save training summary
    summary = {
        "model": args.model,
        "data": str(args.data),
        "pairs": len(rows),
        "beta": args.beta,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "elapsed_seconds": round(elapsed, 1),
        "elapsed_minutes": round(elapsed / 60, 1),
    }
    if torch.cuda.is_available():
        summary["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
    (args.output_dir / "checkpoint-final" / "train_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"\nDPO training done in {elapsed/60:.1f} min", flush=True)
    print(f"Checkpoint: {args.output_dir / 'checkpoint-final'}", flush=True)


if __name__ == "__main__":
    main()
