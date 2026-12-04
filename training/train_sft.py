#!/usr/bin/env python3
"""QLoRA supervised fine-tuning for Text-to-SQL on a single GPU.

Training data is JSONL with ``prompt`` and ``completion`` fields as described
in docs/experiment_protocol.md. Prompts are rendered with the tokenizer's chat
template so that training context matches what scripts/run_baseline.py sends
at inference, and the loss is computed on the SQL completion only.

Records that do not fit ``--max-length`` are not dropped silently: the schema
prefix is shortened until the sequence fits, keeping the question, the
instruction and the completion intact. Dropped records and shortened schemas are
counted in ``dataset_stats.json`` next to the checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROCESSED_DATA_DIR = Path("/home/featurize/data/processed")
OUTPUT_ROOT = Path("/home/featurize/data/outputs")

import torch
from datasets import Dataset
from datasets.utils.logging import disable_progress_bar as disable_dataset_progress
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from transformers.trainer_callback import PrinterCallback
from transformers.utils.logging import disable_progress_bar as disable_transformers_progress
from trl import SFTConfig, SFTTrainer

SCHEMA_PREFIX = "Database schema:\n"
QUESTION_MARKER = "\n\nQuestion:\n"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GIB = 1024**3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument(
        "--train-file",
        type=Path,
        default=PROCESSED_DATA_DIR / "sft_train.jsonl",
        help="JSONL with prompt/completion",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "sft")
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N rows")
    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="Protocol-pinned value; 512 truncates ~25% of Hard/Extra schemas",
    )
    parser.add_argument("--max-steps", type=int, default=-1, help="Optimizer steps; -1 means epochs")
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--init-from-adapter",
        type=Path,
        default=None,
        help="Load LoRA adapter weights from this directory as initialization (for Continue-SFT). "
             "Unlike --resume-from-checkpoint, this starts a fresh training run from epoch 0 "
             "using the given adapter weights instead of random LoRA initialization.",
    )
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--optim", default="paged_adamw_8bit")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Render and measure the dataset, then exit without loading the model",
    )
    return parser.parse_args(argv)


def load_rows(path: Path, limit: int | None):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def token_ids(tokenizer, text: str):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def common_prefix_length(left, right) -> int:
    length = 0
    for a, b in zip(left, right):
        if a != b:
            break
        length += 1
    return length


def render_prompt(tokenizer, content: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return content
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )


def measure(tokenizer, prompt_text: str, completion_text: str):
    """Return (sequence length, supervised tokens) exactly as SFTTrainer tokenizes.

    TRL tokenizes the prompt alone and the concatenation, then starts the
    completion where the two tokenizations diverge, so token merges across the
    boundary shorten the prompt instead of shifting the labels.
    """
    prompt_ids = token_ids(tokenizer, prompt_text)
    full_ids = token_ids(tokenizer, prompt_text + completion_text)
    prefix = common_prefix_length(prompt_ids, full_ids)
    return len(full_ids), len(full_ids) - prefix


def fit_example(tokenizer, user_text, completion_text, max_length, use_chat_template):
    """Render one record, shortening the schema prefix if it overflows.

    Returns ``(prompt_text, sequence_len, supervised_len, truncated)`` or
    ``None`` when the question and completion alone exceed the budget.
    """
    prompt_text = render_prompt(tokenizer, user_text, use_chat_template)
    sequence_len, supervised = measure(tokenizer, prompt_text, completion_text)
    if sequence_len <= max_length:
        return prompt_text, sequence_len, supervised, False

    marker = user_text.find(QUESTION_MARKER)
    if marker == -1:  # Not a Spider-style prompt; nothing safe to cut.
        return None
    head, tail = user_text[:marker], user_text[marker:]
    if head.startswith(SCHEMA_PREFIX):
        prefix, schema = SCHEMA_PREFIX, head[len(SCHEMA_PREFIX):]
    else:
        prefix, schema = "", head

    def build(cut: int) -> str:
        return prefix + schema[:cut] + tail

    def fits(cut: int) -> bool:
        candidate = render_prompt(tokenizer, build(cut), use_chat_template)
        return measure(tokenizer, candidate, completion_text)[0] <= max_length

    if not fits(0):  # Even an empty schema does not fit.
        return None

    low, high, best = 0, len(schema), 0
    while low <= high:
        middle = (low + high) // 2
        if fits(middle):
            best, low = middle, middle + 1
        else:
            high = middle - 1
    while best > 0 and not fits(best):  # Binary search can be off by a token when merges shift.
        best -= 1

    prompt_text = render_prompt(tokenizer, build(best), use_chat_template)
    sequence_len, supervised = measure(tokenizer, prompt_text, completion_text)
    return prompt_text, sequence_len, supervised, True


@dataclass
class DatasetStats:
    rows_read: int = 0
    rows_kept: int = 0
    rows_dropped: int = 0
    schemas_truncated: int = 0
    lengths: list[int] = field(default_factory=list)
    supervised: list[int] = field(default_factory=list)

    def percentile(self, values, fraction):
        if not values:
            return 0
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]

    def to_dict(self):
        return {
            "rows_read": self.rows_read,
            "rows_kept": self.rows_kept,
            "rows_dropped": self.rows_dropped,
            "schemas_truncated": self.schemas_truncated,
            "sequence_tokens_p50": self.percentile(self.lengths, 0.5),
            "sequence_tokens_max": max(self.lengths, default=0),
            "supervised_tokens_p50": self.percentile(self.supervised, 0.5),
            "supervised_token_ratio": round(sum(self.supervised) / sum(self.lengths), 4) if self.lengths else 0.0,
        }

    def describe(self):
        return (
            f"rows {self.rows_read} read -> {self.rows_kept} kept, {self.rows_dropped} dropped, "
            f"{self.schemas_truncated} schema-truncated; "
            f"tokens p50/max {self.percentile(self.lengths, 0.5)}/{max(self.lengths, default=0)}, "
            f"supervised p50/max {self.percentile(self.supervised, 0.5)}/{max(self.supervised, default=0)} "
            f"({self.to_dict()['supervised_token_ratio']:.1%} of tokens)"
        )


def build_dataset(rows, tokenizer, max_length, use_chat_template):
    stats = DatasetStats(rows_read=len(rows))
    eos = tokenizer.eos_token
    examples = []
    for row in rows:
        prompt = (row.get("prompt") or "").strip()
        completion = (row.get("completion") or "").strip()
        if not prompt or not completion:
            stats.rows_dropped += 1
            continue
        if not completion.endswith(eos):  # TRL appends this itself; do it here to measure exactly.
            completion = completion + eos
        fitted = fit_example(tokenizer, prompt, completion, max_length, use_chat_template)
        if fitted is None:
            stats.rows_dropped += 1
            continue
        prompt_text, sequence_len, supervised, truncated = fitted
        if supervised <= 0:  # Nothing left to learn from.
            stats.rows_dropped += 1
            continue
        stats.rows_kept += 1
        stats.schemas_truncated += int(truncated)
        stats.lengths.append(sequence_len)
        stats.supervised.append(supervised)
        examples.append({"prompt": prompt_text, "completion": completion})
    return examples, stats


class ConsoleMetricsCallback(TrainerCallback):
    """Print loss, learning rate, peak VRAM and throughput at every log step."""

    def __init__(self):
        self.started_at = None
        self.last_step = 0
        self.last_elapsed = 0.0
        self.records = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.started_at = time.perf_counter()
        self.last_step = state.global_step
        self.last_elapsed = 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "loss" not in logs:  # Final summary log has runtime metrics only.
            return
        loss = logs["loss"]
        if not math.isfinite(loss):
            raise RuntimeError(
                f"non-finite loss ({loss}) at step {state.global_step}; inspect labels/data before saving adapters"
            )
        allocated = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0.0
        reserved = torch.cuda.max_memory_reserved() / GIB if torch.cuda.is_available() else 0.0
        elapsed = time.perf_counter() - (self.started_at or time.perf_counter())
        delta_steps = max(1, state.global_step - self.last_step)
        delta_time = max(1e-6, elapsed - self.last_elapsed)
        throughput = (
            delta_steps * args.gradient_accumulation_steps * args.per_device_train_batch_size / delta_time
        )
        self.last_step = state.global_step
        self.last_elapsed = elapsed
        record = {
            "step": int(state.global_step),
            "epoch": round(float(logs.get("epoch") or 0.0), 3),
            "loss": round(float(loss), 4),
            "learning_rate": round(float(logs.get("learning_rate") or 0.0), 8),
            "peak_allocated_gib": round(allocated, 2),
            "peak_reserved_gib": round(reserved, 2),
            "elapsed_s": round(elapsed, 1),
            "samples_per_s": round(throughput, 2),
        }
        self.records.append(record)
        print(
            f"step {record['step']:>4} | loss {record['loss']} | lr {record['learning_rate']:.2e} | "
            f"epoch {record['epoch']:.2f} | peak {record['peak_allocated_gib']:.2f} GiB "
            f"(reserved {record['peak_reserved_gib']:.2f}) | {record['elapsed_s']:.1f}s | "
            f"{record['samples_per_s']:.2f} samples/s",
            flush=True,
        )


def report_device():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; 4-bit QLoRA needs a visible GPU (check CUDA_VISIBLE_DEVICES)")
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    free, total = torch.cuda.mem_get_info(index)
    print(
        f"GPU {index}: {props.name}, {total / GIB:.1f} GiB total, {free / GIB:.1f} GiB free",
        flush=True,
    )
    if free / GIB < 5.0:
        print("warning: less than 5 GiB free; close other GPU processes before starting", flush=True)


def warmup_steps(args, num_records: int) -> int:
    """transformers 5.x takes absolute warmup steps; derive them from the ratio."""
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    if args.max_steps > 0:
        total = args.max_steps
    else:
        micro_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps * world_size
        per_epoch = math.ceil(num_records / micro_batch)
        total = max(1, math.ceil(per_epoch * args.num_train_epochs))
    return max(1, round(total * args.warmup_ratio)) if args.warmup_ratio > 0 else 0


def build_config(args, output_dir: Path, num_records: int):
    kwargs = {
        "output_dir": str(output_dir),
        "max_length": args.max_length,
        "completion_only_loss": True,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_steps": warmup_steps(args, num_records),
        "max_grad_norm": args.max_grad_norm,
        "logging_steps": args.logging_steps,
        "logging_first_step": True,
        "logging_nan_inf_filter": False,  # Let the callback see and reject NaNs.
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "save_only_model": False,  # Keep optimizer/scheduler/RNG state for resume checks.
        "report_to": "none",
        "seed": args.seed,
        "data_seed": args.seed,
        "dataloader_num_workers": args.dataloader_num_workers,
        "dataloader_pin_memory": True,
        "disable_tqdm": True,  # Our step lines are the log; no progress bar noise.
        "bf16": args.precision == "bf16",
        "fp16": args.precision == "fp16",
        "optim": args.optim,
    }
    if args.gradient_checkpointing:
        kwargs["activation_checkpointing"] = True
        kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    return SFTConfig(**kwargs)


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    disable_transformers_progress()
    disable_dataset_progress()

    train_file = Path(args.train_file)
    if not train_file.is_file():
        raise SystemExit(f"train file not found: {train_file}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(train_file, args.limit)
    if not rows:
        raise SystemExit(f"no records in {train_file}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    use_chat_template = bool(getattr(tokenizer, "chat_template", None))

    examples, stats = build_dataset(rows, tokenizer, args.max_length, use_chat_template)
    print(stats.describe(), flush=True)
    if not examples:
        raise SystemExit("no usable records after truncation; raise --max-length or check the input file")
    if stats.rows_dropped:
        print(
            f"warning: {stats.rows_dropped} records dropped, see dataset_stats.json for the totals",
            flush=True,
        )
    print("sample prompt tail:", repr(examples[0]["prompt"][-160:]), flush=True)
    print("sample completion:", repr(examples[0]["completion"][:120]), flush=True)

    dataset_stats = stats.to_dict()
    dataset_stats["chat_template"] = use_chat_template
    (output_dir / "dataset_stats.json").write_text(json.dumps(dataset_stats, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(f"prepare-only: wrote {output_dir / 'dataset_stats.json'}", flush=True)
        return

    if args.resume_from_checkpoint is not None:
        checkpoint = Path(args.resume_from_checkpoint)
        if not (checkpoint / "trainer_state.json").is_file():
            raise SystemExit(f"no trainer_state.json under {checkpoint}; cannot resume")

    report_device()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)

    compute_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        dtype=compute_dtype,
        device_map={"": local_rank},  # Explicit placement; never "auto" when the launcher manages devices.
        attn_implementation=args.attn_implementation,
        use_kernels=False,  # Keep local training independent of optional Hub kernel trust checks.
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    print(f"model loaded: {model.get_memory_footprint() / GIB:.2f} GiB of weights", flush=True)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )

    metrics = ConsoleMetricsCallback()
    trainer = SFTTrainer(
        model=model,
        args=build_config(args, output_dir, len(examples)),
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
        peft_config=lora,
        callbacks=[metrics],
    )
    printable = {k: v for k, v in trainer.model.named_parameters() if v.requires_grad}
    for callback in list(trainer.callback_handler.callbacks):  # Keep the log to our own step lines.
        if isinstance(callback, PrinterCallback):
            trainer.remove_callback(callback)
    print(
        f"trainable parameters: {sum(p.numel() for p in printable.values()) / 1e6:.2f}M "
        f"in {len(printable)} tensors",
        flush=True,
    )

    if args.init_from_adapter is not None:
        from peft.utils.save_and_load import set_peft_model_state_dict
        import safetensors.torch

        adapter_path = Path(args.init_from_adapter) / "adapter_model.safetensors"
        if not adapter_path.is_file():
            raise SystemExit(f"adapter file not found: {adapter_path}")
        state_dict = safetensors.torch.load_file(str(adapter_path))
        set_peft_model_state_dict(trainer.model, state_dict)
        print(f"LoRA weights initialized from {args.init_from_adapter}", flush=True)

    checkpoint = None if args.resume_from_checkpoint is None else str(args.resume_from_checkpoint)
    result = trainer.train(resume_from_checkpoint=checkpoint)

    trainer.save_model(str(output_dir))
    trainer.save_state()
    tokenizer.save_pretrained(str(output_dir))

    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    summary = {
        "model": args.model,
        "output_dir": str(output_dir),
        "resumed_from": None if args.resume_from_checkpoint is None else str(args.resume_from_checkpoint),
        "dataset": dataset_stats,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
        "training": {
            "max_length": args.max_length,
            "max_steps": args.max_steps,
            "micro_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "gradient_checkpointing": args.gradient_checkpointing,
            "precision": args.precision,
            "optim": args.optim,
        },
        "result": {
            key: round(value, 4) if isinstance(value, float) else value for key, value in result.metrics.items()
        },
        "checkpoints": [path.name for path in checkpoints],
        "metric_history": metrics.records,
        "peak_memory_gib": max((record["peak_allocated_gib"] for record in metrics.records), default=0.0),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"adapter and tokenizer saved to {output_dir}", flush=True)
    print(f"checkpoints: {[path.name for path in checkpoints] or 'none'}", flush=True)
    if not checkpoints:
        print("warning: no checkpoint directory written; check --save-steps", flush=True)


if __name__ == "__main__":
    main()
