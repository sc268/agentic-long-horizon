#!/usr/bin/env python3
"""Distributed LoRA SFT trainer for choice-only planner policy."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, List

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

SYSTEM_PROMPT = (
    "You are a Jira issue-solving planner in choice-only mode. "
    "You are given candidate actions and must return ONLY one JSON object "
    'with key "choice" and an integer index.'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run distributed LoRA SFT for choice-only policy")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, default=Path(""))
    parser.add_argument("--model-name-or-path", type=str, default="google/gemma-3-1b-it")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args()


def _read_jsonl(path: Path) -> List[dict[str, Any]]:
    rows: List[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _to_chat_text(
    tokenizer: AutoTokenizer,
    user_prompt: str,
    assistant_json: str,
) -> tuple[str, str]:
    messages_prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    messages_full = messages_prompt + [{"role": "assistant", "content": assistant_json}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        prompt_text = tokenizer.apply_chat_template(
            messages_prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = tokenizer.apply_chat_template(
            messages_full,
            tokenize=False,
            add_generation_prompt=False,
        )
        return prompt_text, full_text
    prompt_text = (
        f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{user_prompt}\n<|assistant|>\n"
    )
    full_text = f"{prompt_text}{assistant_json}"
    return prompt_text, full_text


def _tokenize_examples(
    tokenizer: AutoTokenizer,
    rows: List[dict[str, str]],
    max_length: int,
) -> Dataset:
    packed: List[dict[str, Any]] = []
    for row in rows:
        prompt_text, full_text = _to_chat_text(
            tokenizer=tokenizer,
            user_prompt=row["input"],
            assistant_json=row["output"],
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
        full = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )
        input_ids = full["input_ids"]
        labels = input_ids.copy()
        prompt_len = min(len(prompt_ids), len(labels))
        for idx in range(prompt_len):
            labels[idx] = -100
        if all(label == -100 for label in labels):
            continue
        packed.append(
            {
                "input_ids": input_ids,
                "attention_mask": full["attention_mask"],
                "labels": labels,
            }
        )
    if not packed:
        raise RuntimeError("No training samples were produced after tokenization.")
    return Dataset.from_list(packed)


def main() -> None:
    args = parse_args()
    if not args.train_file.exists():
        raise FileNotFoundError(f"Train file not found: {args.train_file}")
    if args.eval_ratio < 0.0 or args.eval_ratio >= 1.0:
        raise ValueError("--eval-ratio must be in [0.0, 1.0)")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows_raw = _read_jsonl(args.train_file)
    if args.max_train_samples and args.max_train_samples > 0:
        train_rows_raw = train_rows_raw[: args.max_train_samples]
    if len(train_rows_raw) < 8:
        raise RuntimeError(f"Need at least 8 training samples, got {len(train_rows_raw)}")

    random.Random(args.seed).shuffle(train_rows_raw)
    val_rows_raw: List[dict[str, Any]]
    if args.val_file and str(args.val_file).strip() and args.val_file.exists():
        val_rows_raw = _read_jsonl(args.val_file)
    else:
        eval_size = max(1, int(math.floor(len(train_rows_raw) * args.eval_ratio)))
        val_rows_raw = train_rows_raw[:eval_size]
        train_rows_raw = train_rows_raw[eval_size:]

    train_examples = [
        {"input": str(row.get("input", "")), "output": str(row.get("output", ""))}
        for row in train_rows_raw
        if isinstance(row, dict) and row.get("input") and row.get("output")
    ]
    val_examples = [
        {"input": str(row.get("input", "")), "output": str(row.get("output", ""))}
        for row in val_rows_raw
        if isinstance(row, dict) and row.get("input") and row.get("output")
    ]
    if not train_examples or not val_examples:
        raise RuntimeError("Empty train/val examples after filtering")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = _tokenize_examples(tokenizer, train_examples, args.max_length)
    eval_dataset = _tokenize_examples(tokenizer, val_examples, args.max_length)

    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.config.pad_token_id = tokenizer.pad_token_id

    target_modules = [name.strip() for name in args.lora_target_modules.split(",") if name.strip()]
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.precision == "bf16",
        fp16=args.precision == "fp16",
        ddp_find_unused_parameters=False,
        report_to=[],
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
            return_tensors="pt",
            padding=True,
        ),
    )

    trainer.train()
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(str(args.output_dir / "final_adapter"))

    train_metrics = trainer.evaluate(eval_dataset=train_dataset, metric_key_prefix="train")
    eval_metrics = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix="eval")
    metrics = {
        "train_examples": len(train_examples),
        "eval_examples": len(val_examples),
        "train_dataset_size": len(train_dataset),
        "eval_dataset_size": len(eval_dataset),
        "model_name_or_path": args.model_name_or_path,
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "precision": args.precision,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, "metrics_file": str(args.output_dir / "metrics.json")}, ensure_ascii=True))


if __name__ == "__main__":
    main()
