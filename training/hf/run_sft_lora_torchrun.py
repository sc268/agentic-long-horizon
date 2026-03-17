#!/usr/bin/env python3
"""Distributed LoRA SFT trainer for AgentFlow planner traces."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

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

from agentflow_adapter.prompt_hygiene import sanitize_prompt_payload


SYSTEM_PROMPT = (
    "You are a Jira issue-solving planner. "
    "Return exactly one JSON action object. "
    "Allowed action_type values: tool_call, ask_user, final. "
    "If tool_call, include tool_name and tool_args with required fields. "
    "Use completion_missing to choose the next action and reduce missing items each turn. "
    "Do not add prose."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run distributed LoRA SFT on planner traces")
    parser.add_argument("--train-file", type=Path, required=True, help="Path to sft_traces_train.jsonl")
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="HF model id or local path",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names",
    )
    parser.add_argument("--precision", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args()


def _compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _build_user_prompt(task_id: str, step: dict[str, Any]) -> str:
    planner_input = step.get("planner_input", {})
    completion = planner_input.get("completion", {}) if isinstance(planner_input, dict) else {}
    last_observation = step.get("tool_observation", {})
    prompt_payload = {
        "task_id": task_id,
        "user_message": planner_input.get("user_message", ""),
        "memory": planner_input.get("memory", {}),
        "completion": completion,
        "completion_missing": completion.get("missing", []) if isinstance(completion, dict) else [],
        "completion_met": completion.get("met", {}) if isinstance(completion, dict) else {},
        "available_tools": planner_input.get("available_tools", []),
        "recent_actions": planner_input.get("recent_actions", []),
        "loop_hint": planner_input.get("loop_hint", ""),
        "stagnation_steps": int(planner_input.get("stagnation_steps", 0) or 0),
        "last_observation": last_observation if isinstance(last_observation, dict) else {},
        "instruction": "Return ONLY the JSON action object.",
    }
    sanitized_payload, _ = sanitize_prompt_payload(prompt_payload)
    return _compact_json(sanitized_payload)


def _canonicalize_action(planner_output: Any) -> dict[str, Any] | None:
    if not isinstance(planner_output, dict):
        return None
    action_type = str(planner_output.get("action_type", "")).strip()
    if action_type == "tool_call":
        tool_name = str(planner_output.get("tool_name", "")).strip()
        if not tool_name:
            return None
        tool_args = planner_output.get("tool_args", {})
        if not isinstance(tool_args, dict):
            tool_args = {}
        return {
            "action_type": "tool_call",
            "tool_name": tool_name,
            "tool_args": tool_args,
        }
    if action_type == "ask_user":
        question = str(planner_output.get("question", "")).strip()
        if not question:
            return None
        return {
            "action_type": "ask_user",
            "question": question,
        }
    if action_type == "final":
        final_answer = str(planner_output.get("final_answer", "")).strip()
        if not final_answer:
            return None
        return {
            "action_type": "final",
            "final_answer": final_answer,
        }
    return None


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


def load_examples(train_file: Path) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    with train_file.open("r", encoding="utf-8") as f:
        for line in f:
            trace = json.loads(line)
            task_id = trace.get("task_id", "")
            for step in trace.get("steps", []):
                planner_output = step.get("planner_output")
                if not planner_output:
                    continue
                canonical = _canonicalize_action(planner_output)
                if canonical is None:
                    continue
                examples.append(
                    {
                        "task_id": task_id,
                        "user_prompt": _build_user_prompt(task_id, step),
                        "assistant_json": _compact_json(canonical),
                    }
                )
    return examples


def tokenize_examples(
    tokenizer: AutoTokenizer,
    rows: list[dict[str, str]],
    max_length: int,
) -> Dataset:
    packed = []
    for row in rows:
        prompt_text, full_text = _to_chat_text(
            tokenizer=tokenizer,
            user_prompt=row["user_prompt"],
            assistant_json=row["assistant_json"],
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

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_examples = load_examples(args.train_file)
    if args.max_train_samples and args.max_train_samples > 0:
        raw_examples = raw_examples[: args.max_train_samples]
    if len(raw_examples) < 8:
        raise RuntimeError(f"Need more samples to train, got {len(raw_examples)}")

    random.Random(args.seed).shuffle(raw_examples)
    eval_size = max(1, int(math.floor(len(raw_examples) * args.eval_ratio)))
    eval_examples = raw_examples[:eval_size]
    train_examples = raw_examples[eval_size:]

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = tokenize_examples(tokenizer, train_examples, args.max_length)
    eval_dataset = tokenize_examples(tokenizer, eval_examples, args.max_length)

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
        ),
    )

    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, default=str)

    trainer.train()
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(str(args.output_dir / "final_adapter"))


if __name__ == "__main__":
    main()
