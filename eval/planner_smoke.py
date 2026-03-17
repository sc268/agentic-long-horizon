#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter.planner_engine import HFPlannerEngine


def _load_states(dataset_path: Path) -> List[Dict[str, Any]]:
    states: List[Dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            trace = json.loads(line)
            task_id = str(trace.get("task_id", "task-unknown"))
            for step in trace.get("steps", []):
                planner_input = step.get("planner_input", {})
                states.append(
                    {
                        "task_id": task_id,
                        "step_index": int(step.get("step_index", 0)),
                        "user_message": str(planner_input.get("user_message", "")),
                        "memory": planner_input.get("memory", {}) or {},
                        "available_tools": planner_input.get("available_tools", []) or [],
                    }
                )
    return states


def main() -> None:
    parser = argparse.ArgumentParser(description="Planner-only smoke test over sampled states")
    parser.add_argument("--dataset", default="data/datasets/sft_traces_train.jsonl")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--disable-constrained-decode", action="store_true")
    parser.add_argument("--min-parse-success-rate", type=float, default=0.0)
    parser.add_argument("--min-action-canonicalization-rate", type=float, default=0.0)
    parser.add_argument("--min-tool-args-schema-pass-rate", type=float, default=0.0)
    parser.add_argument("--min-constrained-usage-rate", type=float, default=0.0)
    parser.add_argument("--dump-errors", type=int, default=0)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    states = _load_states(Path(args.dataset))
    if not states:
        raise SystemExit(f"No states loaded from {args.dataset}")

    rng = random.Random(args.seed)
    rng.shuffle(states)
    states = states[: max(1, min(args.sample_size, len(states)))]

    planner = HFPlannerEngine(
        base_model=args.base_model,
        adapter_path=(args.adapter_path or None),
        seed=args.seed,
        do_sample=False,
        temperature=0.2,
        top_p=0.9,
        max_new_tokens=args.max_new_tokens,
        local_files_only=True,
        constrained_decode_enabled=not bool(args.disable_constrained_decode),
    )

    parse_success = 0
    action_canonicalization_success = 0
    tool_args_schema_pass = 0
    ok_count = 0
    constrained_decode_count = 0
    schema_name_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    error_examples: List[Dict[str, Any]] = []

    for state in states:
        result = planner.plan_action(
            user_message=state["user_message"],
            memory=state["memory"],
            available_tools=state["available_tools"],
            step_index=state["step_index"],
            max_steps=max(state["step_index"] + 1, 8),
            task_id=state["task_id"],
            last_observation={},
            repair_feedback=None,
        )
        if bool(result.get("parse_success")):
            parse_success += 1
        if bool(result.get("action_schema_valid")):
            action_canonicalization_success += 1
        if bool(result.get("tool_args_schema_valid")):
            tool_args_schema_pass += 1
        if bool(result.get("ok")):
            ok_count += 1
        else:
            error_type = str(result.get("error_type", "unknown"))
            error_counts[error_type] += 1
            if len(error_examples) < int(args.dump_errors):
                error_examples.append(
                    {
                        "task_id": state["task_id"],
                        "step_index": state["step_index"],
                        "error_type": error_type,
                        "error_message": str(result.get("error_message", "")),
                        "raw_output": str(result.get("raw_output", ""))[:500],
                        "parsed_action": result.get("parsed_action"),
                        "planner_meta": result.get("planner_meta", {}),
                    }
                )
        planner_meta = result.get("planner_meta", {}) or {}
        if bool(planner_meta.get("constrained_decode_enabled")):
            constrained_decode_count += 1
        for stage in planner_meta.get("stages", []):
            schema_name = str((stage or {}).get("schema_name", "unknown"))
            schema_name_counts[schema_name] += 1

    n = len(states)
    parse_success_rate = round(parse_success / n, 4)
    action_canonicalization_rate = round(action_canonicalization_success / n, 4)
    tool_args_schema_pass_rate = round(tool_args_schema_pass / n, 4)
    planner_ok_rate = round(ok_count / n, 4)
    constrained_usage_rate = round(constrained_decode_count / n, 4)

    summary = {
        "num_states": n,
        "parse_success_rate": parse_success_rate,
        "action_canonicalization_success_rate": action_canonicalization_rate,
        "tool_args_schema_pass_rate": tool_args_schema_pass_rate,
        "planner_ok_rate": planner_ok_rate,
        "constrained_decode_usage_rate": constrained_usage_rate,
        "schema_name_counts": dict(schema_name_counts),
        "error_counts": dict(error_counts),
        "error_examples": error_examples,
        "config": {
            "dataset": args.dataset,
            "sample_size": args.sample_size,
            "seed": args.seed,
            "base_model": args.base_model,
            "adapter_path": args.adapter_path,
            "max_new_tokens": args.max_new_tokens,
            "constrained_decode_enabled": not bool(args.disable_constrained_decode),
        },
    }
    failed_gates: List[str] = []
    if parse_success_rate < float(args.min_parse_success_rate):
        failed_gates.append(
            f"parse_success_rate {parse_success_rate} < min_parse_success_rate {args.min_parse_success_rate}"
        )
    if action_canonicalization_rate < float(args.min_action_canonicalization_rate):
        failed_gates.append(
            "action_canonicalization_success_rate "
            f"{action_canonicalization_rate} < min_action_canonicalization_rate {args.min_action_canonicalization_rate}"
        )
    if tool_args_schema_pass_rate < float(args.min_tool_args_schema_pass_rate):
        failed_gates.append(
            f"tool_args_schema_pass_rate {tool_args_schema_pass_rate} < min_tool_args_schema_pass_rate {args.min_tool_args_schema_pass_rate}"
        )
    if constrained_usage_rate < float(args.min_constrained_usage_rate):
        failed_gates.append(
            f"constrained_decode_usage_rate {constrained_usage_rate} < min_constrained_usage_rate {args.min_constrained_usage_rate}"
        )
    summary["gate"] = {
        "ok": len(failed_gates) == 0,
        "failed_checks": failed_gates,
    }
    print(json.dumps(summary, ensure_ascii=True))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")

    if failed_gates:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
