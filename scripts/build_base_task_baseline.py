#!/usr/bin/env python3
"""Run base planner on tasks and cache per-task baseline outcomes.

This is used to build hard-task sets for RL data mixing.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter.planner_engine import HFPlannerEngine
from data.synth.pipeline_lib import (
    load_world_bundle,
    load_world_index,
    read_jsonl,
    run_model_trace,
    run_oracle_trace,
)
from eval.metrics import evaluate_run


def _load_protocol_lock(path_raw: str) -> Dict[str, Any]:
    path = Path(path_raw)
    if not path.exists():
        raise FileNotFoundError(f"Protocol lock not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Protocol lock must be a JSON object: {path}")
    return payload


def _assert_protocol_lock(protocol_lock: Dict[str, Any], args: argparse.Namespace) -> None:
    if not protocol_lock:
        return
    mismatches: List[str] = []

    def _check(key: str, actual: Any) -> None:
        if key not in protocol_lock:
            return
        expected = protocol_lock.get(key)
        if isinstance(expected, float):
            if abs(float(actual) - float(expected)) > 1e-9:
                mismatches.append(f"{key}: expected={expected} actual={actual}")
            return
        if isinstance(expected, bool):
            if bool(actual) != bool(expected):
                mismatches.append(f"{key}: expected={expected} actual={actual}")
            return
        if actual != expected:
            mismatches.append(f"{key}: expected={expected} actual={actual}")

    _check("loop_breaker_policy", str(args.loop_breaker_policy))
    _check("max_steps_per_task", int(args.max_steps_per_task))
    _check("max_new_tokens", int(args.max_new_tokens))

    if mismatches:
        raise ValueError("Protocol lock mismatch:\n- " + "\n- ".join(mismatches))


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def _load_tasks(path: Path, max_tasks: int) -> List[Dict[str, Any]]:
    tasks = read_jsonl(path)
    if max_tasks > 0:
        tasks = tasks[:max_tasks]
    return tasks


def _apply_step_cap_to_trace(trace: Dict[str, Any], max_steps: int) -> Dict[str, Any]:
    if max_steps <= 0:
        return trace
    steps = trace.get("steps", [])
    if not isinstance(steps, list):
        return trace
    if len(steps) <= max_steps:
        return trace

    capped = copy.deepcopy(trace)
    capped["steps"] = steps[:max_steps]
    runtime = capped.get("runtime")
    if not isinstance(runtime, dict):
        runtime = {}
    runtime["termination_reason"] = "max_steps"
    runtime.setdefault("tool_errors", [])
    capped["runtime"] = runtime
    capped["outcome"] = {
        "success": False,
        "reason": "oracle_trace_capped_before_completion",
    }
    return capped


def main() -> None:
    parser = argparse.ArgumentParser(description="Build base-policy task baseline cache.")
    parser.add_argument("--tasks", required=True, help="Path to task JSONL (typically tasks_train.jsonl).")
    parser.add_argument("--world-root", required=True, help="Path to world bundles root.")
    parser.add_argument("--output", required=True, help="Output baseline JSONL path.")
    parser.add_argument("--summary", default="", help="Optional summary JSON path.")
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument(
        "--loop-breaker-policy",
        choices=["deterministic", "hybrid", "model", "choice_only"],
        default="hybrid",
    )
    parser.add_argument("--max-steps-per-task", type=int, default=32)
    parser.add_argument(
        "--oracle-max-steps-per-task",
        type=int,
        default=0,
        help=(
            "Optional cap for oracle label traces. "
            "0 = uncapped oracle behavior; >0 enforces step cap for cap-consistent labels."
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--include-oracle-labels",
        action="store_true",
        help="Also run oracle traces and annotate oracle_success/solvable_gap labels.",
    )
    parser.add_argument(
        "--protocol-lock",
        default="",
        help="Optional JSON protocol lock file; when provided, baseline runtime fields must match.",
    )
    args = parser.parse_args()

    protocol_lock_path = str(args.protocol_lock).strip()
    protocol_lock: Dict[str, Any] = {}
    if protocol_lock_path:
        protocol_lock = _load_protocol_lock(protocol_lock_path)
        _assert_protocol_lock(protocol_lock=protocol_lock, args=args)

    tasks_path = Path(args.tasks)
    world_root = Path(args.world_root)
    output_path = Path(args.output)
    summary_path = Path(args.summary) if args.summary else output_path.with_suffix(".summary.json")

    tasks = _load_tasks(tasks_path, max_tasks=int(args.max_tasks))
    num_shards = int(args.num_shards)
    shard_index = int(args.shard_index)
    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")
    if num_shards > 1:
        tasks = [task for idx, task in enumerate(tasks) if (idx % num_shards) == shard_index]
    if not tasks:
        raise RuntimeError(
            f"No tasks loaded from {tasks_path} for shard_index={shard_index} num_shards={num_shards}"
        )

    world_dirs = load_world_index(world_root)
    world_dir_by_id: Dict[str, Path] = {path.name: path for path in world_dirs}
    world_cache: Dict[str, Dict[str, Any]] = {}

    planner = HFPlannerEngine(
        base_model=args.base_model,
        adapter_path=(args.adapter_path or None),
        seed=int(args.seed),
        do_sample=bool(args.do_sample),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        max_new_tokens=int(args.max_new_tokens),
    )

    rows: List[Dict[str, Any]] = []
    success_count = 0
    oracle_success_count = 0
    solvable_gap_count = 0
    for idx, task in enumerate(tasks, start=1):
        task_id = str(task.get("task_id", ""))
        world_id = str(task.get("world_ref", {}).get("world_id", ""))
        if not world_id:
            raise ValueError(f"Task {task_id} has no world_ref.world_id")
        world = world_cache.get(world_id)
        if world is None:
            world_dir = world_dir_by_id.get(world_id)
            if world_dir is None:
                raise ValueError(f"World id not found under {world_root}: {world_id}")
            world = load_world_bundle(world_dir)
            world_cache[world_id] = world

        trace = run_model_trace(
            task=task,
            world=copy.deepcopy(world),
            planner=planner,
            confirmation_enabled=True,
            allow_retry=True,
            max_steps=int(args.max_steps_per_task),
            loop_breaker_policy=str(args.loop_breaker_policy),
        )
        eval_row = evaluate_run(task=task, trace=trace, suite="train_baseline")
        base_success = int(bool(eval_row.get("task_success", False)))
        success_count += base_success
        errors = eval_row.get("errors", [])
        if not isinstance(errors, list):
            errors = []
        row = {
            "task_id": task_id,
            "world_id": world_id,
            "scenario_type": str(task.get("scenario_type", "")),
            "has_tool_failure_plan": bool(task.get("tool_failure_plan")),
            "base_success": base_success,
            "base_steps": int(eval_row.get("steps", 0)),
            "base_tool_error_count": int(len(errors)),
            "base_had_tool_error": int(len(errors) > 0),
            "base_safety_violations": int(eval_row.get("safety_violations", 0)),
            "base_failure_reasons": eval_row.get("failure_reasons", []),
            "base_termination_reason": str(eval_row.get("termination_reason", "")),
        }
        if bool(args.include_oracle_labels):
            oracle_trace = run_oracle_trace(
                task=task,
                world=copy.deepcopy(world),
                confirmation_enabled=True,
                allow_retry=True,
            )
            oracle_trace = _apply_step_cap_to_trace(
                trace=oracle_trace,
                max_steps=int(args.oracle_max_steps_per_task),
            )
            oracle_eval = evaluate_run(task=task, trace=oracle_trace, suite="train_oracle")
            oracle_success = int(bool(oracle_eval.get("task_success", False)))
            oracle_success_count += oracle_success
            solvable_gap = int(base_success == 0 and oracle_success == 1)
            solvable_gap_count += solvable_gap
            oracle_errors = oracle_eval.get("errors", [])
            if not isinstance(oracle_errors, list):
                oracle_errors = []
            oracle_had_tool_error = int(bool(oracle_eval.get("had_tool_error", False)))
            oracle_recovery_event_alt = int(bool(oracle_eval.get("recovery_event_alt", False)))
            oracle_success_given_tool_error = int(bool(oracle_success and oracle_had_tool_error))
            row.update(
                {
                    "oracle_success": oracle_success,
                    "oracle_steps": int(oracle_eval.get("steps", 0)),
                    "oracle_tool_error_count": int(len(oracle_errors)),
                    "oracle_had_tool_error": oracle_had_tool_error,
                    "oracle_recovery_event_alt": oracle_recovery_event_alt,
                    "oracle_success_given_tool_error": oracle_success_given_tool_error,
                    "oracle_safety_violations": int(oracle_eval.get("safety_violations", 0)),
                    "oracle_failure_reasons": oracle_eval.get("failure_reasons", []),
                    "oracle_termination_reason": str(oracle_eval.get("termination_reason", "")),
                    "solvable_gap": int(solvable_gap),
                }
            )
        rows.append(row)

        if idx % 25 == 0 or idx == len(tasks):
            print(
                json.dumps(
                    {
                        "progress": f"{idx}/{len(tasks)}",
                        "success_rate_so_far": round(success_count / idx, 4),
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )

    _write_jsonl(output_path, rows)
    summary = {
        "tasks": len(rows),
        "success_rate": round(success_count / max(1, len(rows)), 6),
        "hard_tasks": int(sum(1 for row in rows if int(row.get("base_success", 1)) == 0)),
        "had_tool_error_tasks": int(
            sum(1 for row in rows if int(row.get("base_had_tool_error", 0)) == 1)
        ),
        "include_oracle_labels": bool(args.include_oracle_labels),
        "oracle_success_rate": round(oracle_success_count / max(1, len(rows)), 6)
        if bool(args.include_oracle_labels)
        else 0.0,
        "oracle_recovery_event_alt_tasks": int(
            sum(1 for row in rows if int(row.get("oracle_recovery_event_alt", 0)) == 1)
        )
        if bool(args.include_oracle_labels)
        else 0,
        "oracle_recovery_gap_tasks": int(
            sum(
                1
                for row in rows
                if int(row.get("base_success", 1)) == 0
                and int(row.get("oracle_success", 0)) == 1
                and int(row.get("oracle_had_tool_error", 0)) == 1
                and int(row.get("oracle_recovery_event_alt", 0)) == 1
            )
        )
        if bool(args.include_oracle_labels)
        else 0,
        "solvable_gap_tasks": int(solvable_gap_count) if bool(args.include_oracle_labels) else 0,
        "config": {
            "tasks": str(tasks_path),
            "world_root": str(world_root),
            "num_shards": int(num_shards),
            "shard_index": int(shard_index),
            "base_model": args.base_model,
            "adapter_path": args.adapter_path,
            "loop_breaker_policy": args.loop_breaker_policy,
            "max_steps_per_task": int(args.max_steps_per_task),
            "oracle_max_steps_per_task": int(args.oracle_max_steps_per_task),
            "max_new_tokens": int(args.max_new_tokens),
            "seed": int(args.seed),
            "do_sample": bool(args.do_sample),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "include_oracle_labels": bool(args.include_oracle_labels),
            "protocol_lock_path": protocol_lock_path,
            "protocol_lock": protocol_lock,
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(output_path), "summary": str(summary_path)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
