#!/usr/bin/env python3
"""Build choice-only SFT dataset from planner traces."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth.pipeline_lib import (
    _build_default_loop_breaker_candidates,
    _build_progress_candidates,
    _dedupe_candidates,
    _prioritize_loop_breaker_candidates,
    _sanitize_tool_args,
    read_jsonl,
    write_json,
    write_jsonl,
)


def _compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _normalize_action(action: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(action, dict):
        return None
    if str(action.get("action_type", "")).strip() != "tool_call":
        return None
    tool_name = str(action.get("tool_name", "")).strip()
    if not tool_name:
        return None
    tool_args = action.get("tool_args", {})
    if not isinstance(tool_args, dict):
        tool_args = {}
    return {
        "action_type": "tool_call",
        "tool_name": tool_name,
        "tool_args": _sanitize_tool_args(tool_name=tool_name, tool_args=tool_args),
    }


def _candidate_matches_action(candidate: Dict[str, Any], action: Dict[str, Any]) -> bool:
    if str(candidate.get("action_type", "")).strip() != "tool_call":
        return False
    if str(candidate.get("tool_name", "")).strip() != str(action.get("tool_name", "")).strip():
        return False
    c_args = candidate.get("tool_args", {})
    a_args = action.get("tool_args", {})
    if not isinstance(c_args, dict) or not isinstance(a_args, dict):
        return False
    for key, c_val in c_args.items():
        if key not in a_args:
            return False
        if a_args[key] != c_val:
            return False
    return True


def _find_choice_index(candidates: List[Dict[str, Any]], action: Dict[str, Any]) -> Optional[int]:
    for idx, candidate in enumerate(candidates):
        if _candidate_matches_action(candidate, action):
            return idx

    tool_name = str(action.get("tool_name", "")).strip()
    if not tool_name:
        return None

    same_tool: List[Tuple[int, Dict[str, Any]]] = []
    for idx, candidate in enumerate(candidates):
        if str(candidate.get("tool_name", "")).strip() == tool_name:
            same_tool.append((idx, candidate))
    if not same_tool:
        return None
    if len(same_tool) == 1:
        return int(same_tool[0][0])

    action_args = action.get("tool_args", {})
    if not isinstance(action_args, dict):
        action_args = {}
    best_index = int(same_tool[0][0])
    best_score = -10**9
    for idx, candidate in same_tool:
        cand_args = candidate.get("tool_args", {})
        if not isinstance(cand_args, dict):
            cand_args = {}
        score = 0
        for key, value in cand_args.items():
            if key not in action_args:
                continue
            if action_args.get(key) == value:
                score += 1
            else:
                score -= 1
        if score > best_score:
            best_score = score
            best_index = int(idx)
    return best_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build choice-only SFT dataset from planner traces")
    parser.add_argument("--trace-file", type=Path, default=Path("data/datasets/sft_traces_train.jsonl"))
    parser.add_argument("--tasks-file", type=Path, default=Path("data/datasets/tasks_train.jsonl"))
    parser.add_argument("--output-train", type=Path, default=Path("data/datasets/choice_sft_train.jsonl"))
    parser.add_argument("--output-val", type=Path, default=Path("data/datasets/choice_sft_val.jsonl"))
    parser.add_argument("--stats-file", type=Path, default=Path("data/datasets/choice_sft_stats.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--loop-break-only",
        action="store_true",
        help="Keep only steps where loop-breaker metadata indicates candidate mode was used.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.trace_file.exists():
        raise FileNotFoundError(f"Trace file not found: {args.trace_file}")
    if not args.tasks_file.exists():
        raise FileNotFoundError(f"Tasks file not found: {args.tasks_file}")
    if args.val_ratio < 0.0 or args.val_ratio >= 1.0:
        raise ValueError("--val-ratio must be in [0.0, 1.0)")

    traces = read_jsonl(args.trace_file)
    tasks = {str(row.get("task_id", "")): row for row in read_jsonl(args.tasks_file)}

    samples: List[Dict[str, Any]] = []
    skipped_no_task = 0
    skipped_no_candidates = 0
    skipped_no_match = 0
    skipped_non_tool_call = 0

    for trace in traces:
        task_id = str(trace.get("task_id", "")).strip()
        task = tasks.get(task_id)
        if not isinstance(task, dict):
            skipped_no_task += 1
            continue

        for step in trace.get("steps", []):
            planner_output = _normalize_action(step.get("planner_output", {}))
            if planner_output is None:
                skipped_non_tool_call += 1
                continue

            planner_input = step.get("planner_input", {})
            if not isinstance(planner_input, dict):
                continue
            memory = planner_input.get("memory", {})
            if not isinstance(memory, dict):
                memory = {}

            completion = planner_input.get("completion", {})
            if isinstance(completion, dict):
                memory = copy.deepcopy(memory)
                memory["completion"] = copy.deepcopy(completion)

            available_tools = planner_input.get("available_tools", [])
            if not isinstance(available_tools, list):
                available_tools = []

            loop_breaker_used = bool(
                isinstance(step.get("planner_output"), dict)
                and isinstance(step.get("planner_output", {}).get("planner_meta"), dict)
                and bool(step.get("planner_output", {}).get("planner_meta", {}).get("loop_breaker_used", False))
            )
            if args.loop_break_only and not loop_breaker_used:
                continue

            candidates = _build_progress_candidates(
                task=task,
                memory=memory,
                allowed_tools=[str(tool) for tool in available_tools],
                confirmation_active=False,
            )
            missing = memory.get("completion", {}).get("missing", [])
            if isinstance(missing, list):
                candidates = _prioritize_loop_breaker_candidates(
                    candidates=_dedupe_candidates(candidates),
                    missing=[str(token) for token in missing],
                )[:4]
            else:
                candidates = _dedupe_candidates(candidates)[:4]
            if not candidates:
                candidates = _build_default_loop_breaker_candidates(
                    task=task,
                    memory=memory,
                    allowed_tools=[str(tool) for tool in available_tools],
                )
            if not candidates:
                skipped_no_candidates += 1
                continue

            choice_index = _find_choice_index(candidates=candidates, action=planner_output)
            if choice_index is None:
                skipped_no_match += 1
                continue

            prompt_payload = {
                "task_id": task_id,
                "step_index": int(step.get("step_index", 0) or 0),
                "user_message": planner_input.get("user_message", ""),
                "completion_missing": (
                    memory.get("completion", {}).get("missing", [])
                    if isinstance(memory.get("completion", {}), dict)
                    else []
                ),
                "stagnation_steps": int(planner_input.get("stagnation_steps", 0) or 0),
                "last_observation": step.get("tool_observation", {}),
                "candidates": [{"index": idx, "action": cand} for idx, cand in enumerate(candidates)],
                "instruction": (
                    "Choose the best candidate action that reduces completion_missing. "
                    "Return ONLY JSON with key choice."
                ),
            }
            samples.append(
                {
                    "input": _compact_json(prompt_payload),
                    "output": _compact_json({"choice": int(choice_index)}),
                    "task_id": task_id,
                    "trace_id": str(trace.get("trace_id", "")),
                    "step_index": int(step.get("step_index", 0) or 0),
                    "candidate_count": len(candidates),
                }
            )

    if not samples:
        raise RuntimeError("No choice-only training samples were produced")

    random.Random(args.seed).shuffle(samples)
    if args.max_samples and args.max_samples > 0:
        samples = samples[: args.max_samples]
    if len(samples) < 8:
        raise RuntimeError(f"Need at least 8 samples, got {len(samples)}")

    val_size = max(1, int(len(samples) * args.val_ratio)) if args.val_ratio > 0 else 0
    if val_size >= len(samples):
        val_size = max(1, len(samples) // 10)
    val_rows = samples[:val_size] if val_size > 0 else []
    train_rows = samples[val_size:] if val_size > 0 else samples
    if not train_rows:
        raise RuntimeError("Training split is empty")

    write_jsonl(args.output_train, train_rows)
    write_jsonl(args.output_val, val_rows)

    choice_hist: Dict[str, int] = {}
    candidate_hist: Dict[str, int] = {}
    for row in samples:
        choice = json.loads(str(row["output"])).get("choice", 0)
        choice_key = str(int(choice))
        choice_hist[choice_key] = choice_hist.get(choice_key, 0) + 1
        cand_key = str(int(row.get("candidate_count", 0)))
        candidate_hist[cand_key] = candidate_hist.get(cand_key, 0) + 1

    stats = {
        "trace_file": str(args.trace_file),
        "tasks_file": str(args.tasks_file),
        "num_traces_total": len(traces),
        "num_samples_total": len(samples),
        "num_samples_train": len(train_rows),
        "num_samples_val": len(val_rows),
        "choice_histogram": choice_hist,
        "candidate_count_histogram": candidate_hist,
        "skipped_no_task": skipped_no_task,
        "skipped_no_candidates": skipped_no_candidates,
        "skipped_no_match": skipped_no_match,
        "skipped_non_tool_call": skipped_non_tool_call,
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "max_samples": int(args.max_samples),
        "loop_break_only": bool(args.loop_break_only),
    }
    write_json(args.stats_file, stats)
    print(json.dumps(stats, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
