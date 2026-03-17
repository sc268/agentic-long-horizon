#!/usr/bin/env python3
"""Build a NeMo-RL GRPO dataset from planner traces.

Supports baseline-aware hard-task mixing so RL can focus on tasks where
the base policy fails (or where tool-failure recovery is needed).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter.prompt_hygiene import sanitize_prompt_payload


def _compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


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


def _build_input_payload(trace: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    planner_input = step.get("planner_input", {})
    if not isinstance(planner_input, dict):
        planner_input = {}

    payload: dict[str, Any] = {
        "task_id": trace.get("task_id", ""),
        "trace_id": trace.get("trace_id", ""),
        "step_index": int(step.get("step_index", 0) or 0),
        "user_message": planner_input.get("user_message", ""),
        "memory": planner_input.get("memory", {}),
        "available_tools": planner_input.get("available_tools", []),
    }

    for key in (
        "completion",
        "completion_missing",
        "completion_met",
        "recent_actions",
        "loop_hint",
        "stagnation_steps",
        "last_observation",
    ):
        if key in planner_input:
            payload[key] = planner_input[key]

    sanitized_payload, _ = sanitize_prompt_payload(payload)
    return sanitized_payload if isinstance(sanitized_payload, dict) else payload


def _as_str_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def _is_closure_only_missing(missing: List[str]) -> bool:
    if not missing:
        return False
    for token in missing:
        normalized = str(token).strip()
        if not normalized:
            continue
        if (
            normalized.startswith("status:")
            or normalized == "status_done"
            or normalized.startswith("label:")
            or normalized.startswith("label_")
            or normalized == "comment_required"
            or normalized.startswith("comment_")
        ):
            continue
        return False
    return True


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def _parse_csv_paths(raw: str) -> list[Path]:
    out: list[Path] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        out.append(Path(token))
    return out


def _load_baseline_map(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Baseline file not found: {path}")
    rows = _read_jsonl(path)
    mapping: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        task_id = str(row.get("task_id", "")).strip()
        if not task_id:
            continue
        mapping[task_id] = row
    return mapping


def _load_task_meta(manifests: Iterable[Path]) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    for path in manifests:
        if not path.exists():
            raise FileNotFoundError(f"Task manifest not found: {path}")
        for row in _read_jsonl(path):
            task_id = str(row.get("task_id", "")).strip()
            if not task_id:
                continue
            tool_failure_plan = row.get("tool_failure_plan")
            meta[task_id] = {
                "scenario_type": str(row.get("scenario_type", "")).strip(),
                "has_tool_failure_plan": bool(tool_failure_plan),
            }
    return meta


def _sample_with_replacement(
    rng: random.Random,
    pool: List[Dict[str, Any]],
    n: int,
) -> List[Dict[str, Any]]:
    if n <= 0:
        return []
    if not pool:
        return []
    if n <= len(pool):
        return rng.sample(pool, n)
    return [pool[rng.randrange(len(pool))] for _ in range(n)]


def _build_hard_mix(
    rng: random.Random,
    all_samples: List[Dict[str, Any]],
    hard_ratio: float,
    toolfail_ratio: float,
    target_size: int,
    anchor_task_pool: str = "all_non_hard",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    hard_pool = [row for row in all_samples if bool(row.get("is_hard_task", False))]
    toolfail_pool = [
        row
        for row in all_samples
        if bool(row.get("is_toolfail_task", False)) and not bool(row.get("is_hard_task", False))
    ]
    if anchor_task_pool == "base_success":
        # Anchor tasks defend against regressions on tasks the base policy already solves.
        normal_pool = [
            row
            for row in all_samples
            if int(row.get("base_success", 1)) == 1
            and not bool(row.get("is_hard_task", False))
            and not bool(row.get("is_toolfail_task", False))
        ]
    else:
        normal_pool = [
            row
            for row in all_samples
            if not bool(row.get("is_hard_task", False)) and not bool(row.get("is_toolfail_task", False))
        ]

    if target_size < 1:
        return [], {
            "target_size": 0,
            "selected_hard": 0,
            "selected_toolfail": 0,
            "selected_normal": 0,
            "pool_hard": len(hard_pool),
            "pool_toolfail": len(toolfail_pool),
            "pool_normal": len(normal_pool),
        }

    hard_target = max(0, int(round(float(target_size) * hard_ratio)))
    toolfail_target = max(0, int(round(float(target_size) * toolfail_ratio)))
    if hard_target + toolfail_target > target_size:
        overflow = (hard_target + toolfail_target) - target_size
        toolfail_target = max(0, toolfail_target - overflow)
    normal_target = max(0, target_size - hard_target - toolfail_target)

    selected_hard = _sample_with_replacement(rng=rng, pool=hard_pool, n=hard_target)
    selected_toolfail = _sample_with_replacement(
        rng=rng, pool=toolfail_pool, n=toolfail_target
    )
    selected_normal = _sample_with_replacement(rng=rng, pool=normal_pool, n=normal_target)

    selected = selected_hard + selected_toolfail + selected_normal
    backfill_count = 0
    if len(selected) < target_size:
        backfill = _sample_with_replacement(
            rng=rng,
            pool=all_samples,
            n=target_size - len(selected),
        )
        backfill_count = len(backfill)
        selected.extend(backfill)
    rng.shuffle(selected)

    return selected[:target_size], {
        "target_size": int(target_size),
        "selected_hard": len(selected_hard),
        "selected_toolfail": len(selected_toolfail),
        "selected_normal": len(selected_normal),
        "selected_backfill": int(backfill_count),
        "pool_hard": len(hard_pool),
        "pool_toolfail": len(toolfail_pool),
        "pool_normal": len(normal_pool),
        "anchor_task_pool": str(anchor_task_pool),
    }


def _resolve_hard_task_label(
    baseline_row: Dict[str, Any],
    hard_task_definition: str,
    allow_base_fallback_when_oracle_missing: bool,
) -> Tuple[bool, bool]:
    """
    Returns (is_hard_task, used_oracle_signal).
    """
    base_success = int(bool(baseline_row.get("base_success", baseline_row.get("task_success", 1))))
    if hard_task_definition == "base_fail":
        return bool(base_success == 0), False

    if hard_task_definition == "solvable_gap":
        if "oracle_success" in baseline_row:
            oracle_success = int(bool(baseline_row.get("oracle_success", 0)))
            return bool(base_success == 0 and oracle_success == 1), True
    elif hard_task_definition == "recovery_gap":
        if "oracle_success" in baseline_row:
            oracle_success = int(bool(baseline_row.get("oracle_success", 0)))
            oracle_had_tool_error = int(bool(baseline_row.get("oracle_had_tool_error", 0)))
            oracle_recovery_event_alt = int(bool(baseline_row.get("oracle_recovery_event_alt", 0)))
            return bool(
                base_success == 0
                and oracle_success == 1
                and oracle_had_tool_error == 1
                and oracle_recovery_event_alt == 1
            ), True

    if allow_base_fallback_when_oracle_missing:
        return bool(base_success == 0), False
    return False, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build NeMo-RL GRPO dataset from planner traces")
    parser.add_argument(
        "--trace-file",
        type=Path,
        default=Path("data/datasets/sft_traces_train.jsonl"),
    )
    parser.add_argument(
        "--output-train",
        type=Path,
        default=Path("data/datasets/nemo_grpo_train.jsonl"),
    )
    parser.add_argument(
        "--output-val",
        type=Path,
        default=Path("data/datasets/nemo_grpo_val.jsonl"),
    )
    parser.add_argument(
        "--stats-file",
        type=Path,
        default=Path("data/datasets/nemo_grpo_dataset_stats.json"),
    )
    parser.add_argument(
        "--action-types",
        type=str,
        default="tool_call,final",
        help="Comma-separated action types to include",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--baseline-file",
        type=Path,
        default=None,
        help="Optional JSONL baseline keyed by task_id (from base policy run).",
    )
    parser.add_argument(
        "--task-manifests",
        type=str,
        default="",
        help="Comma-separated task manifest JSONL files for scenario/toolfail metadata.",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=["uniform", "hard_mix"],
        default="uniform",
        help="uniform: random sample; hard_mix: oversample hard/toolfail tasks.",
    )
    parser.add_argument(
        "--hard-task-ratio",
        type=float,
        default=0.7,
        help="Target fraction from hard tasks (base_success==0) for hard_mix mode.",
    )
    parser.add_argument(
        "--toolfail-task-ratio",
        type=float,
        default=0.0,
        help="Target fraction from toolfail tasks for hard_mix mode.",
    )
    parser.add_argument(
        "--include-baseline-in-input",
        action="store_true",
        help="Include compact baseline metadata in the planner input payload.",
    )
    parser.add_argument(
        "--anchor-task-pool",
        choices=["all_non_hard", "base_success"],
        default="all_non_hard",
        help=(
            "How to construct the anchor (normal) pool in hard_mix mode. "
            "all_non_hard: any non-hard non-toolfail samples. "
            "base_success: only tasks where base_success==1."
        ),
    )
    parser.add_argument(
        "--hard-task-definition",
        choices=["base_fail", "solvable_gap", "recovery_gap"],
        default="base_fail",
        help=(
            "base_fail: hard if base_success==0. "
            "solvable_gap: hard if base_success==0 AND oracle_success==1. "
            "recovery_gap: hard if base_success==0 AND oracle_success==1 AND "
            "oracle_had_tool_error==1 AND oracle_recovery_event_alt==1."
        ),
    )
    parser.add_argument(
        "--allow-base-fallback-when-oracle-missing",
        action="store_true",
        help=(
            "When hard-task-definition=solvable_gap and oracle labels are missing, "
            "fallback to base_fail."
        ),
    )
    parser.add_argument(
        "--restrict-to-hard-tasks",
        action="store_true",
        help="Keep only hard tasks before train/val split.",
    )
    parser.add_argument(
        "--include-failed-traces",
        action="store_true",
        help="Include traces with outcome.success=false",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.trace_file.exists():
        raise FileNotFoundError(f"Trace file not found: {args.trace_file}")
    if args.val_ratio < 0.0 or args.val_ratio >= 1.0:
        raise ValueError("--val-ratio must be in [0.0, 1.0)")
    if args.hard_task_ratio < 0.0 or args.hard_task_ratio > 1.0:
        raise ValueError("--hard-task-ratio must be in [0.0, 1.0]")
    if args.toolfail_task_ratio < 0.0 or args.toolfail_task_ratio > 1.0:
        raise ValueError("--toolfail-task-ratio must be in [0.0, 1.0]")
    if args.hard_task_ratio + args.toolfail_task_ratio > 1.0:
        raise ValueError("--hard-task-ratio + --toolfail-task-ratio must be <= 1.0")

    include_action_types = {
        token.strip()
        for token in args.action_types.split(",")
        if token.strip()
    }
    if not include_action_types:
        raise ValueError("No action types selected")

    baseline_map = _load_baseline_map(args.baseline_file)
    task_meta = _load_task_meta(_parse_csv_paths(args.task_manifests))

    traces = _read_jsonl(args.trace_file)
    trace_error_task_ids: set[str] = set()
    for trace in traces:
        task_id = str(trace.get("task_id", "")).strip()
        if not task_id:
            continue
        for step in trace.get("steps", []):
            observation = step.get("tool_observation")
            if isinstance(observation, dict) and not bool(observation.get("ok", True)):
                trace_error_task_ids.add(task_id)
                break

    samples: list[dict[str, Any]] = []
    skipped_non_success = 0
    skipped_action = 0
    rows_with_oracle_signal = 0
    rows_without_oracle_signal = 0

    for trace in traces:
        success = bool(trace.get("outcome", {}).get("success", False))
        if not args.include_failed_traces and not success:
            skipped_non_success += 1
            continue
        steps = trace.get("steps", [])
        if not isinstance(steps, list):
            steps = []
        for step_idx, step in enumerate(steps):
            canonical = _canonicalize_action(step.get("planner_output"))
            if canonical is None:
                skipped_action += 1
                continue
            if canonical["action_type"] not in include_action_types:
                skipped_action += 1
                continue
            prompt_payload = _build_input_payload(trace=trace, step=step)
            completion_obj = prompt_payload.get("completion", {})
            completion_missing = _as_str_list(prompt_payload.get("completion_missing"))
            if not completion_missing and isinstance(completion_obj, dict):
                completion_missing = _as_str_list(completion_obj.get("missing"))
            completion_met: Dict[str, Any] = {}
            if isinstance(completion_obj, dict):
                met_obj = completion_obj.get("met")
                if isinstance(met_obj, dict):
                    completion_met = met_obj
            if not completion_met:
                maybe_met = prompt_payload.get("completion_met")
                if isinstance(maybe_met, dict):
                    completion_met = maybe_met
            stagnation_steps = int(prompt_payload.get("stagnation_steps", 0) or 0)
            loop_hint_present = int(bool(str(prompt_payload.get("loop_hint", "")).strip()))
            closure_only_missing = _is_closure_only_missing(completion_missing)
            needs_evidence_queries = int("evidence_queries" in set(completion_missing))
            task_id = str(trace.get("task_id", "")).strip()
            baseline_row = baseline_map.get(task_id, {})
            task_row = task_meta.get(task_id, {})
            has_baseline = bool(baseline_row)
            base_success = int(bool(baseline_row.get("base_success", baseline_row.get("task_success", 1))))
            base_steps = int(baseline_row.get("base_steps", baseline_row.get("steps", 0)) or 0)
            base_tool_error_count = int(
                baseline_row.get(
                    "base_tool_error_count",
                    len(baseline_row.get("errors", []))
                    if isinstance(baseline_row.get("errors"), list)
                    else 0,
                )
                or 0
            )
            base_had_tool_error = int(bool(base_tool_error_count > 0 or baseline_row.get("base_had_tool_error", 0)))
            is_hard_task, used_oracle_signal = _resolve_hard_task_label(
                baseline_row=baseline_row,
                hard_task_definition=str(args.hard_task_definition),
                allow_base_fallback_when_oracle_missing=bool(args.allow_base_fallback_when_oracle_missing),
            )
            if baseline_row:
                if used_oracle_signal:
                    rows_with_oracle_signal += 1
                else:
                    rows_without_oracle_signal += 1
            is_toolfail_task = bool(task_row.get("has_tool_failure_plan", False)) or bool(
                task_id in trace_error_task_ids
            )
            scenario_type = str(task_row.get("scenario_type", "")).strip()
            previous_step = steps[step_idx - 1] if step_idx > 0 else {}
            previous_observation = (
                previous_step.get("tool_observation", {}) if isinstance(previous_step, dict) else {}
            )
            if not isinstance(previous_observation, dict):
                previous_observation = {}
            recovery_required = bool(previous_observation) and not bool(
                previous_observation.get("ok", True)
            )
            recovery_error_type = str(
                previous_observation.get("error_type", previous_observation.get("error", ""))
            ).strip()
            recovery_failed_tool = str(previous_observation.get("tool_name", "")).strip()
            if not recovery_failed_tool and isinstance(previous_step, dict):
                planner_prev = previous_step.get("planner_output", {})
                if isinstance(planner_prev, dict):
                    recovery_failed_tool = str(planner_prev.get("tool_name", "")).strip()
            target_action_type = str(canonical.get("action_type", "")).strip()
            target_tool_name = (
                str(canonical.get("tool_name", "")).strip()
                if target_action_type == "tool_call"
                else ""
            )
            if args.include_baseline_in_input and baseline_row:
                prompt_payload["base_policy"] = {
                    "success": int(base_success),
                    "steps": int(base_steps),
                    "tool_error_count": int(base_tool_error_count),
                    "had_tool_error": int(base_had_tool_error),
                }
            samples.append(
                {
                    "input": _compact_json(prompt_payload),
                    "output": _compact_json(canonical),
                    "task_id": task_id,
                    "trace_id": trace.get("trace_id", ""),
                    "step_index": int(step.get("step_index", 0) or 0),
                    "base_success": int(base_success),
                    "base_steps": int(base_steps),
                    "base_tool_error_count": int(base_tool_error_count),
                    "base_had_tool_error": int(base_had_tool_error),
                    "oracle_success": int(bool(baseline_row.get("oracle_success", 0)))
                    if "oracle_success" in baseline_row
                    else None,
                    "oracle_had_tool_error": int(bool(baseline_row.get("oracle_had_tool_error", 0)))
                    if "oracle_had_tool_error" in baseline_row
                    else None,
                    "oracle_recovery_event_alt": int(bool(baseline_row.get("oracle_recovery_event_alt", 0)))
                    if "oracle_recovery_event_alt" in baseline_row
                    else None,
                    "is_recovery_gap": int(
                        int(base_success) == 0
                        and int(bool(baseline_row.get("oracle_success", 0))) == 1
                        and int(bool(baseline_row.get("oracle_had_tool_error", 0))) == 1
                        and int(bool(baseline_row.get("oracle_recovery_event_alt", 0))) == 1
                    ),
                    "has_baseline": bool(has_baseline),
                    "is_hard_task": bool(is_hard_task),
                    "used_oracle_signal": bool(used_oracle_signal),
                    "is_toolfail_task": bool(is_toolfail_task),
                    "recovery_required": int(bool(recovery_required)),
                    "recovery_error_type": recovery_error_type,
                    "recovery_failed_tool": recovery_failed_tool,
                    "recovery_target_action_type": target_action_type,
                    "recovery_target_tool": target_tool_name,
                    "scenario_type": scenario_type,
                    "completion_missing": completion_missing,
                    "completion_met": completion_met,
                    "completion_missing_count": int(len(completion_missing)),
                    "closure_only_missing": int(bool(closure_only_missing)),
                    "needs_evidence_queries": int(needs_evidence_queries),
                    "stagnation_steps": int(stagnation_steps),
                    "loop_hint_present": int(loop_hint_present),
                }
            )

    if not samples:
        raise RuntimeError("No usable samples were produced")

    rng = random.Random(args.seed)
    rng.shuffle(samples)

    if bool(args.restrict_to_hard_tasks):
        samples = [row for row in samples if bool(row.get("is_hard_task", False))]
        if not samples:
            raise RuntimeError(
                "No hard-task samples available after --restrict-to-hard-tasks "
                f"with hard-task-definition={args.hard_task_definition}"
            )

    target_size = len(samples)
    if args.max_samples and args.max_samples > 0:
        target_size = min(target_size, int(args.max_samples))

    sampling_stats: Dict[str, Any] = {"mode": str(args.sampling_mode)}
    if args.sampling_mode == "hard_mix":
        mixed, mix_stats = _build_hard_mix(
            rng=rng,
            all_samples=samples,
            hard_ratio=float(args.hard_task_ratio),
            toolfail_ratio=float(args.toolfail_task_ratio),
            target_size=target_size,
            anchor_task_pool=str(args.anchor_task_pool),
        )
        samples = mixed
        sampling_stats.update(mix_stats)
    else:
        samples = samples[:target_size]
        sampling_stats.update(
            {
                "target_size": int(target_size),
                "selected_hard": int(sum(1 for row in samples if bool(row.get("is_hard_task", False)))),
                "selected_toolfail": int(sum(1 for row in samples if bool(row.get("is_toolfail_task", False)))),
            }
        )

    if len(samples) < 8:
        raise RuntimeError(f"Need at least 8 samples, got {len(samples)}")

    val_size = max(1, int(len(samples) * args.val_ratio)) if args.val_ratio > 0 else 0
    if val_size >= len(samples):
        val_size = max(1, len(samples) // 10)
    val_rows = samples[:val_size] if val_size > 0 else []
    train_rows = samples[val_size:] if val_size > 0 else samples
    if not train_rows:
        raise RuntimeError("Training split is empty")

    _write_jsonl(args.output_train, train_rows)
    _write_jsonl(args.output_val, val_rows)

    input_lengths = [len(row["input"]) for row in samples]
    output_lengths = [len(row["output"]) for row in samples]
    stats = {
        "trace_file": str(args.trace_file),
        "baseline_file": str(args.baseline_file) if args.baseline_file else "",
        "task_manifests": [str(path) for path in _parse_csv_paths(args.task_manifests)],
        "include_action_types": sorted(include_action_types),
        "num_traces_total": len(traces),
        "num_samples_total": len(samples),
        "num_samples_train": len(train_rows),
        "num_samples_val": len(val_rows),
        "skipped_non_success_traces": skipped_non_success,
        "skipped_steps_due_to_action_filter": skipped_action,
        "input_len_chars": {
            "min": min(input_lengths),
            "max": max(input_lengths),
            "avg": round(sum(input_lengths) / len(input_lengths), 2),
        },
        "output_len_chars": {
            "min": min(output_lengths),
            "max": max(output_lengths),
            "avg": round(sum(output_lengths) / len(output_lengths), 2),
        },
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "max_samples": args.max_samples,
        "sampling_mode": args.sampling_mode,
        "hard_task_ratio": float(args.hard_task_ratio),
        "toolfail_task_ratio": float(args.toolfail_task_ratio),
        "anchor_task_pool": str(args.anchor_task_pool),
        "hard_task_definition": str(args.hard_task_definition),
        "allow_base_fallback_when_oracle_missing": bool(args.allow_base_fallback_when_oracle_missing),
        "restrict_to_hard_tasks": bool(args.restrict_to_hard_tasks),
        "sampling_stats": sampling_stats,
        "baseline_coverage": {
            "num_tasks_with_baseline": len(baseline_map),
            "num_samples_with_baseline": int(sum(1 for row in samples if bool(row.get("has_baseline", False)))),
            "num_hard_samples": int(sum(1 for row in samples if bool(row.get("is_hard_task", False)))),
            "num_toolfail_samples": int(sum(1 for row in samples if bool(row.get("is_toolfail_task", False)))),
            "num_recovery_required_samples": int(
                sum(1 for row in samples if int(row.get("recovery_required", 0)) == 1)
            ),
            "num_recovery_gap_samples": int(sum(1 for row in samples if int(row.get("is_recovery_gap", 0)) == 1)),
            "num_samples_with_oracle_signal": int(
                sum(1 for row in samples if bool(row.get("used_oracle_signal", False)))
            ),
            "rows_with_oracle_signal_before_sampling": int(rows_with_oracle_signal),
            "rows_without_oracle_signal_before_sampling": int(rows_without_oracle_signal),
        },
    }
    args.stats_file.parent.mkdir(parents=True, exist_ok=True)
    with args.stats_file.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=True)

    print(json.dumps(stats, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
