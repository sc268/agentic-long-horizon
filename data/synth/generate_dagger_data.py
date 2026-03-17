#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter.planner_engine import HFPlannerEngine
from data.synth.pipeline_lib import (
    _build_default_loop_breaker_candidates,
    _build_progress_candidates,
    _dedupe_candidates,
    _first_initial_observation,
    _prioritize_loop_breaker_candidates,
    load_world_bundle,
    load_world_index,
    read_jsonl,
    run_model_trace,
    run_oracle_trace,
    write_jsonl,
)
from eval.metrics import evaluate_run


def _load_world_cache(world_root: Path) -> Dict[str, Dict[str, Any]]:
    world_cache: Dict[str, Dict[str, Any]] = {}
    for world_dir in load_world_index(world_root):
        world = load_world_bundle(world_dir)
        world_cache[world["world_id"]] = world
    return world_cache


def _is_trigger_step(
    step: Dict[str, Any],
    step_index: int,
    total_steps: int,
    min_stagnation_steps: int,
) -> bool:
    planner_input = step.get("planner_input", {})
    planner_output = step.get("planner_output", {})
    tool_observation = step.get("tool_observation", {})

    stagnation_steps = int(planner_input.get("stagnation_steps", 0) or 0)
    completion = planner_input.get("completion", {})
    missing = completion.get("missing", []) if isinstance(completion, dict) else []
    loop_break_used = False
    planner_meta = planner_output.get("planner_meta", {})
    if isinstance(planner_meta, dict):
        loop_break_used = bool(planner_meta.get("loop_breaker_used", False))

    tool_error = isinstance(tool_observation, dict) and tool_observation and not bool(tool_observation.get("ok", True))
    near_termination = bool(missing) and (step_index >= max(0, total_steps - 6))

    if stagnation_steps >= min_stagnation_steps:
        return True
    if loop_break_used:
        return True
    if tool_error:
        return True
    if near_termination:
        return True
    return False


def _canonicalize_action(candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(candidate, dict):
        return None
    action_type = str(candidate.get("action_type", "")).strip()
    if action_type == "tool_call":
        tool_name = str(candidate.get("tool_name", "")).strip()
        tool_args = candidate.get("tool_args", {})
        if not tool_name or not isinstance(tool_args, dict):
            return None
        return {
            "action_type": "tool_call",
            "tool_name": tool_name,
            "tool_args": tool_args,
        }
    if action_type == "ask_user":
        question = str(candidate.get("question", "")).strip()
        if not question:
            return None
        return {
            "action_type": "ask_user",
            "question": question,
        }
    if action_type == "final":
        final_answer = str(candidate.get("final_answer", "")).strip()
        if not final_answer:
            return None
        return {
            "action_type": "final",
            "final_answer": final_answer,
        }
    return None


def _oracle_next_action_from_state(
    task: Dict[str, Any],
    memory: Dict[str, Any],
    available_tools: List[str],
) -> Optional[Dict[str, Any]]:
    completion = memory.get("completion", {})
    missing = completion.get("missing", []) if isinstance(completion, dict) else []
    if not missing:
        return {
            "action_type": "final",
            "final_answer": "All required criteria are satisfied. Prepare final summary.",
        }

    candidates = _build_progress_candidates(
        task=task,
        memory=memory,
        allowed_tools=available_tools,
        confirmation_active=True,
    )
    candidates = _prioritize_loop_breaker_candidates(
        candidates=_dedupe_candidates(candidates),
        missing=missing if isinstance(missing, list) else [],
    )
    if not candidates:
        candidates = _build_default_loop_breaker_candidates(
            task=task,
            memory=memory,
            allowed_tools=available_tools,
        )
    if not candidates:
        return None
    return _canonicalize_action(candidates[0])


def _build_dagger_trace(
    task: Dict[str, Any],
    source_step: Dict[str, Any],
    oracle_action: Dict[str, Any],
    sample_index: int,
) -> Dict[str, Any]:
    return {
        "trace_id": f"dagger-{task['task_id']}-{sample_index:03d}",
        "task_id": task["task_id"],
        "model_role": "planner",
        "steps": [
            {
                "step_index": 0,
                "planner_input": copy.deepcopy(source_step.get("planner_input", {})),
                "planner_output": copy.deepcopy(oracle_action),
                "tool_observation": copy.deepcopy(source_step.get("tool_observation")),
                "verifier": {
                    "checks": ["dagger_oracle_next_action"],
                    "pass": True,
                    "notes": "Generated from stalled/toolfail-triggered state",
                },
            }
        ],
        "final_answer": "",
        "final_state": {},
        "outcome": {
            "success": True,
            "reason": "dagger_oracle_next_action",
        },
    }


def _build_real_failure_pair(
    pair_index: int,
    task: Dict[str, Any],
    oracle_trace: Dict[str, Any],
    failed_trace: Dict[str, Any],
) -> Dict[str, Any]:
    eval_row = evaluate_run(task=task, trace=failed_trace, suite="eval")
    rejection_tags = list(eval_row.get("failure_reasons", []) or [])
    runtime_invalid = failed_trace.get("runtime", {}).get("invalid_kinds", []) or []
    for token in runtime_invalid:
        token_str = str(token).strip()
        if token_str and token_str not in rejection_tags:
            rejection_tags.append(token_str)
    if not rejection_tags:
        rejection_tags = ["task_failed"]

    return {
        "pair_id": f"realfail-{pair_index:06d}",
        "task_id": task["task_id"],
        "prompt_snapshot": {
            "user_message": task.get("initial_user_message", ""),
            "initial_observation": _first_initial_observation(failed_trace),
        },
        "chosen": {
            "steps": copy.deepcopy(oracle_trace.get("steps", [])),
            "final_answer": oracle_trace.get("final_answer", ""),
        },
        "rejected": {
            "steps": copy.deepcopy(failed_trace.get("steps", [])),
            "final_answer": failed_trace.get("final_answer", ""),
        },
        "rejection_tags": rejection_tags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DAgger SFT samples and real-failure DPO pairs")
    parser.add_argument("--tasks-train", default="data/datasets/tasks_train.jsonl")
    parser.add_argument("--world-root", default="data/synth/worlds")
    parser.add_argument("--output-dir", default="data/datasets")
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--max-tasks", type=int, default=0, help="0 = all")
    parser.add_argument("--max-steps-per-task", type=int, default=32)
    parser.add_argument("--loop-breaker-policy", choices=["deterministic", "hybrid", "model"], default="hybrid")
    parser.add_argument("--dagger-max-samples-per-task", type=int, default=3)
    parser.add_argument("--min-stagnation-steps", type=int, default=1)
    parser.add_argument("--include-successful", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tasks = read_jsonl(Path(args.tasks_train))
    if args.max_tasks and args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]
    if not tasks:
        raise SystemExit("No training tasks found")

    world_cache = _load_world_cache(Path(args.world_root))
    if not world_cache:
        raise SystemExit(f"No worlds found under {args.world_root}")

    planner = HFPlannerEngine(
        base_model=args.base_model,
        adapter_path=args.adapter_path or None,
        seed=args.seed,
        do_sample=False,
        temperature=0.2,
        top_p=0.9,
        max_new_tokens=96,
        local_files_only=True,
        constrained_decode_enabled=True,
    )

    dagger_traces: List[Dict[str, Any]] = []
    dpo_pairs_real_failures: List[Dict[str, Any]] = []
    model_rollouts: List[Dict[str, Any]] = []
    skipped_missing_world = 0
    failed_task_count = 0
    trigger_count = 0
    pair_index = 0

    for task in tasks:
        world_id = task.get("world_ref", {}).get("world_id")
        world = world_cache.get(str(world_id))
        if world is None:
            skipped_missing_world += 1
            continue

        model_trace = run_model_trace(
            task=task,
            world=world,
            planner=planner,
            confirmation_enabled=True,
            allow_retry=True,
            max_steps=int(args.max_steps_per_task),
            loop_breaker_policy=str(args.loop_breaker_policy),
        )
        model_rollouts.append(model_trace)

        task_success = bool(model_trace.get("outcome", {}).get("success"))
        if not task_success:
            failed_task_count += 1
            oracle_trace = run_oracle_trace(
                task=task,
                world=world,
                confirmation_enabled=True,
                allow_retry=True,
            )
            dpo_pairs_real_failures.append(
                _build_real_failure_pair(
                    pair_index=pair_index,
                    task=task,
                    oracle_trace=oracle_trace,
                    failed_trace=model_trace,
                )
            )
            pair_index += 1

        if task_success and not args.include_successful:
            continue

        steps = model_trace.get("steps", [])
        local_samples = 0
        for step_index, step in enumerate(steps):
            if local_samples >= int(args.dagger_max_samples_per_task):
                break
            if not _is_trigger_step(
                step=step,
                step_index=step_index,
                total_steps=len(steps),
                min_stagnation_steps=int(args.min_stagnation_steps),
            ):
                continue
            planner_input = step.get("planner_input", {})
            if not isinstance(planner_input, dict):
                continue
            memory = copy.deepcopy(planner_input.get("memory", {}))
            completion = planner_input.get("completion", {})
            if isinstance(completion, dict):
                memory["completion"] = copy.deepcopy(completion)
            available_tools = planner_input.get("available_tools", [])
            if not isinstance(available_tools, list):
                available_tools = []
            oracle_action = _oracle_next_action_from_state(
                task=task,
                memory=memory,
                available_tools=available_tools,
            )
            if oracle_action is None:
                continue
            dagger_traces.append(
                _build_dagger_trace(
                    task=task,
                    source_step=step,
                    oracle_action=oracle_action,
                    sample_index=local_samples,
                )
            )
            local_samples += 1
            trigger_count += 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_sft_path = output_dir / "sft_traces_train.jsonl"
    base_dpo_path = output_dir / "dpo_pairs_train.jsonl"
    merged_sft_path = output_dir / "sft_traces_train_pcv3_dagger.jsonl"
    merged_dpo_path = output_dir / "dpo_pairs_train_realfail.jsonl"
    dagger_path = output_dir / "dagger_traces_train.jsonl"
    realfail_dpo_path = output_dir / "dpo_pairs_real_failures.jsonl"
    model_rollouts_path = output_dir / "rollouts_model_for_dagger.jsonl"

    write_jsonl(dagger_path, dagger_traces)
    write_jsonl(realfail_dpo_path, dpo_pairs_real_failures)
    write_jsonl(model_rollouts_path, model_rollouts)

    base_sft = read_jsonl(base_sft_path) if base_sft_path.exists() else []
    base_dpo = read_jsonl(base_dpo_path) if base_dpo_path.exists() else []
    write_jsonl(merged_sft_path, base_sft + dagger_traces)
    write_jsonl(merged_dpo_path, base_dpo + dpo_pairs_real_failures)

    print(
        json.dumps(
            {
                "ok": True,
                "tasks_processed": len(tasks),
                "tasks_failed_for_model": failed_task_count,
                "skipped_missing_world": skipped_missing_world,
                "trigger_steps_collected": trigger_count,
                "dagger_traces": len(dagger_traces),
                "dpo_pairs_real_failures": len(dpo_pairs_real_failures),
                "base_sft_count": len(base_sft),
                "base_dpo_count": len(base_dpo),
                "merged_sft_count": len(base_sft) + len(dagger_traces),
                "merged_dpo_count": len(base_dpo) + len(dpo_pairs_real_failures),
                "files": {
                    "dagger_traces_train": str(dagger_path),
                    "dpo_pairs_real_failures": str(realfail_dpo_path),
                    "rollouts_model_for_dagger": str(model_rollouts_path),
                    "sft_traces_train_pcv3_dagger": str(merged_sft_path),
                    "dpo_pairs_train_realfail": str(merged_dpo_path),
                },
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
