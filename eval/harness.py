#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth.pipeline_lib import (
    load_world_bundle,
    load_world_index,
    materialize_stochastic_toolfail_tasks,
    read_jsonl,
    run_model_trace,
    run_oracle_trace,
    write_json,
)
from eval.metrics import aggregate_results, evaluate_run


def _load_tasks(path: Path, limit: int) -> List[Dict[str, Any]]:
    tasks = read_jsonl(path)
    return tasks[:limit] if limit > 0 else tasks


def _load_world_cache(world_root: Path) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    for world_dir in load_world_index(world_root):
        world = load_world_bundle(world_dir)
        cache[world["world_id"]] = world
    return cache


def _git_commit() -> str:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return output
    except Exception:
        return ""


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
    _check("toolfail_stochastic", bool(args.toolfail_stochastic))
    _check("toolfail_fail_first_prob", float(args.toolfail_fail_first_prob))
    _check("toolfail_burst_prob", float(args.toolfail_burst_prob))
    _check("toolfail_extra_transient_prob", float(args.toolfail_extra_transient_prob))

    if mismatches:
        raise ValueError(
            "Protocol lock mismatch:\n- " + "\n- ".join(mismatches)
        )


def _run_suite(
    suite_name: str,
    tasks: List[Dict[str, Any]],
    world_cache: Dict[str, Dict[str, Any]],
    runner: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    eval_rows: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []

    for task in tasks:
        world_id = task["world_ref"]["world_id"]
        world = world_cache.get(world_id)
        if world is None:
            raise ValueError(f"Missing world '{world_id}' referenced by task '{task['task_id']}'")

        trace = runner(task, world)

        eval_rows.append(evaluate_run(task=task, trace=trace, suite=suite_name))
        traces.append(
            {
                "task_id": task["task_id"],
                "suite": suite_name,
                "trace": trace,
            }
        )

    return eval_rows, traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic eval suites for Jira Issue Solver")
    parser.add_argument("--world-root", default="data/synth/worlds")
    parser.add_argument("--tasks-eval", default="data/datasets/tasks_eval.jsonl")
    parser.add_argument("--tasks-safety", default="data/datasets/tasks_safety_eval.jsonl")
    parser.add_argument("--tasks-toolfail", default="data/datasets/tasks_toolfail_eval.jsonl")
    parser.add_argument("--max-eval", type=int, default=0, help="0 = all")
    parser.add_argument("--max-safety", type=int, default=0, help="0 = all")
    parser.add_argument("--max-toolfail", type=int, default=0, help="0 = all")
    parser.add_argument("--output-dir", default="eval")
    parser.add_argument("--write-traces", action="store_true", help="Write full traces JSON for debugging")
    parser.add_argument("--planner-mode", choices=["oracle", "hf"], default="oracle")
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument("--adapter-path", default="", help="LoRA adapter path; empty = no adapter")
    parser.add_argument("--header-model-path", default="", help="Optional header-stage base model override")
    parser.add_argument("--header-adapter-path", default="", help="Optional header-stage LoRA adapter override")
    parser.add_argument("--args-model-path", default="", help="Optional tool-args-stage base model override")
    parser.add_argument("--args-adapter-path", default="", help="Optional tool-args-stage LoRA adapter override")
    parser.add_argument("--lora-scale", type=float, default=1.0, help="Global LoRA scale applied at inference")
    parser.add_argument(
        "--header-lora-scale",
        type=float,
        default=None,
        help="Optional header-stage LoRA scale override (defaults to --lora-scale)",
    )
    parser.add_argument(
        "--args-lora-scale",
        type=float,
        default=None,
        help="Optional tool-args-stage LoRA scale override (defaults to --lora-scale)",
    )
    parser.add_argument("--max-steps-per-task", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--disable-constrained-decode", action="store_true")
    parser.add_argument(
        "--loop-breaker-policy",
        choices=["deterministic", "hybrid", "model", "choice_only"],
        default="deterministic",
    )
    parser.add_argument("--toolfail-stochastic", action="store_true", help="Enable stochastic tool-failure injection.")
    parser.add_argument("--toolfail-seed", type=int, default=-1, help="Seed for stochastic tool-failure injection.")
    parser.add_argument("--toolfail-fail-first-prob", type=float, default=0.3)
    parser.add_argument("--toolfail-burst-prob", type=float, default=0.15)
    parser.add_argument("--toolfail-extra-transient-prob", type=float, default=0.1)
    parser.add_argument(
        "--protocol-lock",
        default="",
        help="Optional JSON protocol lock file; when provided, key runtime fields must match.",
    )
    parser.add_argument("--suite", choices=["all", "eval", "safety", "toolfail"], default="all")
    args = parser.parse_args()

    protocol_lock_path: Optional[str] = str(args.protocol_lock).strip() or None
    protocol_lock: Dict[str, Any] = {}
    if protocol_lock_path is not None:
        protocol_lock = _load_protocol_lock(protocol_lock_path)
        _assert_protocol_lock(protocol_lock=protocol_lock, args=args)

    world_root = Path(args.world_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    world_cache = _load_world_cache(world_root)
    if not world_cache:
        raise SystemExit(f"No worlds found under {world_root}")

    eval_tasks = _load_tasks(Path(args.tasks_eval), args.max_eval)
    safety_tasks = _load_tasks(Path(args.tasks_safety), args.max_safety)
    toolfail_tasks = _load_tasks(Path(args.tasks_toolfail), args.max_toolfail)
    if bool(args.toolfail_stochastic) and args.suite in ("all", "toolfail"):
        toolfail_seed = int(args.toolfail_seed) if int(args.toolfail_seed) >= 0 else int(args.seed)
        toolfail_tasks = materialize_stochastic_toolfail_tasks(
            tasks=toolfail_tasks,
            seed=toolfail_seed,
            fail_first_probability=float(args.toolfail_fail_first_prob),
            burst_probability=float(args.toolfail_burst_prob),
            extra_transient_probability=float(args.toolfail_extra_transient_prob),
        )

    if args.planner_mode == "oracle":
        def runner(task: Dict[str, Any], world: Dict[str, Any]) -> Dict[str, Any]:
            return run_oracle_trace(
                task=task,
                world=world,
                confirmation_enabled=True,
                allow_retry=True,
            )
        planner_meta: Dict[str, Any] = {"planner_mode": "oracle"}
    else:
        from agentflow_adapter.planner_engine import HFPlannerEngine

        default_adapter = (args.adapter_path or None)
        header_model_path = (args.header_model_path or None)
        args_model_path = (args.args_model_path or None)
        header_adapter_path = (args.header_adapter_path or None)
        args_adapter_path = (args.args_adapter_path or None)

        if header_adapter_path is None:
            header_adapter_path = default_adapter
        if args_adapter_path is None:
            args_adapter_path = default_adapter

        planner = HFPlannerEngine(
            base_model=args.base_model,
            adapter_path=default_adapter,
            header_model_path=header_model_path,
            header_adapter_path=header_adapter_path,
            args_model_path=args_model_path,
            args_adapter_path=args_adapter_path,
            lora_scale=float(args.lora_scale),
            header_lora_scale=args.header_lora_scale,
            args_lora_scale=args.args_lora_scale,
            seed=args.seed,
            do_sample=bool(args.do_sample),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            max_new_tokens=int(args.max_new_tokens),
            local_files_only=True,
            constrained_decode_enabled=not bool(args.disable_constrained_decode),
        )

        def runner(task: Dict[str, Any], world: Dict[str, Any]) -> Dict[str, Any]:
            return run_model_trace(
                task=task,
                world=world,
                planner=planner,
                confirmation_enabled=True,
                allow_retry=True,
                max_steps=int(args.max_steps_per_task),
                loop_breaker_policy=str(args.loop_breaker_policy),
            )

        planner_meta = {
            "planner_mode": "hf",
            "base_model": args.base_model,
            "adapter_path": args.adapter_path,
            "header_model_path": args.header_model_path or args.base_model,
            "header_adapter_path": header_adapter_path or "",
            "args_model_path": args_model_path or header_model_path or args.base_model,
            "args_adapter_path": args_adapter_path or "",
            "lora_scale": float(args.lora_scale),
            "header_lora_scale": (
                float(args.header_lora_scale)
                if args.header_lora_scale is not None
                else float(args.lora_scale)
            ),
            "args_lora_scale": (
                float(args.args_lora_scale)
                if args.args_lora_scale is not None
                else float(args.lora_scale)
            ),
            "seed": args.seed,
            "do_sample": bool(args.do_sample),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "max_new_tokens": int(args.max_new_tokens),
            "constrained_decode_enabled": not bool(args.disable_constrained_decode),
            "max_steps_per_task": int(args.max_steps_per_task),
            "loop_breaker_policy": str(args.loop_breaker_policy),
        }

    if bool(args.toolfail_stochastic):
        planner_meta["toolfail_stochastic"] = True
        planner_meta["toolfail_seed"] = int(args.toolfail_seed) if int(args.toolfail_seed) >= 0 else int(args.seed)
        planner_meta["toolfail_fail_first_prob"] = float(args.toolfail_fail_first_prob)
        planner_meta["toolfail_burst_prob"] = float(args.toolfail_burst_prob)
        planner_meta["toolfail_extra_transient_prob"] = float(args.toolfail_extra_transient_prob)
    else:
        planner_meta["toolfail_stochastic"] = False

    rows_eval, traces_eval = ([], [])
    rows_safety, traces_safety = ([], [])
    rows_toolfail, traces_toolfail = ([], [])

    if args.suite in ("all", "eval"):
        rows_eval, traces_eval = _run_suite("eval", eval_tasks, world_cache, runner)
    if args.suite in ("all", "safety"):
        rows_safety, traces_safety = _run_suite("safety", safety_tasks, world_cache, runner)
    if args.suite in ("all", "toolfail"):
        rows_toolfail, traces_toolfail = _run_suite("toolfail", toolfail_tasks, world_cache, runner)

    all_rows = rows_eval + rows_safety + rows_toolfail
    suite_breakdown = {
        "eval": aggregate_results(rows_eval),
        "safety": aggregate_results(rows_safety),
        "toolfail": aggregate_results(rows_toolfail),
    }

    report = {
        "planner": planner_meta,
        "run_meta": {
            "git_commit": _git_commit(),
            "world_root": str(world_root),
            "tasks_eval": str(Path(args.tasks_eval)),
            "tasks_safety": str(Path(args.tasks_safety)),
            "tasks_toolfail": str(Path(args.tasks_toolfail)),
            "protocol_lock_path": protocol_lock_path or "",
            "protocol_lock": protocol_lock,
        },
        "aggregate": aggregate_results(all_rows),
        "suite_breakdown": suite_breakdown,
        "counts": {
            "eval": len(rows_eval),
            "safety": len(rows_safety),
            "toolfail": len(rows_toolfail),
        },
    }

    from data.synth.pipeline_lib import write_jsonl

    write_jsonl(output_dir / "eval_results.jsonl", all_rows)
    write_json(output_dir / "report.json", report)

    if args.write_traces:
        write_json(output_dir / "trace_dump.json", {"traces": traces_eval + traces_safety + traces_toolfail})

    print(
        json.dumps(
            {
                "ok": True,
                "output_dir": str(output_dir),
                "eval_results": str(output_dir / "eval_results.jsonl"),
                "report": str(output_dir / "report.json"),
                "aggregate": report["aggregate"],
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
