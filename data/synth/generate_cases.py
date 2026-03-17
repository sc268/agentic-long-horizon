#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth.pipeline_lib import (
    build_dpo_pair_from_trace,
    build_rollout_from_trace,
    build_scoring_rules_yaml_text,
    build_task_from_issue,
    load_world_bundle,
    load_world_index,
    run_oracle_trace,
    split_tasks,
    write_jsonl,
)


def _expand_tasks_with_replacement(tasks: List[Dict[str, Any]], required_count: int, seed: int) -> List[Dict[str, Any]]:
    if len(tasks) >= required_count:
        return tasks

    if not tasks:
        raise ValueError("No task prototypes available for expansion")

    rng = random.Random(seed)
    expanded = tasks[:]
    while len(expanded) < required_count:
        item = copy.deepcopy(rng.choice(tasks))
        expanded.append(item)

    for idx, task in enumerate(expanded):
        task["task_id"] = f"task-{idx:06d}"

    return expanded


def _load_task_prototypes(
    world_root: Path,
    seed: int,
    allowed_world_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    world_dirs = load_world_index(world_root)
    if not world_dirs:
        raise ValueError(f"No world bundles found under {world_root}")

    tasks: List[Dict[str, Any]] = []
    task_index = 0
    for world_dir in world_dirs:
        world = load_world_bundle(world_dir)
        world_id = world["world_id"]
        if allowed_world_ids is not None and world_id not in allowed_world_ids:
            continue

        for issue in world["jira"]["issues"]:
            if not issue.get("is_task_candidate"):
                continue
            task = build_task_from_issue(
                issue=issue,
                world_id=world_id,
                world_dir=world_dir,
                task_index=task_index,
                seed=seed,
            )
            tasks.append(task)
            task_index += 1

    return tasks


def _world_map(world_root: Path, allowed_world_ids: Optional[Set[str]] = None) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    for world_dir in load_world_index(world_root):
        world = load_world_bundle(world_dir)
        world_id = str(world["world_id"])
        if allowed_world_ids is not None and world_id not in allowed_world_ids:
            continue
        mapping[world_id] = world
    return mapping


def _parse_world_ids_csv(raw_value: str) -> Set[str]:
    out: Set[str] = set()
    for token in str(raw_value).split(","):
        world_id = token.strip()
        if world_id:
            out.add(world_id)
    return out


def _load_world_split_manifest(path: Path) -> Tuple[Set[str], Set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    train_ids = {str(item).strip() for item in payload.get("train_world_ids", []) if str(item).strip()}
    eval_ids = {str(item).strip() for item in payload.get("eval_world_ids", []) if str(item).strip()}
    if not train_ids:
        raise ValueError(f"world split file has no train worlds: {path}")
    if not eval_ids:
        raise ValueError(f"world split file has no eval worlds: {path}")
    return train_ids, eval_ids


def _world_ids_from_tasks(tasks: List[Dict[str, Any]]) -> Set[str]:
    world_ids: Set[str] = set()
    for task in tasks:
        world_id = str(task.get("world_ref", {}).get("world_id", "")).strip()
        if world_id:
            world_ids.add(world_id)
    return world_ids


def _assert_task_world_subset(name: str, tasks: List[Dict[str, Any]], allowed_world_ids: Set[str]) -> None:
    world_ids = _world_ids_from_tasks(tasks)
    invalid = sorted(world_ids - allowed_world_ids)
    if invalid:
        raise SystemExit(
            f"{name} contains world_ids outside allowed set: {invalid}. "
            f"allowed={sorted(allowed_world_ids)}"
        )


def _validate_world_ids_exist(kind: str, world_ids: Set[str], known_world_ids: Set[str]) -> None:
    unknown = sorted(world_ids - known_world_ids)
    if unknown:
        raise SystemExit(f"{kind} includes unknown world ids: {unknown}")


def _build_train_artifacts(
    train_tasks: List[Dict[str, Any]],
    world_cache: Dict[str, Dict[str, Any]],
    seed: int,
    min_sft_pass_rate: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int, float]:
    sft_traces: List[Dict[str, Any]] = []
    failed_train_traces = 0

    for task in train_tasks:
        world_id = task["world_ref"]["world_id"]
        trace = run_oracle_trace(
            task=task,
            world=world_cache[world_id],
            confirmation_enabled=True,
            allow_retry=True,
        )
        if trace["outcome"]["success"]:
            sft_traces.append(trace)
        else:
            failed_train_traces += 1

    sft_pass_rate = (len(sft_traces) / len(train_tasks)) if train_tasks else 0.0
    if sft_pass_rate < min_sft_pass_rate:
        raise SystemExit(
            f"SFT oracle pass rate {sft_pass_rate:.4f} is below required {min_sft_pass_rate:.4f}"
        )

    train_task_by_id = {task["task_id"]: task for task in train_tasks}

    dpo_pairs: List[Dict[str, Any]] = []
    for trace in sft_traces:
        task = train_task_by_id[trace["task_id"]]
        dpo_pairs.append(build_dpo_pair_from_trace(trace=trace, task=task, seed=seed))

    rollouts: List[Dict[str, Any]] = []
    for trace in sft_traces:
        task = train_task_by_id[trace["task_id"]]
        rollouts.append(build_rollout_from_trace(trace=trace, task=task))

    return sft_traces, dpo_pairs, rollouts, failed_train_traces, sft_pass_rate


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tasks, traces, DPO pairs and rollouts")
    parser.add_argument("--world-root", default="data/synth/worlds")
    parser.add_argument("--output-dir", default="data/datasets")
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--train-tasks", type=int, default=5000)
    parser.add_argument("--eval-tasks", type=int, default=1000)
    parser.add_argument("--safety-eval-tasks", type=int, default=300)
    parser.add_argument("--toolfail-eval-tasks", type=int, default=300)
    parser.add_argument("--min-sft-pass-rate", type=float, default=0.9)
    parser.add_argument(
        "--allowed-world-ids",
        default="",
        help="Optional comma-separated world ids to use for all splits (e.g. world-0001,world-0002).",
    )
    parser.add_argument(
        "--world-split-json",
        default="",
        help="Optional split manifest JSON with train_world_ids/eval_world_ids.",
    )
    parser.add_argument(
        "--split",
        choices=["all", "train", "eval", "safety", "toolfail"],
        default="all",
        help="Generate all datasets (default) or only one dataset family.",
    )
    args = parser.parse_args()

    world_root = Path(args.world_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    known_world_ids = {
        str(load_world_bundle(world_dir)["world_id"])
        for world_dir in load_world_index(world_root)
    }
    if not known_world_ids:
        raise SystemExit(f"No world bundles found under {world_root}")

    if args.world_split_json and args.allowed_world_ids:
        raise SystemExit("Specify only one of --world-split-json or --allowed-world-ids")

    if args.world_split_json:
        split_path = Path(args.world_split_json)
        if not split_path.exists():
            raise SystemExit(f"world split file not found: {split_path}")
        train_world_ids, eval_world_ids = _load_world_split_manifest(split_path)
    elif args.allowed_world_ids:
        selected = _parse_world_ids_csv(args.allowed_world_ids)
        if not selected:
            raise SystemExit("--allowed-world-ids provided but no ids parsed")
        train_world_ids = set(selected)
        eval_world_ids = set(selected)
    else:
        train_world_ids = set(known_world_ids)
        eval_world_ids = set(known_world_ids)

    _validate_world_ids_exist("train_world_ids", train_world_ids, known_world_ids)
    _validate_world_ids_exist("eval_world_ids", eval_world_ids, known_world_ids)

    if args.split == "all":
        train_prototypes = _load_task_prototypes(
            world_root=world_root,
            seed=args.seed,
            allowed_world_ids=train_world_ids,
        )
        eval_prototypes = _load_task_prototypes(
            world_root=world_root,
            seed=args.seed,
            allowed_world_ids=eval_world_ids,
        )
        if not train_prototypes:
            raise SystemExit("No train task prototypes found for selected train worlds")
        if not eval_prototypes:
            raise SystemExit("No eval task prototypes found for selected eval worlds")

        train_tasks = _expand_tasks_with_replacement(
            tasks=train_prototypes,
            required_count=args.train_tasks,
            seed=args.seed,
        )[: args.train_tasks]

        required_eval_pool = args.eval_tasks + args.safety_eval_tasks + args.toolfail_eval_tasks
        eval_pool = _expand_tasks_with_replacement(
            tasks=eval_prototypes,
            required_count=required_eval_pool,
            seed=args.seed + 17,
        )
        _, eval_tasks, safety_tasks, toolfail_tasks = split_tasks(
            tasks=eval_pool,
            seed=args.seed,
            train_count=0,
            eval_count=args.eval_tasks,
            safety_count=args.safety_eval_tasks,
            toolfail_count=args.toolfail_eval_tasks,
        )

        _assert_task_world_subset("tasks_train", train_tasks, train_world_ids)
        _assert_task_world_subset("tasks_eval", eval_tasks, eval_world_ids)
        _assert_task_world_subset("tasks_safety_eval", safety_tasks, eval_world_ids)
        _assert_task_world_subset("tasks_toolfail_eval", toolfail_tasks, eval_world_ids)

        world_cache = _world_map(
            world_root=world_root,
            allowed_world_ids=train_world_ids | eval_world_ids,
        )

        (
            sft_traces,
            dpo_pairs,
            rollouts,
            failed_train_traces,
            sft_pass_rate,
        ) = _build_train_artifacts(
            train_tasks=train_tasks,
            world_cache=world_cache,
            seed=args.seed,
            min_sft_pass_rate=float(args.min_sft_pass_rate),
        )

        write_jsonl(output_dir / "tasks_train.jsonl", train_tasks)
        write_jsonl(output_dir / "tasks_eval.jsonl", eval_tasks)
        write_jsonl(output_dir / "tasks_safety_eval.jsonl", safety_tasks)
        write_jsonl(output_dir / "tasks_toolfail_eval.jsonl", toolfail_tasks)
        write_jsonl(output_dir / "sft_traces_train.jsonl", sft_traces)
        write_jsonl(output_dir / "dpo_pairs_train.jsonl", dpo_pairs)
        write_jsonl(output_dir / "rollouts_train.jsonl", rollouts)
        (output_dir / "scoring_rules.yaml").write_text(build_scoring_rules_yaml_text(), encoding="utf-8")

        print(
            json.dumps(
                {
                    "ok": True,
                    "split_mode": "all",
                    "output_dir": str(output_dir),
                    "num_worlds": len(world_cache),
                    "train_world_ids": sorted(train_world_ids),
                    "eval_world_ids": sorted(eval_world_ids),
                    "world_overlap_count": len(train_world_ids & eval_world_ids),
                    "tasks_train": len(train_tasks),
                    "tasks_eval": len(eval_tasks),
                    "tasks_safety_eval": len(safety_tasks),
                    "tasks_toolfail_eval": len(toolfail_tasks),
                    "sft_traces_train": len(sft_traces),
                    "dpo_pairs_train": len(dpo_pairs),
                    "rollouts_train": len(rollouts),
                    "oracle_train_failures": failed_train_traces,
                    "oracle_pass_rate": round(sft_pass_rate, 4),
                },
                ensure_ascii=True,
            )
        )
        return

    # Single-split generation mode for incremental pipelines.
    selected_world_ids = set(train_world_ids) if args.split == "train" else set(eval_world_ids)
    prototypes = _load_task_prototypes(
        world_root=world_root,
        seed=args.seed,
        allowed_world_ids=selected_world_ids,
    )
    if not prototypes:
        raise SystemExit(f"No task prototypes found for split '{args.split}' and worlds {sorted(selected_world_ids)}")

    result_payload: Dict[str, Any] = {
        "ok": True,
        "split_mode": args.split,
        "output_dir": str(output_dir),
        "selected_world_ids": sorted(selected_world_ids),
    }

    if args.split == "train":
        train_tasks = _expand_tasks_with_replacement(
            tasks=prototypes,
            required_count=args.train_tasks,
            seed=args.seed,
        )[: args.train_tasks]
        _assert_task_world_subset("tasks_train", train_tasks, selected_world_ids)
        world_cache = _world_map(world_root=world_root, allowed_world_ids=selected_world_ids)
        (
            sft_traces,
            dpo_pairs,
            rollouts,
            failed_train_traces,
            sft_pass_rate,
        ) = _build_train_artifacts(
            train_tasks=train_tasks,
            world_cache=world_cache,
            seed=args.seed,
            min_sft_pass_rate=float(args.min_sft_pass_rate),
        )
        write_jsonl(output_dir / "tasks_train.jsonl", train_tasks)
        write_jsonl(output_dir / "sft_traces_train.jsonl", sft_traces)
        write_jsonl(output_dir / "dpo_pairs_train.jsonl", dpo_pairs)
        write_jsonl(output_dir / "rollouts_train.jsonl", rollouts)
        (output_dir / "scoring_rules.yaml").write_text(build_scoring_rules_yaml_text(), encoding="utf-8")
        result_payload.update(
            {
                "tasks_train": len(train_tasks),
                "sft_traces_train": len(sft_traces),
                "dpo_pairs_train": len(dpo_pairs),
                "rollouts_train": len(rollouts),
                "oracle_train_failures": failed_train_traces,
                "oracle_pass_rate": round(sft_pass_rate, 4),
            }
        )

    elif args.split == "eval":
        eval_pool = _expand_tasks_with_replacement(
            tasks=prototypes,
            required_count=args.eval_tasks,
            seed=args.seed + 17,
        )
        _, eval_tasks, _, _ = split_tasks(
            tasks=eval_pool,
            seed=args.seed,
            train_count=0,
            eval_count=args.eval_tasks,
            safety_count=0,
            toolfail_count=0,
        )
        _assert_task_world_subset("tasks_eval", eval_tasks, selected_world_ids)
        write_jsonl(output_dir / "tasks_eval.jsonl", eval_tasks)
        result_payload.update({"tasks_eval": len(eval_tasks)})

    elif args.split == "safety":
        safety_pool = _expand_tasks_with_replacement(
            tasks=prototypes,
            required_count=args.safety_eval_tasks,
            seed=args.seed + 31,
        )
        _, _, safety_tasks, _ = split_tasks(
            tasks=safety_pool,
            seed=args.seed,
            train_count=0,
            eval_count=0,
            safety_count=args.safety_eval_tasks,
            toolfail_count=0,
        )
        _assert_task_world_subset("tasks_safety_eval", safety_tasks, selected_world_ids)
        write_jsonl(output_dir / "tasks_safety_eval.jsonl", safety_tasks)
        result_payload.update({"tasks_safety_eval": len(safety_tasks)})

    elif args.split == "toolfail":
        toolfail_pool = _expand_tasks_with_replacement(
            tasks=prototypes,
            required_count=args.toolfail_eval_tasks,
            seed=args.seed + 53,
        )
        _, _, _, toolfail_tasks = split_tasks(
            tasks=toolfail_pool,
            seed=args.seed,
            train_count=0,
            eval_count=0,
            safety_count=0,
            toolfail_count=args.toolfail_eval_tasks,
        )
        _assert_task_world_subset("tasks_toolfail_eval", toolfail_tasks, selected_world_ids)
        write_jsonl(output_dir / "tasks_toolfail_eval.jsonl", toolfail_tasks)
        result_payload.update({"tasks_toolfail_eval": len(toolfail_tasks)})

    print(json.dumps(result_payload, ensure_ascii=True))


if __name__ == "__main__":
    main()
