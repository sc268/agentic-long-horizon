#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth.pipeline_lib import load_world_bundle, load_world_index, read_jsonl


def _workflow_signature(workflow: Dict[str, Any]) -> str:
    statuses = workflow.get("statuses", [])
    return "|".join(str(s) for s in statuses)


def _permission_signature(permissions: Dict[str, Any]) -> str:
    keys = sorted(str(k) for k in permissions.keys())
    parts: List[str] = []
    for key in keys:
        parts.append(f"{key}={bool(permissions.get(key, False))}")
    return ",".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize world/task diversity metrics.")
    parser.add_argument("--world-root", default="data/synth/worlds")
    parser.add_argument("--tasks-file", default="data/datasets/tasks_train.jsonl")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    world_root = Path(args.world_root)
    world_dirs = load_world_index(world_root)
    if not world_dirs:
        raise SystemExit(f"No worlds found under {world_root}")

    workflow_signatures = Counter()
    transition_count_dist = Counter()
    runbook_style_tokens = Counter()
    world_ids: List[str] = []

    for world_dir in world_dirs:
        world = load_world_bundle(world_dir)
        world_ids.append(str(world.get("world_id", "")))
        workflows = world.get("jira", {}).get("workflows", {})
        for _, wf in workflows.items():
            if not isinstance(wf, dict):
                continue
            workflow_signatures[_workflow_signature(wf)] += 1
            transition_count_dist[str(len(wf.get("transitions", [])))] += 1
        for page in world.get("confluence", {}).get("pages", []):
            body = str(page.get("body", "")).lower()
            if "if deploy-related" in body:
                runbook_style_tokens["deploy_phrase"] += 1
            if "feature flag" in body:
                runbook_style_tokens["feature_flag_phrase"] += 1
            if "triage checklist" in body:
                runbook_style_tokens["triage_phrase"] += 1
            if "steps:" in body:
                runbook_style_tokens["steps_header"] += 1

    permission_dist = Counter()
    tasks_path = Path(args.tasks_file)
    tasks_count = 0
    if tasks_path.exists():
        tasks = read_jsonl(tasks_path)
        tasks_count = len(tasks)
        for task in tasks:
            perms = task.get("permissions", {})
            if isinstance(perms, dict):
                permission_dist[_permission_signature(perms)] += 1

    report = {
        "ok": True,
        "world_root": str(world_root),
        "num_worlds": len(world_dirs),
        "world_ids": sorted(world_ids),
        "workflow": {
            "distinct_workflow_signatures": len(workflow_signatures),
            "workflow_signature_counts": dict(workflow_signatures),
        },
        "transitions": {
            "transition_count_distribution": dict(transition_count_dist),
        },
        "runbook_style": {
            "token_counts": dict(runbook_style_tokens),
        },
        "permissions": {
            "tasks_file": str(tasks_path),
            "tasks_count": tasks_count,
            "permission_profile_distribution": dict(permission_dist),
        },
    }

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
