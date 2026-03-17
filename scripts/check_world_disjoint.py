#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set


def _read_world_ids(path: Path) -> Set[str]:
    world_ids: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            world_id = str(row.get("world_ref", {}).get("world_id", "")).strip()
            if world_id:
                world_ids.add(world_id)
    return world_ids


def _check_split_file(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    train_worlds = {str(x).strip() for x in payload.get("train_world_ids", []) if str(x).strip()}
    eval_worlds = {str(x).strip() for x in payload.get("eval_world_ids", []) if str(x).strip()}
    overlap = train_worlds & eval_worlds
    return {
        "split_file": str(path),
        "ok": not bool(overlap),
        "train_world_ids": sorted(train_worlds),
        "eval_world_ids": sorted(eval_worlds),
        "overlap_world_ids": sorted(overlap),
        "overlap_count": len(overlap),
    }


def _run_splits_dir_mode(splits_dir: Path, output_json: str) -> None:
    if not splits_dir.exists():
        raise SystemExit(f"missing splits directory: {splits_dir}")
    split_files = sorted(splits_dir.glob("fold*.json"))
    if not split_files:
        raise SystemExit(f"no fold*.json files found in: {splits_dir}")

    rows: List[Dict[str, Any]] = [_check_split_file(path) for path in split_files]
    ok = all(bool(row.get("ok", False)) for row in rows)
    report: Dict[str, Any] = {
        "ok": ok,
        "splits_dir": str(splits_dir),
        "num_splits": len(rows),
        "splits": rows,
    }

    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=True))
    if not ok:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail if train/eval task files share worlds.")
    parser.add_argument(
        "--splits-dir",
        default="",
        help="Optional directory with fold*.json world split manifests containing train_world_ids/eval_world_ids.",
    )
    parser.add_argument("--train", default="data/datasets/tasks_train.jsonl")
    parser.add_argument("--eval", default="data/datasets/tasks_eval.jsonl")
    parser.add_argument("--safety", default="data/datasets/tasks_safety_eval.jsonl")
    parser.add_argument("--toolfail", default="data/datasets/tasks_toolfail_eval.jsonl")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    splits_dir = str(args.splits_dir).strip()
    if splits_dir:
        _run_splits_dir_mode(Path(splits_dir), args.output_json)
        return

    train_path = Path(args.train)
    eval_path = Path(args.eval)
    safety_path = Path(args.safety)
    toolfail_path = Path(args.toolfail)

    for path in (train_path, eval_path, safety_path, toolfail_path):
        if not path.exists():
            raise SystemExit(f"missing required file: {path}")

    train_worlds = _read_world_ids(train_path)
    eval_worlds = _read_world_ids(eval_path)
    safety_worlds = _read_world_ids(safety_path)
    toolfail_worlds = _read_world_ids(toolfail_path)
    eval_union = eval_worlds | safety_worlds | toolfail_worlds

    overlaps: Dict[str, Set[str]] = {
        "train_vs_eval": train_worlds & eval_worlds,
        "train_vs_safety": train_worlds & safety_worlds,
        "train_vs_toolfail": train_worlds & toolfail_worlds,
        "train_vs_eval_union": train_worlds & eval_union,
    }
    has_overlap = any(bool(v) for v in overlaps.values())

    report = {
        "ok": not has_overlap,
        "train_world_ids": sorted(train_worlds),
        "eval_world_ids": sorted(eval_worlds),
        "safety_world_ids": sorted(safety_worlds),
        "toolfail_world_ids": sorted(toolfail_worlds),
        "eval_union_world_ids": sorted(eval_union),
        "overlaps": {k: sorted(v) for k, v in overlaps.items()},
        "overlap_count_union": len(overlaps["train_vs_eval_union"]),
    }

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=True))
    if has_overlap:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
