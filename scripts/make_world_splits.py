#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth.pipeline_lib import load_world_bundle, load_world_index


def _load_world_ids(world_root: Path) -> List[str]:
    world_ids: List[str] = []
    for world_dir in load_world_index(world_root):
        world = load_world_bundle(world_dir)
        world_id = str(world.get("world_id", "")).strip()
        if world_id:
            world_ids.append(world_id)
    return sorted(world_ids)


def _write_split(path: Path, train_world_ids: List[str], eval_world_ids: List[str], meta: Dict[str, Any]) -> None:
    payload = {
        "train_world_ids": train_world_ids,
        "eval_world_ids": eval_world_ids,
        "meta": meta,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _kfold_splits(world_ids: List[str], k: int) -> List[Dict[str, Any]]:
    if k < 2:
        raise ValueError("--k must be >= 2")
    if len(world_ids) < k:
        raise ValueError(f"Need at least {k} worlds for k-fold; found {len(world_ids)}")
    fold_sizes = [len(world_ids) // k for _ in range(k)]
    for idx in range(len(world_ids) % k):
        fold_sizes[idx] += 1
    splits: List[Dict[str, Any]] = []
    cursor = 0
    for fold_idx, size in enumerate(fold_sizes):
        eval_ids = world_ids[cursor : cursor + size]
        cursor += size
        train_ids = [wid for wid in world_ids if wid not in eval_ids]
        splits.append(
            {
                "name": f"fold{fold_idx}",
                "train_world_ids": train_ids,
                "eval_world_ids": eval_ids,
                "meta": {
                    "strategy": "kfold",
                    "fold_index": fold_idx,
                    "k": k,
                },
            }
        )
    return splits


def _random_heldout_splits(
    world_ids: List[str],
    num_splits: int,
    heldout_worlds: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if num_splits < 1:
        raise ValueError("--num-splits must be >= 1")
    if heldout_worlds < 1:
        raise ValueError("--heldout-worlds must be >= 1")
    if heldout_worlds >= len(world_ids):
        raise ValueError("--heldout-worlds must be < number of worlds")

    rng = random.Random(seed)
    splits: List[Dict[str, Any]] = []
    for split_idx in range(num_splits):
        eval_ids = sorted(rng.sample(world_ids, heldout_worlds))
        train_ids = sorted([wid for wid in world_ids if wid not in eval_ids])
        splits.append(
            {
                "name": f"split{split_idx}",
                "train_world_ids": train_ids,
                "eval_world_ids": eval_ids,
                "meta": {
                    "strategy": "random_heldout",
                    "split_index": split_idx,
                    "heldout_worlds": heldout_worlds,
                    "seed": seed,
                },
            }
        )
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate train/eval world split manifests.")
    parser.add_argument("--world-root", default="data/synth/worlds")
    parser.add_argument("--output-dir", default="data/synth/world_splits")
    parser.add_argument("--strategy", choices=["kfold", "random_heldout"], default="kfold")
    parser.add_argument("--k", type=int, default=5, help="Used for kfold strategy.")
    parser.add_argument("--num-splits", type=int, default=5, help="Used for random_heldout strategy.")
    parser.add_argument("--heldout-worlds", type=int, default=4, help="Used for random_heldout strategy.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefix", default="", help="Optional filename prefix.")
    args = parser.parse_args()

    world_root = Path(args.world_root)
    output_dir = Path(args.output_dir)
    world_ids = _load_world_ids(world_root)
    if not world_ids:
        raise SystemExit(f"No worlds found under {world_root}")

    if args.strategy == "kfold":
        splits = _kfold_splits(world_ids=world_ids, k=int(args.k))
    else:
        splits = _random_heldout_splits(
            world_ids=world_ids,
            num_splits=int(args.num_splits),
            heldout_worlds=int(args.heldout_worlds),
            seed=int(args.seed),
        )

    prefix = str(args.prefix or "").strip()
    written: List[str] = []
    for split in splits:
        name = split["name"]
        filename = f"{prefix}{name}.json" if prefix else f"{name}.json"
        out_path = output_dir / filename
        _write_split(
            path=out_path,
            train_world_ids=split["train_world_ids"],
            eval_world_ids=split["eval_world_ids"],
            meta=split.get("meta", {}),
        )
        written.append(str(out_path))

    report = {
        "ok": True,
        "strategy": args.strategy,
        "world_root": str(world_root),
        "num_worlds": len(world_ids),
        "world_ids": world_ids,
        "num_splits_written": len(written),
        "output_dir": str(output_dir),
        "files": written,
    }
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
