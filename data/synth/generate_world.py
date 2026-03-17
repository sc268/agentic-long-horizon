#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth.pipeline_lib import generate_world_payload, write_json, write_jsonl, write_world_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic world bundles")
    parser.add_argument("--output-root", default="data/synth/worlds", help="Directory containing world-xxxx bundles")
    parser.add_argument("--num-worlds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--issues-per-world", type=int, default=40)
    parser.add_argument("--pages-per-world", type=int, default=24)
    parser.add_argument("--workflow-variants", type=int, default=6, help="Number of workflow variants to sample from.")
    parser.add_argument("--runbook-style-variants", type=int, default=3, help="Number of runbook style variants.")
    parser.add_argument("--metric-signature-variants", type=int, default=4, help="Number of metric signature families.")
    parser.add_argument("--log-noise-rate", type=float, default=0.12, help="Noise rate for synthetic logs (0..1).")
    parser.add_argument("--shuffle-transition-ids", action="store_true", help="Shuffle transition ID ordering per world.")
    parser.add_argument("--no-shuffle-transition-ids", action="store_true", help="Disable transition ID shuffling.")
    parser.add_argument("--clear-output", action="store_true", help="Delete output-root before generation")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    if args.clear_output and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    world_index: List[Dict[str, Any]] = []
    shuffle_transition_ids = True
    if bool(args.no_shuffle_transition_ids):
        shuffle_transition_ids = False
    elif bool(args.shuffle_transition_ids):
        shuffle_transition_ids = True

    for world_num in range(1, args.num_worlds + 1):
        world_id = f"world-{world_num:04d}"
        world_seed = args.seed + world_num
        world_config = {
            "workflow_variants": int(args.workflow_variants),
            "runbook_style_variants": int(args.runbook_style_variants),
            "metric_signature_variants": int(args.metric_signature_variants),
            "log_noise_rate": float(args.log_noise_rate),
            "shuffle_transition_ids": bool(shuffle_transition_ids),
        }
        world_payload = generate_world_payload(
            world_id=world_id,
            seed=world_seed,
            issues_per_world=args.issues_per_world,
            pages_per_world=args.pages_per_world,
            world_config=world_config,
        )
        summary = write_world_bundle(world_payload=world_payload, output_root=output_root)
        world_index.append(summary)

    write_json(output_root / "index.json", {"seed": args.seed, "worlds": world_index})
    write_jsonl(output_root / "index.jsonl", world_index)

    print(
        json.dumps(
            {
                "ok": True,
                "output_root": str(output_root),
                "num_worlds": len(world_index),
                "total_issues": sum(int(w["issues"]) for w in world_index),
                "total_task_candidate_issues": sum(int(w["task_candidate_issues"]) for w in world_index),
                "sample_world": world_index[0]["world_id"] if world_index else None,
                "workflow_variants": int(args.workflow_variants),
                "runbook_style_variants": int(args.runbook_style_variants),
                "metric_signature_variants": int(args.metric_signature_variants),
                "log_noise_rate": float(args.log_noise_rate),
                "shuffle_transition_ids": bool(shuffle_transition_ids),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
