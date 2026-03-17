#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _exact_two_sided_sign_test(wins: int, losses: int) -> float:
    n = int(wins + losses)
    if n <= 0:
        return 1.0
    k = int(min(wins, losses))
    cdf = 0.0
    for i in range(0, k + 1):
        cdf += math.comb(n, i) * (0.5 ** n)
    p_value = min(1.0, 2.0 * cdf)
    return float(p_value)


def _percentile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if q <= 0:
        return float(sorted_values[0])
    if q >= 1:
        return float(sorted_values[-1])
    idx = (len(sorted_values) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_values[lo])
    weight = idx - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def _pair_rows(
    base_rows: List[Dict[str, Any]],
    sft_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    sft_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in sft_rows:
        key = (str(row.get("suite", "")), str(row.get("task_id", "")))
        sft_map[key] = row
    pairs: List[Dict[str, Any]] = []
    for base in base_rows:
        key = (str(base.get("suite", "")), str(base.get("task_id", "")))
        sft = sft_map.get(key)
        if sft is None:
            continue
        world_id = str(base.get("world_id", "") or sft.get("world_id", ""))
        pairs.append(
            {
                "suite": str(base.get("suite", "")),
                "task_id": str(base.get("task_id", "")),
                "world_id": world_id,
                "base_success": bool(base.get("task_success", False)),
                "sft_success": bool(sft.get("task_success", False)),
            }
        )
    return pairs


def _wins_losses_ties(pairs: List[Dict[str, Any]]) -> Dict[str, int]:
    wins = losses = tie_success = tie_fail = 0
    for row in pairs:
        base_ok = bool(row.get("base_success", False))
        sft_ok = bool(row.get("sft_success", False))
        if sft_ok and not base_ok:
            wins += 1
        elif base_ok and not sft_ok:
            losses += 1
        elif base_ok and sft_ok:
            tie_success += 1
        else:
            tie_fail += 1
    return {
        "wins_sft_over_base": wins,
        "wins_base_over_sft": losses,
        "ties_both_success": tie_success,
        "ties_both_fail": tie_fail,
    }


def _world_level_summary(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_world: Dict[str, Dict[str, int]] = {}
    for row in pairs:
        world_id = str(row.get("world_id", "")).strip()
        if not world_id:
            continue
        slot = by_world.setdefault(
            world_id,
            {"wins": 0, "losses": 0, "tie_success": 0, "tie_fail": 0, "tasks": 0},
        )
        slot["tasks"] += 1
        base_ok = bool(row.get("base_success", False))
        sft_ok = bool(row.get("sft_success", False))
        if sft_ok and not base_ok:
            slot["wins"] += 1
        elif base_ok and not sft_ok:
            slot["losses"] += 1
        elif base_ok and sft_ok:
            slot["tie_success"] += 1
        else:
            slot["tie_fail"] += 1

    world_wins = sum(1 for v in by_world.values() if int(v["wins"]) > int(v["losses"]))
    world_losses = sum(1 for v in by_world.values() if int(v["losses"]) > int(v["wins"]))
    world_ties = sum(1 for v in by_world.values() if int(v["wins"]) == int(v["losses"]))
    p_world = _exact_two_sided_sign_test(world_wins, world_losses)
    return {
        "num_worlds": len(by_world),
        "world_wins_sft_over_base": world_wins,
        "world_wins_base_over_sft": world_losses,
        "world_ties": world_ties,
        "world_sign_test_two_sided_p": p_world,
        "per_world": {
            k: {
                "wins": int(v["wins"]),
                "losses": int(v["losses"]),
                "tie_success": int(v["tie_success"]),
                "tie_fail": int(v["tie_fail"]),
                "tasks": int(v["tasks"]),
            }
            for k, v in sorted(by_world.items())
        },
    }


def _cluster_bootstrap_delta_success(
    pairs: List[Dict[str, Any]],
    samples: int,
    seed: int,
) -> Dict[str, Any]:
    by_world: Dict[str, List[Dict[str, Any]]] = {}
    for row in pairs:
        world_id = str(row.get("world_id", "")).strip()
        if not world_id:
            continue
        by_world.setdefault(world_id, []).append(row)
    world_ids = sorted(by_world.keys())
    if not world_ids:
        return {
            "num_worlds": 0,
            "num_bootstrap_samples": samples,
            "delta_success_mean": 0.0,
            "delta_success_ci95": [0.0, 0.0],
        }

    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(max(1, samples)):
        sampled_worlds = [rng.choice(world_ids) for _ in world_ids]
        sampled_rows: List[Dict[str, Any]] = []
        for wid in sampled_worlds:
            sampled_rows.extend(by_world[wid])
        if not sampled_rows:
            deltas.append(0.0)
            continue
        base_rate = sum(1 for r in sampled_rows if bool(r.get("base_success", False))) / len(sampled_rows)
        sft_rate = sum(1 for r in sampled_rows if bool(r.get("sft_success", False))) / len(sampled_rows)
        deltas.append(float(sft_rate - base_rate))

    deltas_sorted = sorted(deltas)
    lower = _percentile(deltas_sorted, 0.025)
    upper = _percentile(deltas_sorted, 0.975)
    mean = sum(deltas) / len(deltas) if deltas else 0.0
    return {
        "num_worlds": len(world_ids),
        "num_bootstrap_samples": len(deltas),
        "delta_success_mean": round(mean, 6),
        "delta_success_ci95": [round(lower, 6), round(upper, 6)],
    }


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# World-Clustered A/B Significance")
    lines.append("")
    lines.append(f"Base: `{report['base_results']}`")
    lines.append(f"SFT: `{report['sft_results']}`")
    lines.append("")
    overall = report.get("overall", {})
    lines.append("## Task-Level")
    lines.append(f"- n_tasks: {overall.get('n_tasks', 0)}")
    lines.append(f"- wins_sft_over_base: {overall.get('wins_sft_over_base', 0)}")
    lines.append(f"- wins_base_over_sft: {overall.get('wins_base_over_sft', 0)}")
    lines.append(f"- exact_two_sided_sign_test_p: {overall.get('sign_test_two_sided_p', 1.0):.6g}")
    lines.append("")
    world = report.get("world_level", {})
    lines.append("## World-Level")
    lines.append(f"- n_worlds: {world.get('num_worlds', 0)}")
    lines.append(f"- world_wins_sft_over_base: {world.get('world_wins_sft_over_base', 0)}")
    lines.append(f"- world_wins_base_over_sft: {world.get('world_wins_base_over_sft', 0)}")
    lines.append(f"- world_sign_test_two_sided_p: {world.get('world_sign_test_two_sided_p', 1.0):.6g}")
    lines.append("")
    bs = report.get("world_cluster_bootstrap", {})
    lines.append("## World-Clustered Bootstrap")
    lines.append(f"- delta_success_mean: {bs.get('delta_success_mean', 0.0):.6f}")
    ci = bs.get("delta_success_ci95", [0.0, 0.0])
    lines.append(f"- delta_success_ci95: [{ci[0]:.6f}, {ci[1]:.6f}]")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute world-clustered uncertainty and significance for A/B eval results.")
    parser.add_argument("--base-results", required=True)
    parser.add_argument("--sft-results", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--output-md", default="")
    args = parser.parse_args()

    base_path = Path(args.base_results)
    sft_path = Path(args.sft_results)
    if not base_path.exists():
        raise SystemExit(f"base results not found: {base_path}")
    if not sft_path.exists():
        raise SystemExit(f"sft results not found: {sft_path}")

    base_rows = _read_jsonl(base_path)
    sft_rows = _read_jsonl(sft_path)
    pairs = _pair_rows(base_rows=base_rows, sft_rows=sft_rows)

    overall_counts = _wins_losses_ties(pairs)
    by_suite: Dict[str, Dict[str, Any]] = {}
    for suite in sorted({str(row.get("suite", "")) for row in pairs}):
        suite_pairs = [row for row in pairs if str(row.get("suite", "")) == suite]
        counts = _wins_losses_ties(suite_pairs)
        by_suite[suite] = {
            **counts,
            "n": len(suite_pairs),
            "sign_test_two_sided_p": _exact_two_sided_sign_test(
                counts["wins_sft_over_base"],
                counts["wins_base_over_sft"],
            ),
        }

    report = {
        "base_results": str(base_path),
        "sft_results": str(sft_path),
        "overall": {
            "n_tasks": len(pairs),
            **overall_counts,
            "sign_test_two_sided_p": _exact_two_sided_sign_test(
                overall_counts["wins_sft_over_base"],
                overall_counts["wins_base_over_sft"],
            ),
        },
        "by_suite": by_suite,
        "world_level": _world_level_summary(pairs),
        "world_cluster_bootstrap": _cluster_bootstrap_delta_success(
            pairs=pairs,
            samples=int(args.bootstrap_samples),
            seed=int(args.seed),
        ),
    }

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_build_markdown(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
