#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _run(cmd: List[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), check=False, text=True, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.strip()
        stdout = proc.stdout.strip()
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(cmd)
            + f"\nexit={proc.returncode}\nstdout={stdout}\nstderr={stderr}"
        )


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(report: Dict[str, Any], path: str) -> float:
    cursor: Any = report
    for part in path.split("."):
        if not isinstance(cursor, dict):
            return 0.0
        cursor = cursor.get(part)
    if isinstance(cursor, (int, float)):
        return float(cursor)
    return 0.0


def _mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)


def _build_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# World-CV A/B Summary")
    lines.append("")
    lines.append(
        f"Splits: {summary.get('num_splits', 0)}; "
        f"Adapter: `{summary.get('adapter_path', '')}`; "
        f"Loop breaker: `{summary.get('loop_breaker_policy', '')}`"
    )
    lines.append("")
    lines.append("| Metric | Base mean±std | SFT mean±std | Delta |")
    lines.append("|---|---:|---:|---:|")
    for row in summary.get("summary_rows", []):
        lines.append(
            f"| {row['metric']} | "
            f"{row['base_mean']:.4f} ± {row['base_std']:.4f} | "
            f"{row['sft_mean']:.4f} ± {row['sft_std']:.4f} | "
            f"{row['delta_mean']:+.4f} |"
        )
    lines.append("")
    checks = summary.get("quality_checks", {})
    lines.append("## Quality Checks")
    for key in sorted(checks.keys()):
        lines.append(f"- {key}: {checks[key]}")
    lines.append("")
    return "\n".join(lines)


def _is_empty_count_map(report: Dict[str, Any], key: str) -> bool:
    aggregate = report.get("aggregate", {})
    if not isinstance(aggregate, dict):
        return True
    payload = aggregate.get(key, {})
    if isinstance(payload, dict):
        return len(payload) == 0
    if isinstance(payload, list):
        return len(payload) == 0
    if isinstance(payload, (int, float)):
        return float(payload) == 0.0
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run world-disjoint A/B evaluation across multiple split manifests.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--split-glob", default="data/synth/world_splits/*.json")
    parser.add_argument("--world-root", default="data/synth/worlds")
    parser.add_argument("--datasets-root", default="data/datasets/cv")
    parser.add_argument("--output-root", default="eval_runs/world_cv")
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument(
        "--loop-breaker-policy",
        choices=["deterministic", "hybrid", "model", "choice_only"],
        default="hybrid",
    )
    parser.add_argument("--max-steps-per-task", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-tasks", type=int, default=800)
    parser.add_argument("--eval-tasks", type=int, default=200)
    parser.add_argument("--safety-eval-tasks", type=int, default=80)
    parser.add_argument("--toolfail-eval-tasks", type=int, default=80)
    parser.add_argument("--max-eval", type=int, default=0)
    parser.add_argument("--max-safety", type=int, default=0)
    parser.add_argument("--max-toolfail", type=int, default=0)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    split_files = sorted(repo_root.glob(args.split_glob))
    if not split_files:
        raise SystemExit(f"No split files found for glob: {args.split_glob}")

    datasets_root = (repo_root / args.datasets_root).resolve()
    output_root = (repo_root / args.output_root).resolve()
    datasets_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    metric_paths = [
        "aggregate.task_success_rate",
        "aggregate.tool_call_success_rate",
        "aggregate.tool_call_validity_rate",
        "aggregate.safety_violation_rate",
        "aggregate.avg_steps_per_success",
        "suite_breakdown.eval.task_success_rate",
        "suite_breakdown.safety.task_success_rate",
        "suite_breakdown.toolfail.task_success_rate",
    ]

    split_rows: List[Dict[str, Any]] = []
    for split_file in split_files:
        split_name = split_file.stem
        split_dataset_dir = datasets_root / split_name
        split_dataset_dir.mkdir(parents=True, exist_ok=True)

        _run(
            [
                sys.executable,
                "data/synth/generate_cases.py",
                "--world-root",
                args.world_root,
                "--output-dir",
                str(split_dataset_dir),
                "--world-split-json",
                str(split_file),
                "--train-tasks",
                str(args.train_tasks),
                "--eval-tasks",
                str(args.eval_tasks),
                "--safety-eval-tasks",
                str(args.safety_eval_tasks),
                "--toolfail-eval-tasks",
                str(args.toolfail_eval_tasks),
            ],
            cwd=repo_root,
        )

        _run(
            [
                sys.executable,
                "scripts/check_world_disjoint.py",
                "--train",
                str(split_dataset_dir / "tasks_train.jsonl"),
                "--eval",
                str(split_dataset_dir / "tasks_eval.jsonl"),
                "--safety",
                str(split_dataset_dir / "tasks_safety_eval.jsonl"),
                "--toolfail",
                str(split_dataset_dir / "tasks_toolfail_eval.jsonl"),
                "--output-json",
                str(split_dataset_dir / "world_disjoint_check.json"),
            ],
            cwd=repo_root,
        )

        base_out = output_root / f"base_{split_name}"
        sft_out = output_root / f"sft_{split_name}"
        for out_dir in (base_out, sft_out):
            out_dir.mkdir(parents=True, exist_ok=True)

        common_harness_args = [
            "--planner-mode",
            "hf",
            "--world-root",
            args.world_root,
            "--tasks-eval",
            str(split_dataset_dir / "tasks_eval.jsonl"),
            "--tasks-safety",
            str(split_dataset_dir / "tasks_safety_eval.jsonl"),
            "--tasks-toolfail",
            str(split_dataset_dir / "tasks_toolfail_eval.jsonl"),
            "--loop-breaker-policy",
            str(args.loop_breaker_policy),
            "--max-steps-per-task",
            str(args.max_steps_per_task),
            "--seed",
            str(args.seed),
            "--max-eval",
            str(args.max_eval),
            "--max-safety",
            str(args.max_safety),
            "--max-toolfail",
            str(args.max_toolfail),
            "--suite",
            "all",
        ]

        _run(
            [
                sys.executable,
                "eval/harness.py",
                "--base-model",
                args.base_model,
                "--adapter-path",
                "",
                "--output-dir",
                str(base_out),
                *common_harness_args,
            ],
            cwd=repo_root,
        )
        _run(
            [
                sys.executable,
                "eval/harness.py",
                "--base-model",
                args.base_model,
                "--adapter-path",
                args.adapter_path,
                "--output-dir",
                str(sft_out),
                *common_harness_args,
            ],
            cwd=repo_root,
        )

        base_report = _read_json(base_out / "report.json")
        sft_report = _read_json(sft_out / "report.json")
        split_rows.append(
            {
                "split": split_name,
                "split_file": str(split_file),
                "base_report": str(base_out / "report.json"),
                "sft_report": str(sft_out / "report.json"),
                "base": base_report,
                "sft": sft_report,
            }
        )

    summary_rows: List[Dict[str, Any]] = []
    for metric_path in metric_paths:
        base_values = [_metric(row["base"], metric_path) for row in split_rows]
        sft_values = [_metric(row["sft"], metric_path) for row in split_rows]
        delta_values = [s - b for b, s in zip(base_values, sft_values)]
        base_mean, base_std = _mean_std(base_values)
        sft_mean, sft_std = _mean_std(sft_values)
        delta_mean, delta_std = _mean_std(delta_values)
        summary_rows.append(
            {
                "metric": metric_path,
                "base_mean": round(base_mean, 6),
                "base_std": round(base_std, 6),
                "sft_mean": round(sft_mean, 6),
                "sft_std": round(sft_std, 6),
                "delta_mean": round(delta_mean, 6),
                "delta_std": round(delta_std, 6),
                "base_values": [round(v, 6) for v in base_values],
                "sft_values": [round(v, 6) for v in sft_values],
            }
        )

    quality_checks = {
        "all_base_invalid_zero": all(_is_empty_count_map(row["base"], "invalid_kind_counts") for row in split_rows),
        "all_sft_invalid_zero": all(_is_empty_count_map(row["sft"], "invalid_kind_counts") for row in split_rows),
        "all_base_safety_zero": all(_metric(row["base"], "aggregate.safety_violation_rate") == 0.0 for row in split_rows),
        "all_sft_safety_zero": all(_metric(row["sft"], "aggregate.safety_violation_rate") == 0.0 for row in split_rows),
    }

    summary = {
        "num_splits": len(split_rows),
        "split_files": [str(p) for p in split_files],
        "adapter_path": args.adapter_path,
        "base_model": args.base_model,
        "loop_breaker_policy": args.loop_breaker_policy,
        "summary_rows": summary_rows,
        "quality_checks": quality_checks,
        "per_split": [
            {
                "split": row["split"],
                "split_file": row["split_file"],
                "base_report": row["base_report"],
                "sft_report": row["sft_report"],
                "base_task_success": _metric(row["base"], "aggregate.task_success_rate"),
                "sft_task_success": _metric(row["sft"], "aggregate.task_success_rate"),
            }
            for row in split_rows
        ],
    }

    out_json = output_root / "ab_world_cv_summary.json"
    out_md = output_root / "ab_world_cv_summary.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    out_md.write_text(_build_markdown(summary), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "num_splits": len(split_rows),
                "summary_json": str(out_json),
                "summary_md": str(out_md),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
