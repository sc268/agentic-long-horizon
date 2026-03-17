#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Tuple


METRICS = (
    ("overall_success", ("aggregate", "task_success_rate")),
    ("eval_success", ("suite_breakdown", "eval", "task_success_rate")),
    ("safety_success", ("suite_breakdown", "safety", "task_success_rate")),
    ("toolfail_success", ("suite_breakdown", "toolfail", "task_success_rate")),
    ("tool_call_success", ("aggregate", "tool_call_success_rate")),
    ("avg_steps", ("aggregate", "avg_steps_per_success")),
)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_metric(report: Dict[str, Any], path: Tuple[str, ...]) -> float:
    cur: Any = report
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return float("nan")
        cur = cur[key]
    try:
        return float(cur)
    except Exception:
        return float("nan")


def _fmt_mean_std(values: List[float]) -> str:
    clean = [v for v in values if not math.isnan(v)]
    if not clean:
        return "nan"
    mu = mean(clean)
    sd = pstdev(clean) if len(clean) > 1 else 0.0
    return f"{mu:.4f} ± {sd:.4f}"


def _policy_report_path(eval_root: Path, policy_key: str, fold: int) -> Path:
    return eval_root / f"{policy_key}_fold{fold}" / "report.json"


def _validate_splits(splits_dir: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    ok = True
    for fold_file in sorted(splits_dir.glob("fold*.json")):
        payload = _read_json(fold_file)
        train_ids = {str(x) for x in payload.get("train_world_ids", [])}
        eval_ids = {str(x) for x in payload.get("eval_world_ids", [])}
        overlap = sorted(train_ids & eval_ids)
        row = {
            "split_file": str(fold_file),
            "ok": not bool(overlap),
            "overlap_world_ids": overlap,
            "overlap_count": len(overlap),
        }
        rows.append(row)
        if overlap:
            ok = False
    return {"ok": ok, "splits_dir": str(splits_dir), "splits": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize strict CV Table A across folds.")
    parser.add_argument("--eval-root", default="eval_runs/cv64_k5_strict")
    parser.add_argument("--splits-dir", default="data/synth/world_splits/cv64_k5")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--output-json", default="eval_runs/cv64_k5_strict/tableA_summary.json")
    parser.add_argument("--output-md", default="eval_runs/cv64_k5_strict/tableA_summary.md")
    args = parser.parse_args()

    eval_root = Path(args.eval_root)
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    policy_map = {
        "base": "base",
        "sft": "sft",
        "rl_baseinit": "rl_baseinit",
        "sftplusrl": "sftplusrl",
    }

    fold_rows: Dict[str, Dict[str, Any]] = {}
    summary_rows: Dict[str, Dict[str, Any]] = {}

    for policy_label, policy_key in policy_map.items():
        per_metric_values: Dict[str, List[float]] = {name: [] for name, _ in METRICS}
        per_fold: Dict[str, Dict[str, float]] = {}
        for fold in folds:
            report_path = _policy_report_path(eval_root, policy_key, fold)
            if not report_path.exists():
                raise FileNotFoundError(f"Missing report: {report_path}")
            report = _read_json(report_path)
            vals: Dict[str, float] = {}
            for metric_name, metric_path in METRICS:
                value = _extract_metric(report, metric_path)
                vals[metric_name] = value
                per_metric_values[metric_name].append(value)
            per_fold[f"fold{fold}"] = vals
        fold_rows[policy_label] = per_fold

        summary: Dict[str, Any] = {"policy": policy_label}
        for metric_name, _ in METRICS:
            values = per_metric_values[metric_name]
            clean = [v for v in values if not math.isnan(v)]
            summary[f"{metric_name}_mean"] = mean(clean) if clean else float("nan")
            summary[f"{metric_name}_std"] = pstdev(clean) if len(clean) > 1 else 0.0
            summary[f"{metric_name}_mean_std"] = _fmt_mean_std(values)
        summary_rows[policy_label] = summary

    split_check = _validate_splits(Path(args.splits_dir))
    payload = {
        "ok": bool(split_check.get("ok", False)),
        "eval_root": str(eval_root),
        "folds": folds,
        "split_validation": split_check,
        "metrics": [name for name, _ in METRICS],
        "summary": summary_rows,
        "per_fold": fold_rows,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append("| Policy | Overall success | Eval success | Safety success | Toolfail success | Tool-call success | Avg steps |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    order = ("base", "sft", "rl_baseinit", "sftplusrl")
    for policy in order:
        row = summary_rows[policy]
        lines.append(
            "| "
            + policy
            + " | "
            + row["overall_success_mean_std"]
            + " | "
            + row["eval_success_mean_std"]
            + " | "
            + row["safety_success_mean_std"]
            + " | "
            + row["toolfail_success_mean_std"]
            + " | "
            + row["tool_call_success_mean_std"]
            + " | "
            + row["avg_steps_mean_std"]
            + " |"
        )
    lines.append("")
    lines.append(f"Split disjoint check: {'PASS' if split_check.get('ok', False) else 'FAIL'}")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"ok": payload["ok"], "output_json": str(out_json), "output_md": str(out_md)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
