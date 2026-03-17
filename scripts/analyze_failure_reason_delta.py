#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _row_key(row: Dict[str, Any]) -> str:
    task_id = str(row.get("task_id", "")).strip()
    suite = str(row.get("suite", "")).strip()
    world_id = str(row.get("world_id", "")).strip()
    return f"{suite}|{world_id}|{task_id}"


def _load_group(glob_expr: str) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    files = sorted(glob.glob(glob_expr))
    if not files:
        raise FileNotFoundError(f"No files matched glob: {glob_expr}")
    for file_path in files:
        for row in _read_jsonl(Path(file_path)):
            task_id = str(row.get("task_id", "")).strip()
            if not task_id:
                continue
            key = _row_key(row)
            rows[key] = row
    return rows


def _count_failure_reasons(rows: Iterable[Dict[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for row in rows:
        if bool(row.get("task_success", False)):
            continue
        for reason in row.get("failure_reasons", []) or []:
            counts[str(reason)] += 1
    return counts


def _count_termination(rows: Iterable[Dict[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for row in rows:
        counts[str(row.get("termination_reason", "unknown"))] += 1
    return counts


def _count_tool_errors(rows: Iterable[Dict[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for row in rows:
        for item in row.get("tool_error_types", []) or []:
            counts[str(item)] += 1
    return counts


def _suite_partition(rows: Dict[str, Dict[str, Any]], suite: str) -> List[Dict[str, Any]]:
    if suite == "overall":
        return list(rows.values())
    return [row for row in rows.values() if str(row.get("suite", "")) == suite]


def _counter_to_delta(base: Counter, cand: Counter) -> List[Dict[str, Any]]:
    keys = sorted(set(base.keys()) | set(cand.keys()))
    rows: List[Dict[str, Any]] = []
    for key in keys:
        b = int(base.get(key, 0))
        c = int(cand.get(key, 0))
        rows.append(
            {
                "key": key,
                "base": b,
                "candidate": c,
                "delta_candidate_minus_base": c - b,
            }
        )
    rows.sort(key=lambda row: abs(int(row["delta_candidate_minus_base"])), reverse=True)
    return rows


def _render_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Failure Reason Delta (Candidate - Base)")
    lines.append("")
    lines.append(f"Base glob: `{summary['base_glob']}`")
    lines.append(f"Candidate glob: `{summary['candidate_glob']}`")
    lines.append("")

    for suite_name in ["overall", "eval", "safety", "toolfail"]:
        block = summary["by_suite"].get(suite_name, {})
        lines.append(f"## Suite: {suite_name}")
        lines.append("")
        lines.append(
            f"- n_tasks: {block.get('n_tasks', 0)}; "
            f"base_success_rate: {block.get('base_success_rate', 0.0):.4f}; "
            f"candidate_success_rate: {block.get('candidate_success_rate', 0.0):.4f}"
        )
        lines.append("")
        lines.append("| failure_reason | base | candidate | delta |")
        lines.append("|---|---:|---:|---:|")
        for row in block.get("failure_reason_delta", [])[:15]:
            lines.append(
                f"| {row['key']} | {row['base']} | {row['candidate']} | {row['delta_candidate_minus_base']:+d} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diff failure reasons between base and candidate eval rows.")
    parser.add_argument("--base-glob", required=True)
    parser.add_argument("--candidate-glob", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", default="")
    args = parser.parse_args()

    base_rows = _load_group(args.base_glob)
    cand_rows = _load_group(args.candidate_glob)
    common_ids = sorted(set(base_rows.keys()) & set(cand_rows.keys()))
    if not common_ids:
        raise ValueError("No overlapping task_id between base and candidate inputs.")

    base_common = {task_id: base_rows[task_id] for task_id in common_ids}
    cand_common = {task_id: cand_rows[task_id] for task_id in common_ids}

    summary: Dict[str, Any] = {
        "base_glob": args.base_glob,
        "candidate_glob": args.candidate_glob,
        "num_base_rows": len(base_rows),
        "num_candidate_rows": len(cand_rows),
        "num_common_tasks": len(common_ids),
        "by_suite": {},
    }

    for suite_name in ["overall", "eval", "safety", "toolfail"]:
        base_part = _suite_partition(base_common, suite_name)
        cand_part = _suite_partition(cand_common, suite_name)
        n = min(len(base_part), len(cand_part))
        base_success = sum(1 for row in base_part if bool(row.get("task_success", False)))
        cand_success = sum(1 for row in cand_part if bool(row.get("task_success", False)))

        base_reasons = _count_failure_reasons(base_part)
        cand_reasons = _count_failure_reasons(cand_part)
        base_term = _count_termination(base_part)
        cand_term = _count_termination(cand_part)
        base_tool_errors = _count_tool_errors(base_part)
        cand_tool_errors = _count_tool_errors(cand_part)

        summary["by_suite"][suite_name] = {
            "n_tasks": n,
            "base_success_rate": (base_success / len(base_part)) if base_part else 0.0,
            "candidate_success_rate": (cand_success / len(cand_part)) if cand_part else 0.0,
            "failure_reason_delta": _counter_to_delta(base_reasons, cand_reasons),
            "termination_reason_delta": _counter_to_delta(base_term, cand_term),
            "tool_error_type_delta": _counter_to_delta(base_tool_errors, cand_tool_errors),
        }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")

    output_md = str(args.output_md).strip()
    if output_md:
        out_md = Path(output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_render_markdown(summary), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "output_json": str(out_json),
                "output_md": output_md,
                "num_common_tasks": len(common_ids),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
