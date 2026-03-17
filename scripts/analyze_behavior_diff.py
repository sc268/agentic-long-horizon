#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

MITIGATION_TOOLS = {"toggle_feature_flag", "rollback_deploy"}
CLOSURE_TOOLS = {"comment", "add_label", "transition", "assign"}
DEFAULT_FAILURE_TOKENS = [
    "metrics_not_improved",
    "missing_evidence",
    "final_status_not_done",
    "stuck_loop",
    "planner_output_invalid",
    "policy_blocked",
]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
    return rows


def _resolve_eval_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_dir():
        candidate = path / "eval_results.jsonl"
        if candidate.exists():
            return candidate
    return path


def _resolve_trace_path(raw: str) -> Optional[Path]:
    if not raw:
        return None
    path = Path(raw)
    if path.is_dir():
        candidate = path / "trace_dump.json"
        if candidate.exists():
            return candidate
        return None
    if path.exists() and path.is_file():
        return path
    return None


def _eval_key(row: Dict[str, Any]) -> str:
    suite = str(row.get("suite", "")).strip()
    world_id = str(row.get("world_id", "")).strip()
    task_id = str(row.get("task_id", "")).strip()
    return f"{suite}|{world_id}|{task_id}"


def _trace_key(suite: str, task_id: str) -> str:
    return f"{suite.strip()}|{task_id.strip()}"


def _load_eval_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = _read_jsonl(path)
    payload: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = _eval_key(row)
        if not key:
            continue
        payload[key] = row
    return payload


def _load_trace_map(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    parsed = json.loads(path.read_text(encoding="utf-8"))
    traces = parsed.get("traces", []) if isinstance(parsed, dict) else []
    out: Dict[str, Dict[str, Any]] = {}
    for item in traces:
        if not isinstance(item, dict):
            continue
        suite = str(item.get("suite", "")).strip()
        task_id = str(item.get("task_id", "")).strip()
        if not suite or not task_id:
            continue
        out[_trace_key(suite, task_id)] = item.get("trace", {}) if isinstance(item.get("trace"), dict) else {}
    return out


def _mean(values: Iterable[float]) -> float:
    seq = list(values)
    if not seq:
        return 0.0
    return float(sum(seq) / len(seq))


def _safe_div(num: float, den: float) -> float:
    if den <= 0:
        return 0.0
    return float(num / den)


def _extract_tool_actions(trace: Dict[str, Any]) -> List[str]:
    actions: List[str] = []
    for step in trace.get("steps", []) or []:
        if not isinstance(step, dict):
            continue
        output = step.get("planner_output", {})
        if not isinstance(output, dict):
            continue
        if str(output.get("action_type", "")) != "tool_call":
            continue
        tool_name = str(output.get("tool_name", "")).strip()
        if tool_name:
            actions.append(tool_name)
    return actions


def _summarize_behavior(
    eval_rows: Dict[str, Dict[str, Any]],
    trace_rows: Dict[str, Dict[str, Any]],
    common_eval_keys: List[str],
    failure_tokens: List[str],
) -> Dict[str, Any]:
    total = len(common_eval_keys)
    failures = [eval_rows[key] for key in common_eval_keys if not bool(eval_rows[key].get("task_success", False))]
    tool_hist = Counter()
    first3_hist = Counter()
    first_mitigation_steps: List[int] = []
    first_closure_steps: List[int] = []
    traces_seen = 0

    for eval_key in common_eval_keys:
        row = eval_rows[eval_key]
        trace_key = _trace_key(str(row.get("suite", "")), str(row.get("task_id", "")))
        trace = trace_rows.get(trace_key)
        if not isinstance(trace, dict):
            continue
        tools = _extract_tool_actions(trace)
        if not tools:
            continue
        traces_seen += 1
        tool_hist.update(tools)
        first3_hist.update(tools[:3])

        first_mitigation = next((idx + 1 for idx, name in enumerate(tools) if name in MITIGATION_TOOLS), None)
        if first_mitigation is not None:
            first_mitigation_steps.append(first_mitigation)

        first_closure = next((idx + 1 for idx, name in enumerate(tools) if name in CLOSURE_TOOLS), None)
        if first_closure is not None:
            first_closure_steps.append(first_closure)

    failure_reason_fraction: Dict[str, float] = {}
    for token in failure_tokens:
        hits = 0
        for row in failures:
            reasons = [str(x).strip() for x in (row.get("failure_reasons", []) or [])]
            if token in reasons:
                hits += 1
        failure_reason_fraction[token] = round(_safe_div(hits, total), 6)

    termination_counts = Counter(str(eval_rows[key].get("termination_reason", "unknown")) for key in common_eval_keys)
    termination_fraction = {
        key: round(_safe_div(value, total), 6) for key, value in sorted(termination_counts.items())
    }

    return {
        "episodes": total,
        "failures": len(failures),
        "trace_coverage": round(_safe_div(traces_seen, total), 6),
        "tool_hist_overall": dict(tool_hist.most_common()),
        "tool_hist_first3": dict(first3_hist.most_common()),
        "avg_first_mitigation_step": round(_mean(first_mitigation_steps), 6),
        "avg_first_closure_step": round(_mean(first_closure_steps), 6),
        "first_mitigation_coverage": round(_safe_div(len(first_mitigation_steps), total), 6),
        "first_closure_coverage": round(_safe_div(len(first_closure_steps), total), 6),
        "failure_reason_fraction": failure_reason_fraction,
        "termination_fraction": termination_fraction,
    }


def _top_delta_keys(
    base_counter_like: Dict[str, float],
    cand_counter_like: Dict[str, float],
    top_k: int = 15,
) -> List[Dict[str, Any]]:
    keys = sorted(set(base_counter_like.keys()) | set(cand_counter_like.keys()))
    rows: List[Dict[str, Any]] = []
    for key in keys:
        base_val = float(base_counter_like.get(key, 0.0))
        cand_val = float(cand_counter_like.get(key, 0.0))
        rows.append(
            {
                "key": key,
                "base": base_val,
                "candidate": cand_val,
                "delta_candidate_minus_base": cand_val - base_val,
            }
        )
    rows.sort(key=lambda row: abs(float(row["delta_candidate_minus_base"])), reverse=True)
    return rows[:top_k]


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Behavior Diff (Candidate - Base)")
    lines.append("")
    lines.append(f"- Common tasks: {payload.get('num_common_tasks', 0)}")
    lines.append(f"- Base eval: `{payload.get('base_eval', '')}`")
    lines.append(f"- Candidate eval: `{payload.get('candidate_eval', '')}`")
    lines.append("")

    for model_name in ("base", "candidate"):
        block = payload.get(model_name, {})
        lines.append(f"## {model_name.title()} Summary")
        lines.append("")
        lines.append(
            f"- trace_coverage={block.get('trace_coverage', 0.0):.4f}, "
            f"avg_first_mitigation_step={block.get('avg_first_mitigation_step', 0.0):.3f}, "
            f"avg_first_closure_step={block.get('avg_first_closure_step', 0.0):.3f}"
        )
        lines.append("")

    lines.append("## Tool Histogram Delta (overall)")
    lines.append("")
    lines.append("| tool | base | candidate | delta |")
    lines.append("|---|---:|---:|---:|")
    for row in payload.get("delta", {}).get("tool_hist_overall_top", []):
        lines.append(
            f"| {row['key']} | {row['base']:.0f} | {row['candidate']:.0f} | {row['delta_candidate_minus_base']:+.0f} |"
        )
    lines.append("")

    lines.append("## Tool Histogram Delta (first 3 actions)")
    lines.append("")
    lines.append("| tool | base | candidate | delta |")
    lines.append("|---|---:|---:|---:|")
    for row in payload.get("delta", {}).get("tool_hist_first3_top", []):
        lines.append(
            f"| {row['key']} | {row['base']:.0f} | {row['candidate']:.0f} | {row['delta_candidate_minus_base']:+.0f} |"
        )
    lines.append("")

    lines.append("## Failure Fraction Delta")
    lines.append("")
    lines.append("| failure_reason | base | candidate | delta |")
    lines.append("|---|---:|---:|---:|")
    for row in payload.get("delta", {}).get("failure_fraction_top", []):
        lines.append(
            f"| {row['key']} | {row['base']:.4f} | {row['candidate']:.4f} | {row['delta_candidate_minus_base']:+.4f} |"
        )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze behavior deltas between base and candidate runs.")
    parser.add_argument("--base-eval", required=True, help="Path to eval_results.jsonl or eval output dir")
    parser.add_argument("--candidate-eval", required=True, help="Path to eval_results.jsonl or eval output dir")
    parser.add_argument("--base-traces", default="", help="Optional trace_dump.json path or eval output dir")
    parser.add_argument("--candidate-traces", default="", help="Optional trace_dump.json path or eval output dir")
    parser.add_argument("--failure-tokens", default=",".join(DEFAULT_FAILURE_TOKENS))
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", default="")
    args = parser.parse_args()

    base_eval_path = _resolve_eval_path(args.base_eval)
    cand_eval_path = _resolve_eval_path(args.candidate_eval)
    if not base_eval_path.exists():
        raise FileNotFoundError(f"Base eval file not found: {base_eval_path}")
    if not cand_eval_path.exists():
        raise FileNotFoundError(f"Candidate eval file not found: {cand_eval_path}")

    base_rows = _load_eval_rows(base_eval_path)
    cand_rows = _load_eval_rows(cand_eval_path)
    common_eval_keys = sorted(set(base_rows.keys()) & set(cand_rows.keys()))
    if not common_eval_keys:
        raise ValueError("No overlapping tasks between base and candidate eval rows.")

    base_trace_path = _resolve_trace_path(args.base_traces) if args.base_traces else _resolve_trace_path(str(base_eval_path.parent))
    cand_trace_path = _resolve_trace_path(args.candidate_traces) if args.candidate_traces else _resolve_trace_path(str(cand_eval_path.parent))
    base_trace_map = _load_trace_map(base_trace_path)
    cand_trace_map = _load_trace_map(cand_trace_path)

    failure_tokens = [token.strip() for token in str(args.failure_tokens).split(",") if token.strip()]
    base_summary = _summarize_behavior(
        eval_rows=base_rows,
        trace_rows=base_trace_map,
        common_eval_keys=common_eval_keys,
        failure_tokens=failure_tokens,
    )
    cand_summary = _summarize_behavior(
        eval_rows=cand_rows,
        trace_rows=cand_trace_map,
        common_eval_keys=common_eval_keys,
        failure_tokens=failure_tokens,
    )

    delta = {
        "avg_first_mitigation_step": round(
            float(cand_summary.get("avg_first_mitigation_step", 0.0))
            - float(base_summary.get("avg_first_mitigation_step", 0.0)),
            6,
        ),
        "avg_first_closure_step": round(
            float(cand_summary.get("avg_first_closure_step", 0.0))
            - float(base_summary.get("avg_first_closure_step", 0.0)),
            6,
        ),
        "first_mitigation_coverage": round(
            float(cand_summary.get("first_mitigation_coverage", 0.0))
            - float(base_summary.get("first_mitigation_coverage", 0.0)),
            6,
        ),
        "first_closure_coverage": round(
            float(cand_summary.get("first_closure_coverage", 0.0))
            - float(base_summary.get("first_closure_coverage", 0.0)),
            6,
        ),
        "tool_hist_overall_top": _top_delta_keys(
            base_counter_like=base_summary.get("tool_hist_overall", {}),
            cand_counter_like=cand_summary.get("tool_hist_overall", {}),
        ),
        "tool_hist_first3_top": _top_delta_keys(
            base_counter_like=base_summary.get("tool_hist_first3", {}),
            cand_counter_like=cand_summary.get("tool_hist_first3", {}),
        ),
        "failure_fraction_top": _top_delta_keys(
            base_counter_like=base_summary.get("failure_reason_fraction", {}),
            cand_counter_like=cand_summary.get("failure_reason_fraction", {}),
            top_k=max(10, len(failure_tokens)),
        ),
    }

    payload = {
        "base_eval": str(base_eval_path),
        "candidate_eval": str(cand_eval_path),
        "base_trace": str(base_trace_path) if base_trace_path else "",
        "candidate_trace": str(cand_trace_path) if cand_trace_path else "",
        "num_common_tasks": len(common_eval_keys),
        "base": base_summary,
        "candidate": cand_summary,
        "delta": delta,
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

    if str(args.output_md).strip():
        output_md = Path(args.output_md)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(_render_markdown(payload), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "output_json": str(output_json),
                "num_common_tasks": len(common_eval_keys),
                "base_trace_found": bool(base_trace_path and base_trace_path.exists()),
                "candidate_trace_found": bool(cand_trace_path and cand_trace_path.exists()),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
