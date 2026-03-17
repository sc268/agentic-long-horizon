#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter.prompt_hygiene import find_prompt_hygiene_violations


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail if planner prompt payloads include world/debug leakage.")
    parser.add_argument("--trace-file", default="data/datasets/sft_traces_train.jsonl")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    trace_path = Path(args.trace_file)
    if not trace_path.exists():
        raise SystemExit(f"trace file not found: {trace_path}")

    traces = _read_jsonl(trace_path)
    if args.max_samples > 0:
        traces = traces[: args.max_samples]

    violation_rows: List[Dict[str, Any]] = []
    for trace in traces:
        task_id = str(trace.get("task_id", ""))
        for step in trace.get("steps", []):
            step_index = int(step.get("step_index", 0) or 0)
            planner_input = step.get("planner_input", {})
            violations = find_prompt_hygiene_violations(planner_input)
            if violations:
                violation_rows.append(
                    {
                        "task_id": task_id,
                        "step_index": step_index,
                        "violations": violations,
                    }
                )

    report = {
        "ok": len(violation_rows) == 0,
        "trace_file": str(trace_path),
        "num_traces": len(traces),
        "num_violating_steps": len(violation_rows),
        "examples": violation_rows[:20],
    }

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=True))
    if violation_rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
