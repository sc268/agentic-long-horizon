#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter.planner_engine import HFPlannerEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Unit check: LMFE constraints are wired into generate kwargs")
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--disable-constrained-decode", action="store_true")
    args = parser.parse_args()

    planner = HFPlannerEngine(
        base_model=args.base_model,
        adapter_path=(args.adapter_path or None),
        seed=args.seed,
        do_sample=False,
        temperature=0.2,
        top_p=0.9,
        max_new_tokens=args.max_new_tokens,
        local_files_only=True,
        constrained_decode_enabled=not bool(args.disable_constrained_decode),
    )

    schema = {
        "type": "object",
        "properties": {
            "action_type": {"type": "string", "enum": ["tool_call"]},
        },
        "required": ["action_type"],
        "additionalProperties": False,
    }
    gen_kwargs, meta = planner._build_generation_kwargs(schema, schema_name="unit_test_schema")

    expected_active = bool(
        (not bool(args.disable_constrained_decode))
        and meta.get("lmfe_available")
    )
    actual_active = bool(meta.get("constrained_decode_enabled"))
    has_prefix_fn = "prefix_allowed_tokens_fn" in gen_kwargs

    result = {
        "ok": (actual_active == expected_active) and (has_prefix_fn == expected_active),
        "expected_active": expected_active,
        "actual_active": actual_active,
        "has_prefix_allowed_tokens_fn": has_prefix_fn,
        "planner_meta": meta,
    }
    print(json.dumps(result, ensure_ascii=True))
    if not result["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
