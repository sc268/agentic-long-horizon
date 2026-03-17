#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter import AgentLoop, HeuristicPlannerEngine, Verifier
from tools import ConfluenceTools, JiraTools, LocalSandboxStore, MCPClient, SafetyGate, SafetyGatePolicy, register_sandbox_tools


def parse_context(context_json: str | None) -> Dict[str, object]:
    if not context_json:
        return {}
    return json.loads(context_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one AgentFlow task against local sandbox")
    parser.add_argument("--query", required=True)
    parser.add_argument("--context-json", help="JSON string of context refs")
    parser.add_argument("--world", default="data/synth/world.json")
    parser.add_argument("--sandbox-db", default="data/synth/sandbox_db.json")
    parser.add_argument("--confirmation-token", default="CONFIRM")
    args = parser.parse_args()

    world_path = Path(args.world)
    if world_path.exists():
        world = json.loads(world_path.read_text(encoding="utf-8"))
        store = LocalSandboxStore(args.sandbox_db)
        store.upsert_world(world)
    else:
        store = LocalSandboxStore(args.sandbox_db)

    client = MCPClient(audit_log_path="eval/tool_audit.log")
    register_sandbox_tools(client, store)

    gate = SafetyGate(
        SafetyGatePolicy(
            require_confirmation_for_high_impact=True,
            expected_confirmation_token=args.confirmation_token,
        )
    )
    jira = JiraTools(client=client, safety_gate=gate)
    conf = ConfluenceTools(client=client, safety_gate=gate)

    loop = AgentLoop(
        planner=HeuristicPlannerEngine(),
        verifier=Verifier(),
        tool_registry={
            "jira.search_issues": jira.search_issues,
            "jira.get_issue": jira.get_issue,
            "jira.create_issue": jira.create_issue,
            "jira.update_issue": jira.update_issue,
            "confluence.search_pages": conf.search_pages,
            "confluence.get_page": conf.get_page,
            "confluence.create_page": conf.create_page,
            "confluence.update_page": conf.update_page,
        },
    )

    run_output = loop.run(
        user_query=args.query,
        context_refs=parse_context(args.context_json),
        confirmation_token=args.confirmation_token,
    )
    print(json.dumps(run_output, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
