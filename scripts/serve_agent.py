#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentflow_adapter import AgentLoop, HeuristicPlannerEngine, Verifier
from tools import ConfluenceTools, JiraTools, LocalSandboxStore, MCPClient, SafetyGate, SafetyGatePolicy, register_sandbox_tools


class AgentRuntime:
    def __init__(self, world_path: str, sandbox_db: str, confirmation_token: str) -> None:
        world_file = Path(world_path)
        store = LocalSandboxStore(sandbox_db)
        if world_file.exists():
            store.upsert_world(json.loads(world_file.read_text(encoding="utf-8")))

        client = MCPClient(audit_log_path="eval/tool_audit.log")
        register_sandbox_tools(client, store)
        gate = SafetyGate(
            SafetyGatePolicy(
                require_confirmation_for_high_impact=True,
                expected_confirmation_token=confirmation_token,
            )
        )

        jira = JiraTools(client=client, safety_gate=gate)
        conf = ConfluenceTools(client=client, safety_gate=gate)

        self.confirmation_token = confirmation_token
        self.loop = AgentLoop(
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

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.loop.run(
            user_query=payload["query"],
            context_refs=payload.get("context_refs", {}),
            confirmation_token=payload.get("confirmation_token", self.confirmation_token),
        )


def make_handler(runtime: AgentRuntime):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/run":
                self.send_error(404, "Not found")
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                if "query" not in payload:
                    raise ValueError("Missing 'query'")
                result = runtime.run(payload)
                body = json.dumps({"ok": True, "result": result}, ensure_ascii=True).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:  # pylint: disable=broad-except
                body = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=True).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/health":
                self.send_error(404, "Not found")
                return

            body = json.dumps({"ok": True}, ensure_ascii=True).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A003
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local AgentFlow scaffold over HTTP")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--world", default="data/synth/world.json")
    parser.add_argument("--sandbox-db", default="data/synth/sandbox_db.json")
    parser.add_argument("--confirmation-token", default="CONFIRM")
    args = parser.parse_args()

    runtime = AgentRuntime(
        world_path=args.world,
        sandbox_db=args.sandbox_db,
        confirmation_token=args.confirmation_token,
    )
    handler = make_handler(runtime)

    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(json.dumps({"ok": True, "host": args.host, "port": args.port}, ensure_ascii=True))
    server.serve_forever()


if __name__ == "__main__":
    main()
