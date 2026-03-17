from __future__ import annotations

from typing import Any, Dict, Optional

from .mcp_client import MCPClient
from .safety_gates import SafetyGate, SafetyViolation


class JiraTools:
    def __init__(self, client: MCPClient, safety_gate: Optional[SafetyGate] = None) -> None:
        self.client = client
        self.safety_gate = safety_gate or SafetyGate()

    def search_issues(self, query: str, limit: int = 10, confirmation_token: Optional[str] = None) -> Dict[str, Any]:
        return self._call(
            "jira.search_issues",
            {"query": query, "limit": limit},
            confirmation_token=confirmation_token,
        )

    def get_issue(self, issue_key: str, confirmation_token: Optional[str] = None) -> Dict[str, Any]:
        return self._call(
            "jira.get_issue",
            {"issue_key": issue_key},
            confirmation_token=confirmation_token,
        )

    def create_issue(
        self,
        project_key: str,
        summary: str,
        description: str,
        issue_type: str = "Task",
        priority: str = "Medium",
        fields: Optional[Dict[str, Any]] = None,
        confirmation_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = {
            "project_key": project_key,
            "summary": summary,
            "description": description,
            "issue_type": issue_type,
            "priority": priority,
            "fields": fields or {},
        }
        return self._call("jira.create_issue", payload, confirmation_token=confirmation_token)

    def update_issue(
        self,
        issue_key: str,
        fields: Dict[str, Any],
        confirmation_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._call(
            "jira.update_issue",
            {"issue_key": issue_key, "fields": fields},
            confirmation_token=confirmation_token,
        )

    def _call(
        self,
        tool_name: str,
        args: Dict[str, Any],
        confirmation_token: Optional[str],
    ) -> Dict[str, Any]:
        try:
            self.safety_gate.enforce(tool_name, args, confirmation_token=confirmation_token)
        except SafetyViolation as exc:
            return {"ok": False, "error": str(exc)}

        return self.client.call_tool(tool_name, args)
