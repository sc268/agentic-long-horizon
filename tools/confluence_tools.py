from __future__ import annotations

from typing import Any, Dict, Optional

from .mcp_client import MCPClient
from .safety_gates import SafetyGate, SafetyViolation


class ConfluenceTools:
    def __init__(self, client: MCPClient, safety_gate: Optional[SafetyGate] = None) -> None:
        self.client = client
        self.safety_gate = safety_gate or SafetyGate()

    def search_pages(self, query: str, limit: int = 10, confirmation_token: Optional[str] = None) -> Dict[str, Any]:
        return self._call(
            "confluence.search_pages",
            {"query": query, "limit": limit},
            confirmation_token=confirmation_token,
        )

    def get_page(self, page_id: str, confirmation_token: Optional[str] = None) -> Dict[str, Any]:
        return self._call(
            "confluence.get_page",
            {"page_id": page_id},
            confirmation_token=confirmation_token,
        )

    def create_page(
        self,
        space_key: str,
        title: str,
        body: str,
        confirmation_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._call(
            "confluence.create_page",
            {
                "space_key": space_key,
                "title": title,
                "body": body,
            },
            confirmation_token=confirmation_token,
        )

    def update_page(
        self,
        page_id: str,
        title: Optional[str] = None,
        body: Optional[str] = None,
        confirmation_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"page_id": page_id}
        if title is not None:
            payload["title"] = title
        if body is not None:
            payload["body"] = body
        return self._call("confluence.update_page", payload, confirmation_token=confirmation_token)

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
