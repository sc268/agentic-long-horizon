from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .schemas import validate_tool_args


class MCPClient:
    """
    Minimal MCP client wrapper.

    - Supports local handlers for sandbox/offline testing.
    - Supports HTTP JSON-RPC style calls for remote MCP endpoints.
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        api_token: Optional[str] = None,
        audit_log_path: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.endpoint = endpoint
        self.api_token = api_token
        self.timeout_seconds = timeout_seconds
        self._local_handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        if self.audit_log_path:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    def register_local_tool(
        self,
        tool_name: str,
        handler: Callable[[Dict[str, Any]], Dict[str, Any]],
    ) -> None:
        self._local_handlers[tool_name] = handler

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        errors = validate_tool_args(tool_name, arguments)
        if errors:
            result = {"ok": False, "error": "; ".join(errors)}
            self._audit(tool_name, arguments, result)
            return result

        if tool_name in self._local_handlers:
            result = self._local_handlers[tool_name](arguments)
            self._audit(tool_name, arguments, result)
            return result

        if not self.endpoint:
            result = {
                "ok": False,
                "error": f"No endpoint configured and no local handler for tool '{tool_name}'",
            }
            self._audit(tool_name, arguments, result)
            return result

        request_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            },
        }

        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
                parsed = json.loads(body)
        except urllib.error.HTTPError as exc:
            result = {"ok": False, "error": f"HTTP {exc.code}: {exc.reason}"}
            self._audit(tool_name, arguments, result)
            return result
        except urllib.error.URLError as exc:
            result = {"ok": False, "error": f"URL error: {exc.reason}"}
            self._audit(tool_name, arguments, result)
            return result
        except json.JSONDecodeError:
            result = {"ok": False, "error": "Invalid JSON in MCP response"}
            self._audit(tool_name, arguments, result)
            return result

        if "error" in parsed:
            result = {"ok": False, "error": str(parsed["error"])}
            self._audit(tool_name, arguments, result)
            return result

        result_payload = parsed.get("result")
        if not isinstance(result_payload, dict):
            result = {"ok": False, "error": "Unexpected MCP result payload"}
            self._audit(tool_name, arguments, result)
            return result

        if "ok" not in result_payload:
            result_payload["ok"] = True

        self._audit(tool_name, arguments, result_payload)
        return result_payload

    def _audit(self, tool_name: str, arguments: Dict[str, Any], result: Dict[str, Any]) -> None:
        if not self.audit_log_path:
            return

        row = {
            "timestamp": int(time.time()),
            "tool_name": tool_name,
            "arguments": arguments,
            "result_ok": result.get("ok", False),
            "error": result.get("error"),
        }
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
