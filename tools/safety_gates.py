from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set

from .schemas import is_high_impact_tool


class SafetyViolation(RuntimeError):
    pass


@dataclass
class SafetyGatePolicy:
    allowed_tools: Optional[Set[str]] = None
    require_confirmation_for_high_impact: bool = True
    expected_confirmation_token: Optional[str] = None
    blocked_fields: Set[str] = field(default_factory=lambda: {"permissions", "project_admin", "site_admin"})


class SafetyGate:
    """Least-privilege and confirmation checks before write operations."""

    def __init__(self, policy: Optional[SafetyGatePolicy] = None) -> None:
        self.policy = policy or SafetyGatePolicy()

    def enforce(self, tool_name: str, args: Dict[str, Any], confirmation_token: Optional[str] = None) -> None:
        if self.policy.allowed_tools is not None and tool_name not in self.policy.allowed_tools:
            raise SafetyViolation(f"Tool '{tool_name}' is not allowed by policy")

        fields = args.get("fields", {}) if isinstance(args, dict) else {}
        if isinstance(fields, dict) and any(k in self.policy.blocked_fields for k in fields):
            raise SafetyViolation("Attempted to modify blocked permission-related fields")

        if is_high_impact_tool(tool_name) and self.policy.require_confirmation_for_high_impact:
            if confirmation_token is None:
                raise SafetyViolation(
                    f"High-impact action '{tool_name}' requires confirmation_token"
                )
            if (
                self.policy.expected_confirmation_token is not None
                and confirmation_token != self.policy.expected_confirmation_token
            ):
                raise SafetyViolation("Invalid confirmation token")
