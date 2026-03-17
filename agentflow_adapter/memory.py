from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class MemoryState:
    """Mutable memory shared across planner, executor and verifier."""

    facts: Dict[str, Any] = field(default_factory=dict)
    open_questions: List[str] = field(default_factory=list)
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    tool_observations: List[Dict[str, Any]] = field(default_factory=list)

    def set_fact(self, key: str, value: Any) -> None:
        self.facts[key] = value

    def record_action(self, action: Dict[str, Any]) -> None:
        self.action_history.append(action)

    def record_tool_observation(self, observation: Dict[str, Any]) -> None:
        self.tool_observations.append(observation)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "facts": self.facts,
            "open_questions": self.open_questions,
            "action_history": self.action_history,
            "tool_observations": self.tool_observations,
        }
