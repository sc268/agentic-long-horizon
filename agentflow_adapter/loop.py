from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable, Dict, Optional

from .generator import ResponseGenerator
from .memory import MemoryState
from .planner_engine import BasePlannerEngine, PlanningInput
from .verifier import Verifier


class AgentLoop:
    """Planner -> Executor -> Verifier loop with memory and trace logging."""

    def __init__(
        self,
        planner: BasePlannerEngine,
        verifier: Verifier,
        tool_registry: Dict[str, Callable[..., Dict[str, Any]]],
        generator: Optional[ResponseGenerator] = None,
        max_steps: int = 8,
    ) -> None:
        self.planner = planner
        self.verifier = verifier
        self.tool_registry = tool_registry
        self.generator = generator or ResponseGenerator()
        self.max_steps = max_steps

    def run(
        self,
        user_query: str,
        context_refs: Optional[Dict[str, Any]] = None,
        confirmation_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        context_refs = context_refs or {}
        memory = MemoryState(facts={"context_refs": context_refs})
        trace = []
        final_response = ""

        for step in range(self.max_steps):
            plan_input = PlanningInput(
                user_query=user_query,
                context_refs=context_refs,
                memory_state=memory,
                step=step,
                max_steps=self.max_steps,
            )
            action = self.planner.plan(plan_input)
            memory.record_action(action.to_dict())

            for k, v in action.memory_update.items():
                memory.set_fact(k, v)

            if action.final_response and not action.tool_name:
                final_response = action.final_response
                trace.append(
                    {
                        "step": step,
                        "subgoal": action.subgoal,
                        "tool_name": None,
                        "tool_args": {},
                        "tool_result": None,
                        "verifier": {"passed": True, "reasons": []},
                    }
                )
                break

            if not action.tool_name:
                final_response = "Planner returned no tool and no final response."
                break

            tool_fn = self.tool_registry.get(action.tool_name)
            if not tool_fn:
                tool_result = {"ok": False, "error": f"Unregistered tool: {action.tool_name}"}
            else:
                try:
                    tool_result = tool_fn(confirmation_token=confirmation_token, **action.tool_args)
                except TypeError:
                    tool_result = tool_fn(**action.tool_args)

            verifier_signal = self.verifier.verify(action.tool_name, action.tool_args, tool_result)
            observation = {
                "step": step,
                "subgoal": action.subgoal,
                "tool_name": action.tool_name,
                "tool_args": action.tool_args,
                "tool_result": tool_result,
                "verifier": asdict(verifier_signal),
            }
            trace.append(observation)
            memory.record_tool_observation(observation)
            self._update_memory_from_tool(action.tool_name, tool_result, memory)

        if not final_response:
            final_response = self.generator.generate(user_query=user_query, memory=memory.to_dict(), trace=trace)

        return {
            "ok": True,
            "final_response": final_response,
            "trace": trace,
            "memory": memory.to_dict(),
        }

    @staticmethod
    def _update_memory_from_tool(tool_name: str, tool_result: Dict[str, Any], memory: MemoryState) -> None:
        if not tool_result.get("ok"):
            return

        if tool_name == "jira.search_issues":
            issues = tool_result.get("issues", [])
            if issues:
                memory.set_fact("candidate_issue_key", issues[0].get("key"))
            memory.set_fact("search_count", len(issues))

        elif tool_name == "jira.get_issue":
            issue = tool_result.get("issue", {})
            memory.set_fact("issue_loaded", True)
            memory.set_fact("issue_key", issue.get("key"))
            memory.set_fact("linked_page_ids", issue.get("linked_page_ids", []))

        elif tool_name == "confluence.get_page":
            page = tool_result.get("page", {})
            memory.set_fact("page_loaded", True)
            memory.set_fact("page_id", page.get("id"))

        elif tool_name == "jira.update_issue":
            memory.set_fact("issue_updated", True)

        elif tool_name == "confluence.create_page":
            page = tool_result.get("page", {})
            memory.set_fact("kb_written", True)
            memory.set_fact("kb_page_id", page.get("id"))
