from __future__ import annotations

from typing import Any, Dict, List


class ResponseGenerator:
    """Formats a grounded final response from memory and executed actions."""

    def generate(self, user_query: str, memory: Dict[str, Any], trace: List[Dict[str, Any]]) -> str:
        facts = memory.get("facts", {})
        issue_key = facts.get("issue_key")
        page_id = facts.get("page_id")
        updated_issue = facts.get("issue_updated")
        created_page = facts.get("kb_page_id")

        citations = []
        if issue_key:
            citations.append(f"Jira:{issue_key}")
        if page_id:
            citations.append(f"Confluence:{page_id}")
        if created_page:
            citations.append(f"Confluence:{created_page}")

        summary_lines = [
            "Summary:",
            f"- Query: {user_query}",
            f"- Actions executed: {len([t for t in trace if t.get('tool_name')])}",
        ]

        if updated_issue:
            summary_lines.append("- Ticket updates were applied.")
        if created_page:
            summary_lines.append("- KB content was created.")

        if citations:
            summary_lines.append("- Citations: " + ", ".join(citations))
        else:
            summary_lines.append("- Citations: none")

        if facts.get("uncertainty"):
            summary_lines.append("- Uncertainty: " + facts["uncertainty"])

        return "\n".join(summary_lines)
