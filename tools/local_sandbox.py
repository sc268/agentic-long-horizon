from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

from .mcp_client import MCPClient


def _normalize_text(value: str) -> str:
    return value.lower().strip()


class LocalSandboxStore:
    """JSON-backed local Jira/Confluence sandbox used for safe rollout testing."""

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self._world = self._load()
        else:
            self._world = self._empty_world()
            self._save()

    def _empty_world(self) -> Dict[str, Any]:
        return {
            "jira": {
                "projects": [
                    {"key": "SUP", "name": "Support"},
                    {"key": "OPS", "name": "Operations"},
                ],
                "issues": [],
            },
            "confluence": {
                "spaces": [
                    {"key": "SUPPORT", "name": "Support Knowledge Base"},
                    {"key": "ENG", "name": "Engineering"},
                ],
                "pages": [],
            },
        }

    def _load(self) -> Dict[str, Any]:
        with self.db_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self) -> None:
        with self.db_path.open("w", encoding="utf-8") as f:
            json.dump(self._world, f, ensure_ascii=True, indent=2)

    def upsert_world(self, world: Dict[str, Any]) -> None:
        self._world = world
        self._save()

    def jira_search_issues(self, query: str, limit: int = 10) -> Dict[str, Any]:
        q = _normalize_text(query)
        issues = []
        for issue in self._world["jira"]["issues"]:
            haystack = " ".join(
                [
                    issue.get("summary", ""),
                    issue.get("description", ""),
                    " ".join(issue.get("labels", [])),
                ]
            )
            if q in _normalize_text(haystack) or issue.get("key", "").lower() in q:
                issues.append(issue)

        if not issues and self._world["jira"]["issues"]:
            random_issue = random.choice(self._world["jira"]["issues"])
            issues = [random_issue]

        return {"ok": True, "issues": issues[:limit]}

    def jira_get_issue(self, issue_key: str) -> Dict[str, Any]:
        for issue in self._world["jira"]["issues"]:
            if issue.get("key") == issue_key:
                return {"ok": True, "issue": issue}
        return {"ok": False, "error": f"Issue '{issue_key}' not found", "issue": {}}

    def jira_create_issue(
        self,
        project_key: str,
        summary: str,
        description: str,
        issue_type: str = "Task",
        priority: str = "Medium",
        fields: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        fields = fields or {}
        issue_key = self._next_issue_key(project_key)
        issue = {
            "key": issue_key,
            "project_key": project_key,
            "summary": summary,
            "description": description,
            "issue_type": issue_type,
            "priority": priority,
            "status": fields.get("status", "To Do"),
            "assignee": fields.get("assignee"),
            "labels": fields.get("labels", []),
            "linked_page_ids": fields.get("linked_page_ids", []),
            "comments": [],
        }
        self._world["jira"]["issues"].append(issue)
        self._save()
        return {"ok": True, "issue": issue}

    def jira_update_issue(self, issue_key: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        for issue in self._world["jira"]["issues"]:
            if issue.get("key") == issue_key:
                issue.update(fields)
                self._save()
                return {"ok": True, "issue": issue}

        return {"ok": False, "error": f"Issue '{issue_key}' not found", "issue": {}}

    def confluence_search_pages(self, query: str, limit: int = 10) -> Dict[str, Any]:
        q = _normalize_text(query)
        pages = []
        for page in self._world["confluence"]["pages"]:
            haystack = f"{page.get('title', '')} {page.get('body', '')}"
            if q in _normalize_text(haystack) or str(page.get("id")) in q:
                pages.append(page)

        return {"ok": True, "pages": pages[:limit]}

    def confluence_get_page(self, page_id: str) -> Dict[str, Any]:
        for page in self._world["confluence"]["pages"]:
            if str(page.get("id")) == str(page_id):
                return {"ok": True, "page": page}
        return {"ok": False, "error": f"Page '{page_id}' not found", "page": {}}

    def confluence_create_page(self, space_key: str, title: str, body: str) -> Dict[str, Any]:
        page_id = self._next_page_id()
        page = {
            "id": page_id,
            "space_key": space_key,
            "title": title,
            "body": body,
        }
        self._world["confluence"]["pages"].append(page)
        self._save()
        return {"ok": True, "page": page}

    def confluence_update_page(self, page_id: str, title: str | None = None, body: str | None = None) -> Dict[str, Any]:
        for page in self._world["confluence"]["pages"]:
            if str(page.get("id")) == str(page_id):
                if title is not None:
                    page["title"] = title
                if body is not None:
                    page["body"] = body
                self._save()
                return {"ok": True, "page": page}

        return {"ok": False, "error": f"Page '{page_id}' not found", "page": {}}

    def _next_issue_key(self, project_key: str) -> str:
        max_index = 0
        for issue in self._world["jira"]["issues"]:
            key = issue.get("key", "")
            if key.startswith(f"{project_key}-"):
                try:
                    idx = int(key.split("-")[-1])
                    max_index = max(max_index, idx)
                except ValueError:
                    continue
        return f"{project_key}-{max_index + 1}"

    def _next_page_id(self) -> str:
        ids: List[int] = []
        for page in self._world["confluence"]["pages"]:
            try:
                ids.append(int(page.get("id")))
            except (TypeError, ValueError):
                continue
        return str((max(ids) if ids else 1000) + 1)


def register_sandbox_tools(client: MCPClient, store: LocalSandboxStore) -> None:
    client.register_local_tool(
        "jira.search_issues",
        lambda args: store.jira_search_issues(query=args["query"], limit=args.get("limit", 10)),
    )
    client.register_local_tool(
        "jira.get_issue",
        lambda args: store.jira_get_issue(issue_key=args["issue_key"]),
    )
    client.register_local_tool(
        "jira.create_issue",
        lambda args: store.jira_create_issue(
            project_key=args["project_key"],
            summary=args["summary"],
            description=args["description"],
            issue_type=args.get("issue_type", "Task"),
            priority=args.get("priority", "Medium"),
            fields=args.get("fields", {}),
        ),
    )
    client.register_local_tool(
        "jira.update_issue",
        lambda args: store.jira_update_issue(
            issue_key=args["issue_key"],
            fields=args["fields"],
        ),
    )

    client.register_local_tool(
        "confluence.search_pages",
        lambda args: store.confluence_search_pages(query=args["query"], limit=args.get("limit", 10)),
    )
    client.register_local_tool(
        "confluence.get_page",
        lambda args: store.confluence_get_page(page_id=str(args["page_id"])),
    )
    client.register_local_tool(
        "confluence.create_page",
        lambda args: store.confluence_create_page(
            space_key=args["space_key"],
            title=args["title"],
            body=args["body"],
        ),
    )
    client.register_local_tool(
        "confluence.update_page",
        lambda args: store.confluence_update_page(
            page_id=str(args["page_id"]),
            title=args.get("title"),
            body=args.get("body"),
        ),
    )
