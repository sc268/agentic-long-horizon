from __future__ import annotations

from typing import Any, Dict, List


TOOL_ARG_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "jira.search_issues": {
        "required": ["query"],
        "types": {"query": str, "limit": int},
    },
    "jira.get_issue": {
        "required": ["issue_key"],
        "types": {"issue_key": str},
    },
    "jira.create_issue": {
        "required": ["project_key", "summary", "description"],
        "types": {
            "project_key": str,
            "summary": str,
            "description": str,
            "issue_type": str,
            "priority": str,
            "fields": dict,
        },
    },
    "jira.update_issue": {
        "required": ["issue_key", "fields"],
        "types": {"issue_key": str, "fields": dict},
    },
    "confluence.search_pages": {
        "required": ["query"],
        "types": {"query": str, "limit": int},
    },
    "confluence.get_page": {
        "required": ["page_id"],
        "types": {"page_id": (str, int)},
    },
    "confluence.create_page": {
        "required": ["space_key", "title", "body"],
        "types": {"space_key": str, "title": str, "body": str},
    },
    "confluence.update_page": {
        "required": ["page_id"],
        "types": {"page_id": (str, int), "title": str, "body": str},
    },
}


TOOL_RESULT_REQUIRED_FIELDS: Dict[str, List[str]] = {
    "jira.search_issues": ["ok", "issues"],
    "jira.get_issue": ["ok", "issue"],
    "jira.create_issue": ["ok", "issue"],
    "jira.update_issue": ["ok", "issue"],
    "confluence.search_pages": ["ok", "pages"],
    "confluence.get_page": ["ok", "page"],
    "confluence.create_page": ["ok", "page"],
    "confluence.update_page": ["ok", "page"],
}


HIGH_IMPACT_TOOLS = {
    "jira.create_issue",
    "jira.update_issue",
    "confluence.create_page",
    "confluence.update_page",
}


def validate_tool_args(tool_name: str, args: Dict[str, Any]) -> List[str]:
    schema = TOOL_ARG_SCHEMAS.get(tool_name)
    if not schema:
        return [f"Unknown tool schema: {tool_name}"]

    errors: List[str] = []
    for required in schema.get("required", []):
        if required not in args:
            errors.append(f"Missing required arg '{required}'")

    for key, value in args.items():
        expected_type = schema.get("types", {}).get(key)
        if expected_type and not isinstance(value, expected_type):
            type_name = (
                ",".join(t.__name__ for t in expected_type)
                if isinstance(expected_type, tuple)
                else expected_type.__name__
            )
            errors.append(f"Arg '{key}' must be {type_name}")

    return errors


def validate_tool_result(tool_name: str, result: Dict[str, Any]) -> List[str]:
    required_fields = TOOL_RESULT_REQUIRED_FIELDS.get(tool_name, ["ok"])
    errors: List[str] = []
    for field in required_fields:
        if field not in result:
            errors.append(f"Tool result missing '{field}'")
    return errors


def is_high_impact_tool(tool_name: str) -> bool:
    return tool_name in HIGH_IMPACT_TOOLS
