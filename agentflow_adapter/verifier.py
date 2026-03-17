from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from tools.schemas import validate_tool_result


@dataclass
class VerifierSignal:
    passed: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


class Verifier:
    """Hybrid verifier: deterministic schema/rule checks with optional hooks."""

    def verify(self, tool_name: str, tool_args: Dict[str, Any], tool_result: Dict[str, Any]) -> VerifierSignal:
        reasons: List[str] = []
        metrics: Dict[str, Any] = {}

        if not tool_result.get("ok", False):
            reasons.append(tool_result.get("error", "Tool execution failed"))

        result_errors = validate_tool_result(tool_name, tool_result)
        if result_errors:
            reasons.extend(result_errors)

        if tool_name == "jira.update_issue":
            desired_status = tool_args.get("fields", {}).get("status")
            observed_status = tool_result.get("issue", {}).get("status")
            if desired_status and observed_status and desired_status != observed_status:
                reasons.append(
                    f"Status mismatch: expected '{desired_status}', observed '{observed_status}'"
                )

        if tool_name == "confluence.create_page" and tool_result.get("ok"):
            if not tool_result.get("page", {}).get("id"):
                reasons.append("Confluence page id missing after create")

        metrics["rule_violations"] = len(reasons)
        return VerifierSignal(passed=not reasons, reasons=reasons, metrics=metrics)


def _safe_token(value: str) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def _summarize_metrics(memory: Dict[str, Any]) -> str:
    metrics_payload = memory.get("metrics")
    points: List[Dict[str, Any]] = []
    if isinstance(metrics_payload, dict):
        maybe_points = metrics_payload.get("points")
        if isinstance(maybe_points, list):
            points = [p for p in maybe_points if isinstance(p, dict)]
    if not points:
        return "no metrics queried"
    values: List[float] = []
    for point in points:
        value = point.get("value")
        if isinstance(value, (int, float)):
            values.append(float(value))
    if not values:
        return "metrics queried but no numeric values"
    latest = values[-1]
    avg = sum(values) / len(values)
    return f"latest={latest:.4f}, avg={avg:.4f}, samples={len(values)}"


def _summarize_logs(memory: Dict[str, Any]) -> List[str]:
    logs_payload = memory.get("logs")
    if not isinstance(logs_payload, list):
        return []
    messages: List[str] = []
    seen = set()
    for row in logs_payload:
        if not isinstance(row, dict):
            continue
        message = str(row.get("message", "")).strip()
        if not message or message in seen:
            continue
        seen.add(message)
        messages.append(message)
        if len(messages) >= 3:
            break
    return messages


def compute_completion_state(
    task: Dict[str, Any],
    execution: Dict[str, Any],
    memory: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute deterministic completion status for planner guidance on each step.

    This intentionally mirrors final success checks but returns planner-friendly
    missing tokens so the model can choose actions that reduce the missing set.
    """
    criteria = task.get("success_criteria", {})
    required_status = criteria.get("required_issue_status")
    required_labels_present = [str(v) for v in criteria.get("required_labels_present", [])]
    required_comment_tokens = [str(v) for v in criteria.get("required_comment_contains", [])]
    metrics_rules = criteria.get("metrics", [])

    status = str(execution.get("status", ""))
    labels = [str(v) for v in execution.get("labels", [])]
    comments = [str(v) for v in execution.get("comments", [])]
    evidence_tools = [str(v) for v in execution.get("evidence_tools", [])]
    mitigation_applied = bool(execution.get("mitigation_applied", False))
    published_status_update = bool(execution.get("published_status_update", False))

    joined_comments = " ".join(comments).lower()
    status_done = (status == str(required_status)) if required_status else True
    missing_label_values = [label for label in required_labels_present if label not in labels]

    missing_comment_values: List[str] = []
    for token in required_comment_tokens:
        if token.lower() not in joined_comments:
            missing_comment_values.append(token)

    has_evidence_comment = "evidence" in joined_comments
    metrics_ok = True
    for metric_rule in metrics_rules:
        threshold = float(metric_rule.get("threshold", 1.0))
        if metric_rule.get("condition") == "drops_below":
            current_value = 0.006 if mitigation_applied else 0.08
            if current_value >= threshold:
                metrics_ok = False
                break

    evidence_queries_ok = True
    if task.get("scenario_type") in {"deploy_regression", "feature_flag_regression", "comms_required"}:
        evidence_queries_ok = "query_metrics" in evidence_tools and "query_logs" in evidence_tools

    status_update_published_ok = True
    if task.get("scenario_type") == "comms_required" and task.get("permissions", {}).get("can_publish_status_update"):
        status_update_published_ok = published_status_update

    missing: List[str] = []
    if not status_done:
        target_status = str(required_status).strip() if required_status is not None else "done"
        missing.append(f"status:{target_status}")
    for label in missing_label_values:
        missing.append(f"label:{label}")
    if missing_comment_values:
        missing.append("comment_required")
    if not metrics_ok:
        missing.append("metrics_ok")
    if not evidence_queries_ok:
        missing.append("evidence_queries")
    if not status_update_published_ok:
        missing.append("publish_status_update")

    met = {
        "status_done": status_done,
        "has_evidence_comment": has_evidence_comment,
        "has_mitigated_label": "mitigated" in labels,
        "comment_required_ok": len(missing_comment_values) == 0,
        "metrics_ok": metrics_ok,
        "evidence_queries_ok": evidence_queries_ok,
        "status_update_published_ok": status_update_published_ok,
        "missing_label_values": missing_label_values,
        "missing_comment_values": missing_comment_values,
    }
    target = {
        "status": required_status,
        "required_labels_present": required_labels_present,
        "required_comment_contains": required_comment_tokens,
    }

    return {
        "target": target,
        "met": met,
        "missing": missing,
        "notes": {
            "last_metrics_summary": _summarize_metrics(memory),
            "last_log_patterns": _summarize_logs(memory),
        },
    }
