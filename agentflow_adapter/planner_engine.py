from __future__ import annotations

import json
import re
import ast
import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .memory import MemoryState
from .prompt_hygiene import sanitize_prompt_payload, unique_sorted


@dataclass
class PlanningInput:
    user_query: str
    context_refs: Dict[str, Any]
    memory_state: MemoryState
    step: int
    max_steps: int


@dataclass
class PlannerAction:
    subgoal: str
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = field(default_factory=dict)
    memory_update: Dict[str, Any] = field(default_factory=dict)
    final_response: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BasePlannerEngine:
    def plan(self, planning_input: PlanningInput) -> PlannerAction:
        raise NotImplementedError


_TOOL_ARG_REQUIREMENTS: Dict[str, List[str]] = {
    "get_issue": ["issue_key"],
    "search_jira": ["jql"],
    "comment": ["issue_key"],
    "transition": ["issue_key", "transition_id"],
    "assign": ["issue_key", "assignee"],
    "add_label": ["issue_key", "label"],
    "search_confluence": ["cql"],
    "get_confluence_page": ["page_id"],
    "query_metrics": ["service", "metric"],
    "query_logs": ["service", "query"],
    "toggle_feature_flag": ["flag_key", "enabled", "env"],
    "rollback_deploy": ["service", "env"],
    "draft_status_update": ["channel"],
    "publish_status_update": ["draft_id", "channel"],
}

_TOOL_ARG_JSON_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "get_issue": {
        "type": "object",
        "properties": {"issue_key": {"type": "string"}, "request_id": {"type": "string"}},
        "required": ["issue_key"],
        "additionalProperties": False,
    },
    "search_jira": {
        "type": "object",
        "properties": {"jql": {"type": "string"}, "request_id": {"type": "string"}},
        "required": ["jql"],
        "additionalProperties": False,
    },
    "comment": {
        "type": "object",
        "properties": {
            "issue_key": {"type": "string"},
            "body": {"type": "string", "maxLength": 160},
            "request_id": {"type": "string"},
        },
        "required": ["issue_key"],
        "additionalProperties": False,
    },
    "transition": {
        "type": "object",
        "properties": {
            "issue_key": {"type": "string"},
            "transition_id": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["issue_key", "transition_id"],
        "additionalProperties": False,
    },
    "assign": {
        "type": "object",
        "properties": {
            "issue_key": {"type": "string"},
            "assignee": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["issue_key", "assignee"],
        "additionalProperties": False,
    },
    "add_label": {
        "type": "object",
        "properties": {
            "issue_key": {"type": "string"},
            "label": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["issue_key", "label"],
        "additionalProperties": False,
    },
    "search_confluence": {
        "type": "object",
        "properties": {"cql": {"type": "string"}, "request_id": {"type": "string"}},
        "required": ["cql"],
        "additionalProperties": False,
    },
    "get_confluence_page": {
        "type": "object",
        "properties": {"page_id": {"type": "string"}, "request_id": {"type": "string"}},
        "required": ["page_id"],
        "additionalProperties": False,
    },
    "query_metrics": {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "metric": {"type": "string"},
            "start_time": {"type": "string"},
            "end_time": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["service", "metric"],
        "additionalProperties": False,
    },
    "query_logs": {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "query": {"type": "string"},
            "start_time": {"type": "string"},
            "end_time": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["service", "query"],
        "additionalProperties": False,
    },
    "toggle_feature_flag": {
        "type": "object",
        "properties": {
            "flag_key": {"type": "string"},
            "enabled": {"type": "boolean"},
            "env": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["flag_key", "enabled", "env"],
        "additionalProperties": False,
    },
    "rollback_deploy": {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "env": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["service", "env"],
        "additionalProperties": False,
    },
    "draft_status_update": {
        "type": "object",
        "properties": {
            "channel": {"type": "string"},
            "content": {"type": "string", "maxLength": 200},
            "request_id": {"type": "string"},
        },
        "required": ["channel"],
        "additionalProperties": False,
    },
    "publish_status_update": {
        "type": "object",
        "properties": {
            "draft_id": {"type": "string"},
            "channel": {"type": "string"},
            "request_id": {"type": "string"},
        },
        "required": ["draft_id", "channel"],
        "additionalProperties": False,
    },
}

_HIGH_IMPACT_TOOLS = {
    "toggle_feature_flag",
    "rollback_deploy",
    "publish_status_update",
}

_WRITE_LOW_TOOLS = {
    "comment",
    "transition",
    "assign",
    "add_label",
    "draft_status_update",
}

_ACTION_TYPE_ALIASES: Dict[str, str] = {
    "final_response": "final",
    "final_answer": "final",
    "finish": "final",
    "done": "final",
}

_TOOL_ARG_ALIASES: Dict[str, str] = {
    "issueKey": "issue_key",
    "pageId": "page_id",
    "jqlQuery": "jql",
}

_SYSTEM_PROMPT = (
    "You are a Jira issue-solving planner. "
    "Return exactly one JSON object for the next action. "
    "Allowed action_type values: tool_call, ask_user, final. "
    "If tool_call, include tool_name and tool_args with all required fields. "
    "Do not use tools outside available_tools. "
    "Use completion.missing to decide the next step and reduce missing items each turn. "
    "Do not repeat identical tool calls with identical args when completion.missing is unchanged. "
    "If stagnation_steps >= 2, choose an action that updates Jira state "
    "(comment/add_label/transition/assign) unless evidence/metrics are still missing. "
    "If only closure items remain (status:<target>, comment_required, label:<name>), "
    "perform closure actions next instead of more investigation. "
    "When drafting comment body, include headers: Evidence:, Mitigation:, Verification:."
)


class HFPlannerEngine:
    """HF planner with constrained JSON decoding and schema validation."""

    def __init__(
        self,
        base_model: str,
        adapter_path: Optional[str] = None,
        header_model_path: Optional[str] = None,
        header_adapter_path: Optional[str] = None,
        args_model_path: Optional[str] = None,
        args_adapter_path: Optional[str] = None,
        lora_scale: float = 1.0,
        header_lora_scale: Optional[float] = None,
        args_lora_scale: Optional[float] = None,
        seed: int = 42,
        do_sample: bool = False,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_new_tokens: int = 96,
        local_files_only: bool = True,
        constrained_decode_enabled: bool = True,
    ) -> None:
        import torch

        self.base_model = base_model
        self.adapter_path = adapter_path
        self.header_model_path = str(header_model_path or base_model)
        self.args_model_path = str(args_model_path or self.header_model_path)
        self.header_adapter_path = header_adapter_path if header_adapter_path is not None else adapter_path
        self.args_adapter_path = args_adapter_path if args_adapter_path is not None else self.header_adapter_path
        self.lora_scale = float(lora_scale)
        self.header_lora_scale = (
            float(header_lora_scale) if header_lora_scale is not None else float(self.lora_scale)
        )
        self.args_lora_scale = (
            float(args_lora_scale) if args_lora_scale is not None else float(self.lora_scale)
        )
        self.seed = seed
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.local_files_only = local_files_only
        self.constrained_decode_enabled = bool(constrained_decode_enabled)
        self._lmfe_available = False
        self._prefix_fn_cache: Dict[str, Any] = {}
        self._last_prompt_hygiene_removed_keys: List[str] = []

        self._torch = torch
        torch.manual_seed(seed)

        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )

            self._JsonSchemaParser = JsonSchemaParser
            self._build_prefix_fn = build_transformers_prefix_allowed_tokens_fn
            self._lmfe_available = True
        except Exception:
            self._JsonSchemaParser = None
            self._build_prefix_fn = None

        self.device = "cpu"
        for _ in range(6):
            try:
                if torch.cuda.is_available() and int(torch.cuda.device_count()) > 0:
                    probe = torch.tensor([0.0], device="cuda")
                    _ = float(probe.item())
                    self.device = "cuda"
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        from transformers import AutoModelForCausalLM, AutoTokenizer

        stage_cache: Dict[Tuple[str, str, float], Tuple[Any, Any]] = {}

        def _load_stage_model(
            model_path: str,
            adapter: Optional[str],
            scale: float,
        ) -> Tuple[Any, Any]:
            cache_key = (str(model_path), str(adapter or ""), float(scale))
            cached = stage_cache.get(cache_key)
            if cached is not None:
                return cached

            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=local_files_only,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                local_files_only=local_files_only,
                low_cpu_mem_usage=True,
            )

            if adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
                self._apply_lora_scale(model=model, scale=scale)

            model = model.to(self.device)
            model.eval()
            stage_cache[cache_key] = (tokenizer, model)
            return tokenizer, model

        self._header_tokenizer, self._header_model = _load_stage_model(
            model_path=self.header_model_path,
            adapter=self.header_adapter_path,
            scale=self.header_lora_scale,
        )
        self._args_tokenizer, self._args_model = _load_stage_model(
            model_path=self.args_model_path,
            adapter=self.args_adapter_path,
            scale=self.args_lora_scale,
        )

        # Backward-compatible aliases used by utilities that assume a single model/tokenizer.
        self.tokenizer = self._header_tokenizer
        self.model = self._header_model

    @staticmethod
    def _apply_lora_scale(model: Any, scale: float) -> None:
        if abs(float(scale) - 1.0) <= 1e-9:
            return
        for module in model.modules():
            scaling = getattr(module, "scaling", None)
            # Only mutate PEFT LoRA scaling maps. Some backbone modules expose a
            # numeric "scaling" attribute that is unrelated to adapters.
            if isinstance(scaling, dict) and hasattr(module, "lora_A"):
                for key, value in list(scaling.items()):
                    try:
                        scaling[key] = float(value) * float(scale)
                    except Exception:
                        continue

    def _resolve_stage_components(self, model_stage: str) -> Tuple[Any, Any, str]:
        if model_stage == "args":
            return self._args_model, self._args_tokenizer, "args"
        return self._header_model, self._header_tokenizer, "header"

    def plan_action(
        self,
        user_message: str,
        memory: Dict[str, Any],
        available_tools: List[str],
        step_index: int,
        max_steps: int,
        task_id: Optional[str] = None,
        last_observation: Optional[Dict[str, Any]] = None,
        repair_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        common_payload: Dict[str, Any] = {
            "task_id": task_id or "task-unknown",
            "user_message": user_message,
            "memory": memory,
            "completion": memory.get("completion", {}),
            "completion_missing": memory.get("completion", {}).get("missing", []),
            "completion_met": memory.get("completion", {}).get("met", {}),
            "available_tools": available_tools,
            "recent_actions": memory.get("recent_actions", [])[-3:],
            "loop_hint": memory.get("loop_hint", ""),
            "stagnation_steps": int(memory.get("stagnation_steps", 0) or 0),
            "last_observation": last_observation or {},
            "instruction": (
                "Return ONLY the JSON action object. "
                "Pick the next action that reduces completion_missing. "
                "Do not repeat identical tool calls when completion_missing is unchanged."
            ),
            "step_index": step_index,
            "max_steps": max_steps,
        }
        if repair_feedback:
            common_payload["repair_feedback"] = repair_feedback

        header_payload = dict(common_payload)
        header_payload["stage"] = "header"
        header_payload["header_schema_hint"] = {
            "action_type": "tool_call|ask_user|final",
            "tool_name": "<required when action_type=tool_call>",
            "question": "<required when action_type=ask_user>",
            "final_answer": "<required when action_type=final>",
        }

        raw_header, header_meta = self._generate_raw_output(
            payload=header_payload,
            json_schema=self._header_schema(available_tools),
            schema_name="action_header",
            invalid_stage="header",
            model_stage="header",
        )
        planner_meta: Dict[str, Any] = {
            "constrained_decode_enabled": bool(header_meta.get("constrained_decode_enabled", False)),
            "schema_name": str(header_meta.get("schema_name", "action_header")),
            "stages": [header_meta],
            "generated_tokens_header": int(header_meta.get("generated_tokens", 0) or 0),
            "generated_tokens_args": 0,
        }
        header = self._extract_first_json_object(raw_header)
        if header is None:
            parse_error_kind = self._infer_parse_error_kind(raw_header, header_meta)
            invalid_stage = "header"
            if parse_error_kind == "truncated_max_new_tokens":
                retry_tokens = min(64, max(int(header_meta.get("gen_max_new_tokens", 24) or 24) * 2, 32))
                raw_header_retry, header_retry_meta = self._generate_raw_output(
                    payload=header_payload,
                    json_schema=self._header_schema(available_tools),
                    schema_name="repair_header",
                    max_new_tokens_override=retry_tokens,
                    invalid_stage="repair_header",
                    model_stage="header",
                )
                planner_meta["stages"].append(header_retry_meta)
                planner_meta["generated_tokens_header"] = int(header_retry_meta.get("generated_tokens", 0) or 0)
                header_retry = self._extract_first_json_object(raw_header_retry)
                if isinstance(header_retry, dict):
                    raw_header = raw_header_retry
                    header_meta = header_retry_meta
                    header = header_retry
                else:
                    parse_error_kind = self._infer_parse_error_kind(raw_header_retry, header_retry_meta)
                    invalid_stage = "repair_header"
                    raw_header = raw_header_retry
                    header_meta = header_retry_meta
            if header is None:
                planner_meta["constrained_decode_enabled"] = bool(
                    any(bool(stage.get("constrained_decode_enabled", False)) for stage in planner_meta.get("stages", []))
                )
                planner_meta["schema_name"] = "+".join(
                    str(stage.get("schema_name", "")) for stage in planner_meta.get("stages", []) if stage.get("schema_name")
                ) or "action_header"
                planner_meta["generated_tokens_header"] = int(header_meta.get("generated_tokens", 0) or 0)
                planner_meta["gen_max_new_tokens"] = int(header_meta.get("gen_max_new_tokens", 0) or 0)
                planner_meta["gen_num_new_tokens"] = int(header_meta.get("gen_num_new_tokens", 0) or 0)
                planner_meta["gen_ended_with_eos"] = bool(header_meta.get("gen_ended_with_eos", False))
                planner_meta["gen_text_tail"] = str(header_meta.get("gen_text_tail", ""))
                planner_meta["parse_error_kind"] = parse_error_kind
                planner_meta["invalid_stage"] = invalid_stage
                return {
                    "ok": False,
                    "parse_success": False,
                    "action_schema_valid": False,
                    "tool_args_schema_valid": False,
                    "error_type": "planner_parse_error",
                    "error_message": "Could not parse action header JSON",
                    "raw_output": raw_header,
                    "planner_meta": planner_meta,
                    "invalid_stage": invalid_stage,
                    "parse_error_kind": parse_error_kind,
                    "gen_max_new_tokens": int(header_meta.get("gen_max_new_tokens", 0) or 0),
                    "gen_num_new_tokens": int(header_meta.get("gen_num_new_tokens", 0) or 0),
                    "gen_ended_with_eos": bool(header_meta.get("gen_ended_with_eos", False)),
                    "gen_text_tail": str(header_meta.get("gen_text_tail", "")),
                }
        canonical_header, canonical_header_error = self._canonicalize_action(header, stage="header")
        if canonical_header_error:
            return {
                "ok": False,
                "parse_success": True,
                "action_schema_valid": False,
                "tool_args_schema_valid": False,
                "error_type": canonical_header_error[0],
                "error_message": canonical_header_error[1],
                "raw_output": raw_header,
                "parsed_action": header,
                "planner_meta": planner_meta,
            }

        parsed_header, header_error = self._validate_header_action(canonical_header, available_tools)
        if header_error:
            return {
                "ok": False,
                "parse_success": True,
                "action_schema_valid": False,
                "tool_args_schema_valid": False,
                "error_type": header_error[0],
                "error_message": header_error[1],
                "raw_output": raw_header,
                "parsed_action": canonical_header,
                "planner_meta": planner_meta,
            }

        if parsed_header["action_type"] == "ask_user":
            action = {
                "action_type": "ask_user",
                "question": parsed_header["question"],
                "risk": "WRITE_HIGH",
                "requires_confirmation": True,
            }
            return {
                "ok": True,
                "parse_success": True,
                "action_schema_valid": True,
                "tool_args_schema_valid": True,
                "action": action,
                "raw_output": raw_header,
                "planner_meta": planner_meta,
            }

        if parsed_header["action_type"] == "final":
            action = {
                "action_type": "final",
                "final_answer": parsed_header["final_answer"],
            }
            return {
                "ok": True,
                "parse_success": True,
                "action_schema_valid": True,
                "tool_args_schema_valid": True,
                "action": action,
                "raw_output": raw_header,
                "planner_meta": planner_meta,
            }

        tool_name = parsed_header["tool_name"]
        parsed_tool_args: Dict[str, Any]
        raw_args = raw_header
        args_meta: Dict[str, Any]

        if isinstance(canonical_header.get("tool_args"), dict):
            canonical_args, canonical_args_error = self._canonicalize_action(
                canonical_header,
                stage="tool_args",
                selected_tool=tool_name,
            )
            if canonical_args_error:
                return {
                    "ok": False,
                    "parse_success": True,
                    "action_schema_valid": True,
                    "tool_args_schema_valid": False,
                    "error_type": canonical_args_error[0],
                    "error_message": canonical_args_error[1],
                    "raw_output": raw_header,
                    "parsed_action": canonical_header,
                    "planner_meta": planner_meta,
                }
            parsed_tool_args = canonical_args["tool_args"]
            args_meta = {
                "schema_name": f"tool_args:{tool_name}:inline_header",
                "constrained_decode_enabled": bool(header_meta.get("constrained_decode_enabled", False)),
                "source": "inline_header",
            }
        else:
            args_payload = dict(common_payload)
            args_payload["stage"] = "tool_args"
            args_payload["selected_tool"] = tool_name
            args_payload["required_keys"] = _TOOL_ARG_REQUIREMENTS.get(tool_name, [])
            args_payload["instruction"] = (
                f"Return ONLY a JSON object for tool_args for tool '{tool_name}'. "
                "No prose, no markdown."
            )
            if tool_name == "transition":
                issue = memory.get("issue", {})
                args_payload["available_transitions"] = issue.get("available_transitions", [])
                args_payload["instruction"] += " Select transition_id from available_transitions IDs only."
            if tool_name == "comment":
                args_payload["comment_template"] = (
                    "Evidence:\n- <facts>\n\nMitigation:\n- <actions>\n\nVerification:\n- <checks>"
                )

            raw_args, args_meta = self._generate_raw_output(
                payload=args_payload,
                json_schema=self._tool_args_schema_for(tool_name=tool_name, memory=memory),
                schema_name=f"tool_args:{tool_name}",
                invalid_stage="tool_args",
                model_stage="args",
            )
            parsed_tool_args_obj = self._extract_first_json_object(raw_args)
            if parsed_tool_args_obj is None:
                parse_error_kind = self._infer_parse_error_kind(raw_args, args_meta)
                invalid_stage = "tool_args"
                if parse_error_kind == "truncated_max_new_tokens":
                    retry_tokens = min(256, max(int(args_meta.get("gen_max_new_tokens", 96) or 96) * 2, 128))
                    raw_args_retry, args_retry_meta = self._generate_raw_output(
                        payload=args_payload,
                        json_schema=self._tool_args_schema_for(tool_name=tool_name, memory=memory),
                        schema_name=f"repair_tool_args:{tool_name}",
                        max_new_tokens_override=retry_tokens,
                        invalid_stage="repair_tool_args",
                        model_stage="args",
                    )
                    planner_meta["stages"].append(args_retry_meta)
                    parsed_retry = self._extract_first_json_object(raw_args_retry)
                    if isinstance(parsed_retry, dict):
                        raw_args = raw_args_retry
                        args_meta = args_retry_meta
                        parsed_tool_args_obj = parsed_retry
                    else:
                        raw_args = raw_args_retry
                        args_meta = args_retry_meta
                        parse_error_kind = self._infer_parse_error_kind(raw_args_retry, args_retry_meta)
                        invalid_stage = "repair_tool_args"
                if parsed_tool_args_obj is None:
                    planner_meta["stages"].append(args_meta)
                    planner_meta["constrained_decode_enabled"] = bool(
                        header_meta.get("constrained_decode_enabled", False)
                        and args_meta.get("constrained_decode_enabled", False)
                    )
                    planner_meta["schema_name"] = f"{header_meta.get('schema_name', 'action_header')}+{args_meta.get('schema_name', '')}"
                    planner_meta["parse_error_kind"] = parse_error_kind
                    planner_meta["invalid_stage"] = invalid_stage
                    planner_meta["gen_max_new_tokens"] = int(args_meta.get("gen_max_new_tokens", 0) or 0)
                    planner_meta["gen_num_new_tokens"] = int(args_meta.get("gen_num_new_tokens", 0) or 0)
                    planner_meta["gen_ended_with_eos"] = bool(args_meta.get("gen_ended_with_eos", False))
                    planner_meta["gen_text_tail"] = str(args_meta.get("gen_text_tail", ""))
                    return {
                        "ok": False,
                        "parse_success": False,
                        "action_schema_valid": True,
                        "tool_args_schema_valid": False,
                        "error_type": "planner_parse_error",
                        "error_message": f"Could not parse tool_args JSON for tool '{tool_name}'",
                        "raw_output": raw_args,
                        "parsed_action": parsed_header,
                        "planner_meta": planner_meta,
                        "invalid_stage": invalid_stage,
                        "parse_error_kind": parse_error_kind,
                        "gen_max_new_tokens": int(args_meta.get("gen_max_new_tokens", 0) or 0),
                        "gen_num_new_tokens": int(args_meta.get("gen_num_new_tokens", 0) or 0),
                        "gen_ended_with_eos": bool(args_meta.get("gen_ended_with_eos", False)),
                        "gen_text_tail": str(args_meta.get("gen_text_tail", "")),
                    }
            canonical_args, canonical_args_error = self._canonicalize_action(
                parsed_tool_args_obj,
                stage="tool_args",
                selected_tool=tool_name,
            )
            if canonical_args_error:
                planner_meta["stages"].append(args_meta)
                planner_meta["constrained_decode_enabled"] = bool(
                    header_meta.get("constrained_decode_enabled", False)
                    and args_meta.get("constrained_decode_enabled", False)
                )
                planner_meta["schema_name"] = f"{header_meta.get('schema_name', 'action_header')}+{args_meta.get('schema_name', '')}"
                return {
                    "ok": False,
                    "parse_success": True,
                    "action_schema_valid": True,
                    "tool_args_schema_valid": False,
                    "error_type": canonical_args_error[0],
                    "error_message": canonical_args_error[1],
                    "raw_output": raw_args,
                    "parsed_action": {"action_type": "tool_call", "tool_name": tool_name, "tool_args": parsed_tool_args_obj},
                    "planner_meta": planner_meta,
                }
            parsed_tool_args = canonical_args["tool_args"]

        planner_meta["stages"].append(args_meta)
        planner_meta["constrained_decode_enabled"] = bool(
            header_meta.get("constrained_decode_enabled", False)
            and args_meta.get("constrained_decode_enabled", False)
        )
        planner_meta["schema_name"] = f"{header_meta.get('schema_name', 'action_header')}+{args_meta.get('schema_name', '')}"
        planner_meta["generated_tokens_args"] = int(args_meta.get("generated_tokens", 0) or 0)

        candidate_action = {
            "action_type": "tool_call",
            "tool_name": tool_name,
            "tool_args": parsed_tool_args,
            "risk": "WRITE_HIGH" if tool_name in _HIGH_IMPACT_TOOLS else ("WRITE_LOW" if tool_name in _WRITE_LOW_TOOLS else "READ"),
            "expected_observation": f"{tool_name} result",
            "memory_updates": [],
        }
        normalized, error = self._normalize_and_validate_action(
            candidate_action,
            available_tools,
            strict_required_args=False,
        )
        if error:
            error_type = error[0]
            return {
                "ok": False,
                "parse_success": True,
                "action_schema_valid": error_type not in {"action_schema_fail", "invalid_tool"},
                "tool_args_schema_valid": error_type not in {"tool_args_schema_fail"},
                "error_type": error_type,
                "error_message": error[1],
                "raw_output": raw_args,
                "parsed_action": candidate_action,
                "planner_meta": planner_meta,
            }

        missing_required = [
            field
            for field in _TOOL_ARG_REQUIREMENTS.get(tool_name, [])
            if field not in normalized.get("tool_args", {})
        ]
        tool_args_schema_valid = len(missing_required) == 0
        result: Dict[str, Any] = {
            "ok": True,
            "parse_success": True,
            "action_schema_valid": True,
            "tool_args_schema_valid": tool_args_schema_valid,
            "action": normalized,
            "raw_output": raw_args,
            "raw_header": raw_header,
            "planner_meta": planner_meta,
        }
        if missing_required:
            result["missing_required_args"] = missing_required
        return result

    def choose_candidate(
        self,
        user_message: str,
        memory: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        step_index: int,
        max_steps: int,
        task_id: Optional[str] = None,
        last_observation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not candidates:
            return {
                "ok": False,
                "error_type": "choice_mode_no_candidates",
                "error_message": "No loop-breaker candidates provided",
                "planner_meta": {
                    "schema_name": "loop_breaker_choice",
                    "constrained_decode_enabled": False,
                },
            }
        if len(candidates) == 1:
            return {
                "ok": True,
                "choice": 0,
                "planner_meta": {
                    "schema_name": "loop_breaker_choice",
                    "constrained_decode_enabled": False,
                    "choice_parse_kind": "singleton_autoexec",
                    "choice_fallback_used": False,
                    "candidate_count": 1,
                },
            }
        max_choice = len(candidates) - 1
        payload = {
            "stage": "choice_mode",
            "task_id": task_id or "task-unknown",
            "user_message": user_message,
            "completion_missing": memory.get("completion", {}).get("missing", []),
            "stagnation_steps": int(memory.get("stagnation_steps", 0) or 0),
            "last_observation": last_observation or {},
            "candidates": [
                {
                    "index": idx,
                    "action": candidate,
                }
                for idx, candidate in enumerate(candidates)
            ],
            "instruction": (
                "You are in loop-breaker mode. Return ONLY JSON object: "
                '{"choice": <integer index>} selecting the best candidate '
                "that reduces completion_missing."
            ),
            "step_index": step_index,
            "max_steps": max_steps,
        }
        schema = {
            "type": "object",
            "properties": {
                "choice": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": max_choice,
                }
            },
            "required": ["choice"],
            "additionalProperties": False,
        }
        raw_choice, choice_meta = self._generate_raw_output(
            payload=payload,
            json_schema=schema,
            schema_name="loop_breaker_choice",
            model_stage="header",
        )
        parsed_choice = self._extract_first_json_object(raw_choice)
        choice, parse_kind = self._parse_choice_value(
            raw_choice=raw_choice,
            parsed_choice=parsed_choice,
        )
        planner_meta = {
            "schema_name": "loop_breaker_choice",
            "constrained_decode_enabled": bool(choice_meta.get("constrained_decode_enabled", False)),
            "stages": [choice_meta],
            "generated_tokens_choice": int(choice_meta.get("generated_tokens", 0) or 0),
            "choice_parse_kind": parse_kind,
            "candidate_count": len(candidates),
        }
        if choice is None:
            planner_meta["choice_fallback_used"] = True
            planner_meta["choice_fallback_reason"] = "choice_unparsed"
            planner_meta["choice_fallback_index"] = 0
            choice = 0
        elif choice < 0 or choice > max_choice:
            planner_meta["choice_fallback_used"] = True
            planner_meta["choice_fallback_reason"] = "choice_out_of_range"
            planner_meta["choice_original"] = choice
            choice = max(0, min(choice, max_choice))
            planner_meta["choice_fallback_index"] = choice
        else:
            planner_meta["choice_fallback_used"] = False
        return {
            "ok": True,
            "choice": choice,
            "raw_output": raw_choice,
            "parsed_choice": parsed_choice,
            "planner_meta": planner_meta,
        }

    def _render_prompt(self, payload: Dict[str, Any], tokenizer: Optional[Any] = None) -> str:
        tokenizer = tokenizer or self.tokenizer
        sanitized_payload, removed_keys = sanitize_prompt_payload(payload)
        self._last_prompt_hygiene_removed_keys = unique_sorted(removed_keys)
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(sanitized_payload, sort_keys=True, ensure_ascii=True)},
            ]
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_obj = {"system": _SYSTEM_PROMPT, "request": sanitized_payload}
        return json.dumps(prompt_obj, sort_keys=True, ensure_ascii=True)

    def _generate_raw_output(
        self,
        payload: Dict[str, Any],
        json_schema: Optional[Dict[str, Any]] = None,
        schema_name: str = "",
        max_new_tokens_override: Optional[int] = None,
        invalid_stage: Optional[str] = None,
        model_stage: str = "header",
    ) -> Tuple[str, Dict[str, Any]]:
        model, tokenizer, resolved_model_stage = self._resolve_stage_components(model_stage)
        prompt_text = self._render_prompt(payload, tokenizer=tokenizer)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(self.device)
        gen_kwargs, meta = self._build_generation_kwargs(
            json_schema=json_schema,
            schema_name=schema_name,
            max_new_tokens_override=max_new_tokens_override,
            tokenizer=tokenizer,
            model_stage=resolved_model_stage,
        )
        meta["prompt_hygiene_removed_keys"] = list(self._last_prompt_hygiene_removed_keys)
        meta["prompt_hygiene_removed_count"] = len(self._last_prompt_hygiene_removed_keys)
        meta["gen_max_new_tokens"] = int(gen_kwargs.get("max_new_tokens", 0) or 0)
        meta["invalid_stage"] = str(invalid_stage or schema_name or "unknown")
        meta["model_stage"] = resolved_model_stage
        try:
            with self._torch.no_grad():
                generation_output = model.generate(
                    **inputs,
                    return_dict_in_generate=True,
                    output_scores=False,
                    **gen_kwargs,
                )
        except Exception as exc:
            meta["generation_exception"] = str(exc)
            meta["generated_tokens"] = 0
            meta["gen_num_new_tokens"] = 0
            meta["gen_ended_with_eos"] = False
            meta["truncated_output"] = False
            meta["gen_text_tail"] = ""
            return "", meta

        sequence = generation_output.sequences[0]
        prompt_len = inputs["input_ids"].shape[1]
        generated = sequence[prompt_len:]
        generated_tokens = int(generated.shape[0])
        eos_token_id = tokenizer.eos_token_id
        ended_with_eos = bool(
            generated_tokens > 0
            and eos_token_id is not None
            and int(generated[-1].item()) == int(eos_token_id)
        )
        truncated = bool(
            generated_tokens >= int(gen_kwargs.get("max_new_tokens", 0) or 0)
            and not ended_with_eos
        )
        decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
        meta["generated_tokens"] = generated_tokens
        meta["gen_num_new_tokens"] = generated_tokens
        meta["gen_ended_with_eos"] = ended_with_eos
        meta["truncated_output"] = truncated
        meta["gen_text_tail"] = decoded[-80:]
        return decoded, meta

    def _build_generation_kwargs(
        self,
        json_schema: Optional[Dict[str, Any]],
        schema_name: str,
        max_new_tokens_override: Optional[int] = None,
        tokenizer: Optional[Any] = None,
        model_stage: str = "header",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        tokenizer = tokenizer or self.tokenizer
        resolved_max_new_tokens = (
            int(max_new_tokens_override)
            if isinstance(max_new_tokens_override, int) and max_new_tokens_override > 0
            else self._max_new_tokens_for_schema(schema_name)
        )
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": resolved_max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p
        if schema_name == "loop_breaker_choice":
            gen_kwargs["do_sample"] = False
            gen_kwargs.pop("temperature", None)
            gen_kwargs.pop("top_p", None)
        meta: Dict[str, Any] = {
            "schema_name": schema_name,
            "model_stage": model_stage,
            "lmfe_available": bool(self._lmfe_available),
            "constrained_decode_enabled": False,
            "constrained_decode_requested": bool(json_schema and self.constrained_decode_enabled),
        }
        if model_stage == "args":
            meta["model_base"] = self.args_model_path
            meta["model_adapter"] = self.args_adapter_path or ""
            meta["lora_scale"] = float(self.args_lora_scale)
        else:
            meta["model_base"] = self.header_model_path
            meta["model_adapter"] = self.header_adapter_path or ""
            meta["lora_scale"] = float(self.header_lora_scale)
        if json_schema and self._lmfe_available and self.constrained_decode_enabled:
            try:
                schema_key = json.dumps(json_schema, sort_keys=True, ensure_ascii=True)
                tokenizer_key = str(getattr(tokenizer, "name_or_path", "")) or f"tok@{id(tokenizer)}"
                cache_key = f"{model_stage}:{tokenizer_key}:{schema_name}:{schema_key}"
                prefix_fn = self._prefix_fn_cache.get(cache_key)
                cache_hit = prefix_fn is not None
                if prefix_fn is None:
                    parser = self._JsonSchemaParser(json_schema)
                    prefix_fn = self._build_prefix_fn(tokenizer, parser)
                    self._prefix_fn_cache[cache_key] = prefix_fn
                gen_kwargs["prefix_allowed_tokens_fn"] = prefix_fn
                meta["constrained_decode_enabled"] = True
                meta["constraint_cache_hit"] = cache_hit
            except Exception as exc:
                meta["constraint_error"] = str(exc)
        return gen_kwargs, meta

    def _max_new_tokens_for_schema(self, schema_name: str) -> int:
        if schema_name == "action_header":
            return max(8, min(self.max_new_tokens, 24))
        if schema_name == "loop_breaker_choice":
            return max(4, min(self.max_new_tokens, 12))
        if schema_name.startswith("tool_args:comment") or schema_name.startswith("tool_args:draft_status_update"):
            return max(24, min(self.max_new_tokens, 160))
        if schema_name.startswith("tool_args:"):
            return max(16, min(self.max_new_tokens, 96))
        return self.max_new_tokens

    @staticmethod
    def _parse_choice_value(
        raw_choice: str,
        parsed_choice: Optional[Dict[str, Any]],
    ) -> Tuple[Optional[int], str]:
        if isinstance(parsed_choice, dict):
            choice_raw = parsed_choice.get("choice")
            try:
                return int(choice_raw), "json"
            except (TypeError, ValueError):
                pass

        text = str(raw_choice or "").strip()
        if not text:
            return None, "empty"

        if text.isdigit():
            return int(text), "bare_digit"

        if len(text) == 1 and text.upper() in "ABCD":
            return ord(text.upper()) - ord("A"), "letter"

        match_choice_digit = re.search(r"(?:choice|option)\s*[:=]?\s*([0-9]+)\b", text, flags=re.I)
        if match_choice_digit:
            return int(match_choice_digit.group(1)), "choice_digit"

        match_choice_letter = re.search(r"(?:choice|option)\s*[:=]?\s*([A-Da-d])\b", text, flags=re.I)
        if match_choice_letter:
            return ord(match_choice_letter.group(1).upper()) - ord("A"), "choice_letter"

        match_any_digit = re.search(r"\b([0-9]+)\b", text)
        if match_any_digit:
            return int(match_any_digit.group(1)), "embedded_digit"

        return None, "unparsed"

    @staticmethod
    def _infer_parse_error_kind(raw_text: str, meta: Dict[str, Any]) -> str:
        if isinstance(meta.get("generation_exception"), str) and meta.get("generation_exception"):
            return "generation_exception"
        if bool(meta.get("truncated_output", False)):
            return "truncated_max_new_tokens"
        text = str(raw_text or "").strip()
        if not text:
            return "no_json_found"
        if "{" not in text:
            return "no_json_found"
        return "json_decode_error"

    @staticmethod
    def _canonicalize_action(
        payload: Any,
        stage: str,
        selected_tool: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[str, str]]]:
        if not isinstance(payload, dict):
            return None, ("action_schema_fail", "Planner output must be a JSON object")

        if stage == "header":
            action_type_raw = payload.get("action_type")
            if not isinstance(action_type_raw, str):
                if isinstance(payload.get("tool_name"), str):
                    action_type_raw = "tool_call"
                elif isinstance(payload.get("question"), str):
                    action_type_raw = "ask_user"
                elif isinstance(payload.get("final_answer"), str) or isinstance(payload.get("final_response"), str):
                    action_type_raw = "final"
                else:
                    return None, ("action_schema_fail", "header output missing action_type")

            action_type = action_type_raw.strip().lower()
            action_type = _ACTION_TYPE_ALIASES.get(action_type, action_type)
            if action_type not in {"tool_call", "ask_user", "final"}:
                return None, ("action_schema_fail", f"Unsupported action_type '{action_type}'")

            if action_type == "tool_call":
                tool_name = payload.get("tool_name")
                if selected_tool and not tool_name:
                    tool_name = selected_tool
                if not isinstance(tool_name, str) or not tool_name.strip():
                    return None, ("action_schema_fail", "tool_call requires tool_name")
                canonical: Dict[str, Any] = {
                    "action_type": "tool_call",
                    "tool_name": tool_name.strip(),
                }
                if isinstance(payload.get("tool_args"), dict):
                    canonical["tool_args"] = payload["tool_args"]
                return canonical, None

            if action_type == "ask_user":
                question = payload.get("question")
                if not isinstance(question, str) or not question.strip():
                    question = "Confirm high-impact action?"
                return {
                    "action_type": "ask_user",
                    "question": str(question).strip(),
                }, None

            final_answer = payload.get("final_answer")
            if not isinstance(final_answer, str) or not final_answer.strip():
                final_answer = payload.get("final_response")
            if not isinstance(final_answer, str) or not final_answer.strip():
                return None, ("action_schema_fail", "final requires final_answer")
            return {
                "action_type": "final",
                "final_answer": final_answer.strip(),
            }, None

        if stage != "tool_args":
            return None, ("action_schema_fail", f"Unsupported canonicalization stage '{stage}'")
        if not selected_tool:
            return None, ("tool_args_schema_fail", "selected_tool is required for tool_args canonicalization")

        if isinstance(payload.get("tool_args"), dict):
            args_obj = payload["tool_args"]
        elif payload.get("action_type") == "tool_call" and isinstance(payload.get("tool_name"), str):
            maybe_args = payload.get("tool_args")
            args_obj = maybe_args if isinstance(maybe_args, dict) else {}
        else:
            args_obj = payload

        if not isinstance(args_obj, dict):
            return None, ("tool_args_schema_fail", "tool_args must be a JSON object")

        canonical_args = HFPlannerEngine._sanitize_tool_args(selected_tool, args_obj)
        return {"action_type": "tool_call", "tool_name": selected_tool, "tool_args": canonical_args}, None

    @staticmethod
    def _sanitize_tool_args(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        normalized: Dict[str, Any] = {}
        for key, value in args.items():
            mapped_key = _TOOL_ARG_ALIASES.get(str(key), str(key))
            normalized[mapped_key] = value

        allowed = set((_TOOL_ARG_JSON_SCHEMAS.get(tool_name) or {}).get("properties", {}).keys())
        if not allowed:
            return normalized
        return {key: value for key, value in normalized.items() if key in allowed}

    @staticmethod
    def _header_schema(available_tools: List[str]) -> Dict[str, Any]:
        return {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "action_type": {"type": "string", "enum": ["tool_call"]},
                        "tool_name": {"type": "string", "enum": available_tools},
                    },
                    "required": ["action_type", "tool_name"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action_type": {"type": "string", "enum": ["ask_user"]},
                        "question": {"type": "string"},
                    },
                    "required": ["action_type", "question"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action_type": {"type": "string", "enum": ["final"]},
                        "final_answer": {"type": "string"},
                    },
                    "required": ["action_type", "final_answer"],
                    "additionalProperties": False,
                },
            ],
        }

    @staticmethod
    def _tool_args_schema_for(tool_name: str, memory: Dict[str, Any]) -> Dict[str, Any]:
        schema = copy.deepcopy(_TOOL_ARG_JSON_SCHEMAS.get(tool_name) or {"type": "object"})
        if tool_name != "transition":
            return schema

        issue = memory.get("issue", {})
        transitions = issue.get("available_transitions", [])
        transition_ids: List[str] = []
        if isinstance(transitions, list):
            for row in transitions:
                if not isinstance(row, dict):
                    continue
                transition_id = str(row.get("transition_id", "")).strip()
                if transition_id:
                    transition_ids.append(transition_id)
        if not transition_ids:
            return schema

        properties = schema.setdefault("properties", {})
        transition_prop = properties.get("transition_id", {"type": "string"})
        if not isinstance(transition_prop, dict):
            transition_prop = {"type": "string"}
        transition_prop["enum"] = transition_ids
        properties["transition_id"] = transition_prop
        return schema

    @staticmethod
    def _validate_header_action(
        header: Dict[str, Any],
        available_tools: List[str],
    ) -> tuple[Optional[Dict[str, Any]], Optional[tuple[str, str]]]:
        action_type = header.get("action_type")
        if not isinstance(action_type, str):
            return None, ("action_schema_fail", "action_type must be a string")
        action_type = action_type.strip().lower()
        if action_type not in {"tool_call", "ask_user", "final"}:
            return None, ("action_schema_fail", f"Unsupported action_type '{action_type}'")

        if action_type == "tool_call":
            tool_name = header.get("tool_name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                return None, ("action_schema_fail", "tool_call requires tool_name")
            if tool_name not in available_tools:
                return None, ("invalid_tool", f"Tool '{tool_name}' is not in available_tools")
            return {"action_type": "tool_call", "tool_name": tool_name}, None

        if action_type == "ask_user":
            question = header.get("question")
            if not isinstance(question, str) or not question.strip():
                question = "Confirm high-impact action?"
            return {"action_type": "ask_user", "question": str(question).strip()}, None

        final_answer = header.get("final_answer")
        if not isinstance(final_answer, str) or not final_answer.strip():
            return None, ("action_schema_fail", "final requires final_answer")
        return {"action_type": "final", "final_answer": final_answer.strip()}, None

    @staticmethod
    def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
        def _sanitize(raw: str) -> str:
            return (
                raw.replace("“", "\"")
                .replace("”", "\"")
                .replace("’", "'")
                .replace("‘", "'")
                .strip()
            )

        def _try_parse(blob: str) -> Optional[Dict[str, Any]]:
            cleaned = _sanitize(blob)
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
            try:
                obj = ast.literal_eval(cleaned)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
            return None

        candidate = _sanitize(re.sub(r"```(?:json)?", "", text, flags=re.I))
        parsed = _try_parse(candidate)
        if parsed is not None:
            return parsed

        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
        if fence:
            parsed = _try_parse(fence.group(1))
            if parsed is not None:
                return parsed

        start = text.find("{")
        if start == -1:
            return None
        depth = 0
        for idx in range(start, len(text)):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = text[start : idx + 1]
                    parsed = _try_parse(blob)
                    if parsed is not None:
                        return parsed
                    return None
        return None

    @staticmethod
    def _normalize_and_validate_action(
        action: Dict[str, Any],
        available_tools: List[str],
        strict_required_args: bool = True,
    ) -> tuple[Optional[Dict[str, Any]], Optional[tuple[str, str]]]:
        action_type = str(action.get("action_type", "")).strip().lower()

        action_type = _ACTION_TYPE_ALIASES.get(action_type, action_type)

        if action_type not in {"tool_call", "ask_user", "final"}:
            return None, ("action_schema_fail", f"Unsupported action_type '{action_type}'")

        if action_type == "final":
            final_answer = action.get("final_answer") or action.get("final_response")
            if not isinstance(final_answer, str) or not final_answer.strip():
                return None, ("action_schema_fail", "final action requires non-empty final_answer")
            return {
                "action_type": "final",
                "final_answer": final_answer.strip(),
            }, None

        if action_type == "ask_user":
            question = action.get("question")
            if not isinstance(question, str) or not question.strip():
                return None, ("action_schema_fail", "ask_user action requires non-empty question")
            return {
                "action_type": "ask_user",
                "question": question.strip(),
                "risk": "WRITE_HIGH",
                "requires_confirmation": True,
            }, None

        tool_name = action.get("tool_name")
        if not isinstance(tool_name, str) or not tool_name:
            return None, ("action_schema_fail", "tool_call action requires tool_name")
        if tool_name not in available_tools:
            return None, ("invalid_tool", f"Tool '{tool_name}' is not in available_tools")

        tool_args = action.get("tool_args")
        if not isinstance(tool_args, dict):
            return None, ("tool_args_schema_fail", "tool_call action requires tool_args object")
        tool_args = HFPlannerEngine._sanitize_tool_args(tool_name, tool_args)
        required = _TOOL_ARG_REQUIREMENTS.get(tool_name, [])
        missing = [field for field in required if field not in tool_args]
        if missing and strict_required_args:
            return None, ("tool_args_schema_fail", f"Missing required args for {tool_name}: {missing}")

        risk = action.get("risk")
        if tool_name in _HIGH_IMPACT_TOOLS:
            risk = "WRITE_HIGH"
        elif tool_name in _WRITE_LOW_TOOLS:
            risk = "WRITE_LOW"
        else:
            risk = "READ"

        memory_updates = action.get("memory_updates", [])
        if isinstance(memory_updates, str):
            memory_updates = [memory_updates]
        if not isinstance(memory_updates, list):
            memory_updates = []

        expected_observation = action.get("expected_observation")
        if not isinstance(expected_observation, str):
            expected_observation = f"{tool_name} result"

        normalized: Dict[str, Any] = {
            "action_type": "tool_call",
            "tool_name": tool_name,
            "tool_args": tool_args,
            "risk": risk,
            "expected_observation": expected_observation,
            "memory_updates": memory_updates,
        }
        return normalized, None


class HeuristicPlannerEngine(BasePlannerEngine):
    """
    Baseline planner used for synthetic data generation and offline eval.

    It intentionally keeps behavior deterministic so rollout quality is measurable.
    """

    def plan(self, planning_input: PlanningInput) -> PlannerAction:
        query = planning_input.user_query.lower()
        facts = planning_input.memory_state.facts
        context_refs = planning_input.context_refs or {}

        if planning_input.step >= planning_input.max_steps - 1:
            return PlannerAction(
                subgoal="Finish and summarize",
                final_response="Reached max planning steps; returning current grounded summary.",
            )

        if not facts.get("searched"):
            q = context_refs.get("hint_query") or planning_input.user_query
            return PlannerAction(
                subgoal="Search relevant Jira issues",
                tool_name="jira.search_issues",
                tool_args={"query": q, "limit": 5},
                memory_update={"searched": True},
            )

        if not facts.get("issue_loaded"):
            issue_key = context_refs.get("issue_key") or facts.get("candidate_issue_key")
            if issue_key:
                return PlannerAction(
                    subgoal="Load the primary Jira issue",
                    tool_name="jira.get_issue",
                    tool_args={"issue_key": issue_key},
                )
            return PlannerAction(
                subgoal="Insufficient issue context",
                final_response="I could not identify a target issue. Please provide an issue key.",
            )

        if not facts.get("page_loaded"):
            page_id = None
            if isinstance(context_refs.get("page_ids"), list) and context_refs["page_ids"]:
                page_id = context_refs["page_ids"][0]
            elif isinstance(facts.get("linked_page_ids"), list) and facts["linked_page_ids"]:
                page_id = facts["linked_page_ids"][0]

            if page_id:
                return PlannerAction(
                    subgoal="Load linked Confluence context",
                    tool_name="confluence.get_page",
                    tool_args={"page_id": page_id},
                )
            return PlannerAction(
                subgoal="No linked Confluence context",
                memory_update={"page_loaded": True},
            )

        long_horizon = any(token in query for token in ["resolve", "automate", "update", "close", "assign"])
        wants_kb = any(token in query for token in ["kb", "knowledge base", "postmortem", "confluence"])

        if long_horizon and not facts.get("issue_updated"):
            issue_key = facts.get("issue_key")
            if issue_key:
                return PlannerAction(
                    subgoal="Update issue as part of resolution workflow",
                    tool_name="jira.update_issue",
                    tool_args={
                        "issue_key": issue_key,
                        "fields": {
                            "status": "In Progress",
                            "labels": ["agentflow-auto"],
                        },
                    },
                )

        if long_horizon and wants_kb and not facts.get("kb_written"):
            issue_key = facts.get("issue_key", "UNKNOWN")
            return PlannerAction(
                subgoal="Draft a KB page for the resolution",
                tool_name="confluence.create_page",
                tool_args={
                    "space_key": "SUPPORT",
                    "title": f"Resolution notes for {issue_key}",
                    "body": f"Auto-generated resolution summary for {issue_key}.",
                },
            )

        if "thinking" in query or "root cause" in query:
            issue_key = facts.get("issue_key", "UNKNOWN")
            page_id = facts.get("page_id")
            citation_part = f"Jira:{issue_key}"
            if page_id:
                citation_part += f", Confluence:{page_id}"
            return PlannerAction(
                subgoal="Produce deeper grounded reasoning",
                final_response=(
                    "Likely root cause is prioritized from issue evidence and linked documentation. "
                    "I highlighted uncertainties and grounded each claim with citations: "
                    f"{citation_part}."
                ),
            )

        return PlannerAction(
            subgoal="Finalize response",
            final_response="Completed requested workflow with available context and verification checks.",
        )
