from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Set, Tuple

_BANNED_KEYS = {
    "world_id",
    "world_ref",
    "fixture_bundle_path",
    "world_dir",
    "bundle_path",
}

_WORLD_ID_PATTERN = re.compile(r"\bworld-\d{4}\b", flags=re.I)
_WORLD_PATH_PATTERN = re.compile(r"(?:^|/|\\)data(?:/|\\)synth(?:/|\\)worlds(?:/|\\)", flags=re.I)


def sanitize_prompt_payload(payload: Any) -> Tuple[Any, List[str]]:
    """
    Remove world/debug identifiers from prompt payloads.

    Returns a tuple: (sanitized_payload, removed_key_paths)
    """
    removed: List[str] = []

    def _walk(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            out: Dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                key_path = f"{path}.{key_text}" if path else key_text
                if key_text in _BANNED_KEYS:
                    removed.append(key_path)
                    continue
                out[key_text] = _walk(item, key_path)
            return out
        if isinstance(value, list):
            return [_walk(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
        return value

    sanitized = _walk(copy.deepcopy(payload), "")
    return sanitized, removed


def find_prompt_hygiene_violations(payload: Any) -> List[str]:
    violations: List[str] = []

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                key_text = str(key)
                key_path = f"{path}.{key_text}" if path else key_text
                if key_text in _BANNED_KEYS:
                    violations.append(f"{key_path}:banned_key")
                _walk(item, key_path)
            return
        if isinstance(value, list):
            for idx, item in enumerate(value):
                _walk(item, f"{path}[{idx}]")
            return
        if isinstance(value, str):
            if _WORLD_ID_PATTERN.search(value):
                violations.append(f"{path}:world_id_token")
            if _WORLD_PATH_PATTERN.search(value):
                violations.append(f"{path}:world_path_token")

    _walk(payload, "")
    return violations


def unique_sorted(values: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for value in values:
        token = str(value).strip()
        if not token or token in seen:
            continue
        seen.add(token)
        out.append(token)
    out.sort()
    return out
