from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config_file(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    raw = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw)
    except ImportError:
        if path.endswith(".json"):
            loaded = json.loads(raw)
        else:
            loaded = _parse_simple_yaml(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file at {path} must contain an object/dict.")
    return loaded


def _parse_simple_yaml(raw: str) -> dict[str, Any]:
    lines = []
    for line in raw.splitlines():
        stripped = line.split("#", 1)[0].rstrip()
        if stripped:
            lines.append(stripped)

    index = 0

    def parse_block(indent: int) -> Any:
        nonlocal index
        mapping: dict[str, Any] = {}
        sequence: list[Any] | None = None
        while index < len(lines):
            line = lines[index]
            current_indent = len(line) - len(line.lstrip(" "))
            if current_indent < indent:
                break
            if current_indent > indent:
                raise ValueError(f"Unsupported YAML indentation near: {line}")
            stripped = line.strip()
            if stripped.startswith("- "):
                if mapping:
                    raise ValueError("Unsupported mixed YAML mapping/list block.")
                if sequence is None:
                    sequence = []
                value_text = stripped[2:].strip()
                index += 1
                if value_text:
                    sequence.append(_coerce_scalar(value_text))
                else:
                    sequence.append(parse_block(indent + 2))
                continue
            if ":" not in stripped:
                raise ValueError(f"Unsupported YAML line: {line}")
            key, remainder = stripped.split(":", 1)
            key = key.strip()
            remainder = remainder.strip()
            index += 1
            if remainder:
                mapping[key] = _coerce_scalar(remainder)
            else:
                mapping[key] = parse_block(indent + 2)
        if sequence is not None:
            return sequence
        return mapping

    parsed = parse_block(0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML config must be a mapping.")
    return parsed


def _coerce_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_coerce_scalar(part.strip()) for part in inner.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value
