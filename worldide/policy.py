"""Abstract validated WorldIDE programs into reusable symbolic policies."""

from __future__ import annotations

import json
from typing import Any, Mapping

from .dsl import Program


TIME_KEYS = {"time", "start", "end", "before", "scope", "first", "second"}
TEMPORAL_LITERALS = {"current", "start", "history", "last_seen"}


def policy_template(program: Program) -> dict[str, Any]:
    symbols: dict[tuple[str, str], str] = {}

    def symbol(namespace: str, value: str) -> str:
        key = (namespace, value)
        if key not in symbols:
            symbols[key] = f"${namespace}_{sum(k[0] == namespace for k in symbols)}"
        return symbols[key]

    def time_value(value: Any) -> Any:
        if isinstance(value, str) and value in TEMPORAL_LITERALS:
            return value
        if isinstance(value, Mapping):
            return {key: f"${key}" for key in sorted(value)}
        return "$time"

    def visit(value: Any, key: str = "") -> Any:
        if isinstance(value, Mapping):
            return {name: visit(raw, name) for name, raw in value.items()}
        if isinstance(value, list):
            namespace = "event" if key == "events" else "constraint" if key == "constraints" else "item"
            return [
                visit(raw, key) if isinstance(raw, Mapping) else symbol(namespace, str(raw))
                for raw in value
            ]
        if key == "op" or key == "relation":
            return value
        if key == "frame" and isinstance(value, str) and value in {"ego", "world"}:
            return value
        if key in TIME_KEYS:
            return time_value(value)
        if key in {"entity", "subject", "reference"}:
            return symbol("entity", str(value))
        if isinstance(value, str):
            return symbol("arg", value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return "$number"
        return value

    return {
        "version": program.version,
        "program": visit(program.expression),
        "output_type": program.output_type,
    }


def policy_signature(program: Program) -> str:
    return json.dumps(
        policy_template(program), ensure_ascii=False,
        sort_keys=True, separators=(",", ":"),
    )
