"""Validation for the benchmark-independent WorldIDE spatial DSL."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re
from typing import Any, Mapping


class ProgramError(ValueError):
    pass


OUTPUT_TYPES = frozenset({"choice", "number", "timestamp", "text"})
LEAF_OPS = frozenset({
    "locate", "distance", "direction", "motion", "last_seen",
    "temporal_order", "count", "trajectory", "scene_match", "state_change",
    "event_link", "pattern", "direct_visual",
})
COMPOSE_OPS = frozenset({"compare", "difference", "nearest", "farthest"})
OPS = LEAF_OPS | COMPOSE_OPS


@dataclass(frozen=True)
class Program:
    version: int
    expression: dict[str, Any]
    output_type: str
    node_count: int
    operators: tuple[str, ...]
    direct_visual_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_json_text(text: str) -> tuple[str, tuple[str, ...]]:
    """Repair one known serializer slip without changing program semantics."""

    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return text, ()
    candidate = text[start:end + 1]
    fixed = re.sub(
        r'\},\{"output_type":("(?:choice|number|timestamp|text)")\}\}$',
        r'},"output_type":\1}',
        candidate,
    )
    repairs = ("flatten_wrapped_output_type",) if fixed != candidate else ()
    return fixed, repairs


def extract_json(text: str, *, normalize_syntax: bool = True) -> Mapping[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ProgramError("reply contains no JSON object")
    candidate = text[start:end + 1]
    if normalize_syntax:
        candidate, _ = normalize_json_text(candidate)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ProgramError("reply is not valid JSON") from error
    if not isinstance(value, Mapping):
        raise ProgramError("program must be one JSON object")
    return value


def _text(value: Any, name: str, maximum: int = 160) -> str:
    output = " ".join(str(value or "").split())
    if not output or len(output) > maximum:
        raise ProgramError(f"{name} must be nonempty and bounded")
    return output


def _time(value: Any) -> Any:
    if isinstance(value, str) and value in {"current", "start", "history", "last_seen"}:
        return value
    if not isinstance(value, Mapping):
        raise ProgramError("time reference is malformed")
    if set(value) == {"day", "seconds"}:
        day, seconds = value["day"], value["seconds"]
        if isinstance(day, bool) or not isinstance(day, int) or day < 1:
            raise ProgramError("day must be a positive integer")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ProgramError("seconds within day must be numeric")
        seconds = float(seconds)
        if not math.isfinite(seconds) or not 0 <= seconds < 86400:
            raise ProgramError("seconds within day must lie in [0,86400)")
        return {"day": day, "seconds": seconds}
    if len(value) != 1:
        raise ProgramError("time reference is malformed")
    if set(value) == {"seconds"}:
        seconds = value["seconds"]
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ProgramError("seconds must be numeric")
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ProgramError("seconds must be finite and nonnegative")
        return {"seconds": seconds}
    if set(value) == {"turn"}:
        turn = value["turn"]
        if isinstance(turn, bool) or not isinstance(turn, int) or turn < 1:
            raise ProgramError("turn must be a positive integer")
        return {"turn": turn}
    if set(value) == {"fraction"}:
        fraction = value["fraction"]
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ProgramError("fraction must be numeric")
        fraction = float(fraction)
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ProgramError("fraction must lie in [0,1]")
        return {"fraction": fraction}
    raise ProgramError("unsupported time reference")


def _frame(value: Any) -> Any:
    if isinstance(value, str) and value in {"ego", "world"}:
        return value
    if isinstance(value, Mapping) and set(value) == {"turn"}:
        return {"turn": _time(value)["turn"]}
    raise ProgramError("reference frame is malformed")


def _keys(node: Mapping[str, Any], expected: set[str]) -> None:
    if set(node) != expected:
        raise ProgramError(f"fields for {node.get('op')} changed")


def _node(raw: Any, *, depth: int, counter: list[int], operators: list[str]) -> dict[str, Any]:
    if depth > 5 or not isinstance(raw, Mapping):
        raise ProgramError("program node is malformed or too deep")
    counter[0] += 1
    if counter[0] > 16:
        raise ProgramError("program has too many nodes")
    op = str(raw.get("op") or "")
    if op not in OPS:
        raise ProgramError("unsupported operator")
    operators.append(op)
    node = dict(raw)
    if op == "locate":
        _keys(node, {"op", "entity", "time"})
        return {"op": op, "entity": _text(node["entity"], "entity"), "time": _time(node["time"])}
    if op == "distance":
        if set(node) not in (
            {"op", "subject", "reference", "time"},
            {"op", "subject", "reference", "time", "frame"},
        ):
            raise ProgramError("fields for distance changed")
        output = {"op": op, "subject": _text(node["subject"], "subject"),
                  "reference": _text(node["reference"], "reference"),
                  "time": _time(node["time"])}
        if "frame" in node:
            output["frame"] = _frame(node["frame"])
        return output
    if op == "direction":
        _keys(node, {"op", "subject", "reference", "time", "frame"})
        return {"op": op, "subject": _text(node["subject"], "subject"),
                "reference": _text(node["reference"], "reference"),
                "time": _time(node["time"]), "frame": _frame(node["frame"])}
    if op == "motion":
        _keys(node, {"op", "entity", "start", "end", "frame"})
        return {"op": op, "entity": _text(node["entity"], "entity"),
                "start": _time(node["start"]), "end": _time(node["end"]),
                "frame": _frame(node["frame"])}
    if op == "last_seen":
        _keys(node, {"op", "entity", "before"})
        return {"op": op, "entity": _text(node["entity"], "entity"), "before": _time(node["before"])}
    if op == "temporal_order":
        _keys(node, {"op", "events"})
        events = node["events"]
        if not isinstance(events, list) or not 2 <= len(events) <= 16:
            raise ProgramError("temporal_order requires two to sixteen events")
        return {"op": op, "events": [_text(value, "event") for value in events]}
    if op == "count":
        _keys(node, {"op", "entity", "scope"})
        return {"op": op, "entity": _text(node["entity"], "entity"), "scope": _time(node["scope"])}
    if op == "trajectory":
        _keys(node, {"op", "start", "end", "frame"})
        return {"op": op, "start": _time(node["start"]), "end": _time(node["end"]),
                "frame": _frame(node["frame"])}
    if op == "scene_match":
        _keys(node, {"op", "first", "second"})
        return {"op": op, "first": _time(node["first"]), "second": _time(node["second"])}
    if op == "state_change":
        _keys(node, {"op", "entity", "first", "second"})
        return {"op": op, "entity": _text(node["entity"], "entity"),
                "first": _time(node["first"]), "second": _time(node["second"])}
    if op == "event_link":
        _keys(node, {"op", "constraints", "before"})
        constraints = node["constraints"]
        if not isinstance(constraints, list) or not 1 <= len(constraints) <= 12:
            raise ProgramError("event_link requires one to twelve constraints")
        return {"op": op,
                "constraints": [_text(value, "constraint") for value in constraints],
                "before": _time(node["before"])}
    if op == "pattern":
        _keys(node, {"op", "subject", "relation", "scope"})
        relation = str(node["relation"])
        if relation not in {
            "most_frequent", "usual_location", "typical_next", "typical_previous"
        }:
            raise ProgramError("unsupported pattern relation")
        return {"op": op, "subject": _text(node["subject"], "subject"),
                "relation": relation, "scope": _time(node["scope"])}
    if op == "direct_visual":
        _keys(node, {"op", "scope"})
        return {"op": op, "scope": _time(node["scope"])}
    if op in {"compare", "difference"}:
        _keys(node, {"op", "left", "right"})
        return {"op": op,
                "left": _node(node["left"], depth=depth + 1, counter=counter, operators=operators),
                "right": _node(node["right"], depth=depth + 1, counter=counter, operators=operators)}
    if set(node) not in (
        {"op", "reference", "candidates"},
        {"op", "reference", "candidates", "frame"},
    ):
        raise ProgramError(f"fields for {op} changed")
    candidates = node["candidates"]
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 16:
        raise ProgramError(f"{op} requires one to sixteen candidates")
    output = {"op": op,
              "reference": _node(node["reference"], depth=depth + 1, counter=counter, operators=operators),
              "candidates": [
                _node(value, depth=depth + 1, counter=counter, operators=operators)
                for value in candidates
              ]}
    if "frame" in node:
        output["frame"] = _frame(node["frame"])
    return output


def parse_program(
    value: str | Mapping[str, Any], *, required_output_type: str | None = None,
    normalize_syntax: bool = True,
) -> Program:
    raw = extract_json(value, normalize_syntax=normalize_syntax) if isinstance(value, str) else value
    if not isinstance(raw, Mapping) or set(raw) != {"version", "program", "output_type"}:
        raise ProgramError("top-level program fields changed")
    if raw["version"] != 2:
        raise ProgramError("unsupported DSL version")
    output_type = str(raw["output_type"])
    if output_type not in OUTPUT_TYPES:
        raise ProgramError("unsupported output type")
    if required_output_type is not None and output_type != required_output_type:
        raise ProgramError("program output type disagrees with the question contract")
    operators: list[str] = []
    counter = [0]
    expression = _node(raw["program"], depth=0, counter=counter, operators=operators)
    return Program(
        version=2,
        expression=expression,
        output_type=output_type,
        node_count=counter[0],
        operators=tuple(operators),
        direct_visual_fallback=operators == ["direct_visual"],
    )
