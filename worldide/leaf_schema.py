"""Typed output contract for visual leaf resolvers in the WorldIDE harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Mapping

from .dsl import ProgramError, extract_json
from .workspace import TypedValue


EXPECTED_KINDS = {
    "locate": {"location", "text"},
    "distance": {"number"},
    "direction": {"direction", "number", "text"},
    "motion": {"motion", "text"},
    "last_seen": {"time", "location", "text"},
    "temporal_order": {"event", "text"},
    "count": {"count"},
    "trajectory": {"trajectory", "text"},
    "scene_match": {"boolean"},
    "state_change": {"text"},
    "event_link": {"event", "text"},
    "pattern": {"pattern", "text"},
    "direct_visual": {"text"},
}


@dataclass(frozen=True)
class LeafResult:
    status: str
    kind: str
    value: Any
    unit: str | None

    def __post_init__(self) -> None:
        if self.status not in {"known", "unknown"}:
            raise ProgramError("leaf status must be known or unknown")
        if self.kind not in {kind for values in EXPECTED_KINDS.values() for kind in values}:
            raise ProgramError("leaf kind is unsupported")
        if self.status == "unknown":
            if self.value is not None or self.unit is not None:
                raise ProgramError("unknown leaf cannot contain value or unit")
        elif self.value is None:
            raise ProgramError("known leaf requires a value")
        if self.kind == "number" and self.status == "known":
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise ProgramError("numeric leaf value is not numeric")
            if not math.isfinite(float(self.value)):
                raise ProgramError("numeric leaf value is not finite")
        if self.kind == "count" and self.status == "known":
            if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0:
                raise ProgramError("count leaf must be a nonnegative integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def typed_value(self) -> TypedValue:
        if self.status != "known":
            raise ProgramError("unknown leaf has no executable typed value")
        return TypedValue(self.kind, self.value, self.unit)


def parse_leaf_result(value: str | Mapping[str, Any], *, operator: str) -> LeafResult:
    if operator not in EXPECTED_KINDS:
        raise ProgramError("leaf operator has no output contract")
    raw = extract_json(value) if isinstance(value, str) else value
    if not isinstance(raw, Mapping) or set(raw) != {"status", "kind", "value", "unit"}:
        raise ProgramError("leaf result fields changed")
    result = LeafResult(
        status=str(raw["status"]), kind=str(raw["kind"]),
        value=raw["value"], unit=None if raw["unit"] is None else str(raw["unit"]),
    )
    if result.kind not in EXPECTED_KINDS[operator]:
        raise ProgramError("leaf kind disagrees with the operator")
    if operator == "distance" and result.status == "known" and result.unit != "meters":
        raise ProgramError("distance leaf must use meters")
    return result


def resolver_prompt(expression: Mapping[str, Any]) -> str:
    operator = str(expression.get("op") or "")
    if operator not in EXPECTED_KINDS:
        raise ProgramError("resolver prompt requires a leaf operator")
    return (
        "Execute one WorldIDE spatial leaf over the chronological observations. "
        "Return JSON only with exact fields status, kind, value, unit. "
        "Use status=unknown with null value/unit when the operation cannot be "
        "resolved. Legal kinds for this operator: "
        + ", ".join(sorted(EXPECTED_KINDS[operator]))
        + ". Distance uses meters. Operation: "
        + json.dumps(expression, ensure_ascii=False, separators=(",", ":"))
    )
