"""Deterministically render typed WorldIDE values into native answer strings."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .dsl import OUTPUT_TYPES, Program
from .workspace import TypedValue


class RenderError(ValueError):
    pass


@dataclass(frozen=True)
class AnswerContract:
    """Visible answer-space contract supplied with a question."""

    output_type: str
    options: tuple[tuple[str, str], ...] = ()
    choice_style: str = "text"

    def __post_init__(self) -> None:
        if self.output_type not in OUTPUT_TYPES:
            raise RenderError("unsupported answer output type")
        if self.choice_style not in {"text", "label"}:
            raise RenderError("choice style must be text or label")
        labels = [label for label, _ in self.options]
        if any(not str(label).strip() or not str(text).strip() for label, text in self.options):
            raise RenderError("choice labels and text must be nonempty")
        if len(labels) != len(set(labels)):
            raise RenderError("choice labels must be unique")
        if self.output_type == "choice" and not self.options:
            raise RenderError("choice output requires visible options")
        if self.output_type != "choice" and self.options:
            raise RenderError("non-choice output cannot contain options")

    @classmethod
    def from_mapping(
        cls, output_type: str, options: Mapping[str, str] | None = None,
        *, choice_style: str = "text",
    ) -> "AnswerContract":
        return cls(
            output_type=output_type,
            options=tuple((str(label), str(text)) for label, text in (options or {}).items()),
            choice_style=choice_style,
        )


def _number(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RenderError("numeric output requires a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise RenderError("numeric output requires a finite number")
    if numeric == 0:
        numeric = 0.0
    return format(numeric, ".15g")


def _integer(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RenderError("integer output requires a nonnegative integer")
    return str(value)


def _scalar_text(value: TypedValue) -> str:
    if value.kind == "boolean":
        if not isinstance(value.value, bool):
            raise RenderError("boolean typed value is malformed")
        return "yes" if value.value else "no"
    if value.kind in {"number"}:
        return _number(value.value)
    if value.kind in {"count", "time"}:
        return _integer(value.value)
    if value.kind in {
        "text", "direction", "motion", "event", "pattern", "location",
        "trajectory",
    }:
        if not isinstance(value.value, str) or not value.value.strip():
            raise RenderError(f"{value.kind} is not a renderable scalar string")
        return " ".join(value.value.split())
    raise RenderError(f"typed kind {value.kind} is not scalar text")


def _choice(value: TypedValue, contract: AnswerContract) -> str:
    options = contract.options
    if value.kind == "index":
        if isinstance(value.value, bool) or not isinstance(value.value, int):
            raise RenderError("choice index must be an integer")
        if not 0 <= value.value < len(options):
            raise RenderError("choice index is outside the visible options")
        selected = options[value.value]
    else:
        candidate = _scalar_text(value).casefold()
        matches = [
            option for option in options
            if candidate in {option[0].strip().casefold(), option[1].strip().casefold()}
        ]
        if len(matches) != 1:
            raise RenderError("typed value does not identify exactly one visible option")
        selected = matches[0]
    return selected[0] if contract.choice_style == "label" else selected[1]


def render_native(
    value: TypedValue, contract: AnswerContract, *, program: Program | None = None,
) -> str:
    """Render without model calls, answer-label access, or benchmark-specific rules."""

    if program is not None and program.output_type != contract.output_type:
        raise RenderError("program and answer contract output types disagree")
    if contract.output_type == "choice":
        return _choice(value, contract)
    if contract.output_type == "number":
        if value.kind == "number":
            return _number(value.value)
        if value.kind == "count":
            return _integer(value.value)
        raise RenderError("number output requires a number or count typed value")
    if contract.output_type == "timestamp":
        if value.kind not in {"time", "count"}:
            raise RenderError("timestamp output requires a time or count typed value")
        return _integer(value.value)
    if contract.output_type == "text":
        return _scalar_text(value)
    raise RenderError("unsupported answer output type")
