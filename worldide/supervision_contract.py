"""Fail closed when SFT rows cannot supervise their declared assistant turns."""

from __future__ import annotations

import math
from numbers import Integral


def validate_supervision(row: dict) -> int:
    assistants = [message for message in row["messages"] if message["role"] == "assistant"]
    ordinals = list(row["supervised_assistant_ordinals"])
    if (not ordinals or any(isinstance(index, bool) or not isinstance(index, Integral)
                            or not 0 <= int(index) < len(assistants) for index in ordinals)
            or len(set(map(int, ordinals))) != len(ordinals)):
        raise ValueError(f"invalid zero-based assistant supervision ordinals: {row.get('uid', '')}")
    weight = float(row.get("sample_loss_weight", 1.0))
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("SFT loss weight must be finite and positive")
    turn_weights = row.get("assistant_turn_loss_weights")
    if turn_weights is not None:
        if len(turn_weights) != len(assistants):
            raise ValueError("assistant turn weights must address every assistant turn")
        if any(not math.isfinite(float(v)) or float(v) <= 0 for v in turn_weights):
            raise ValueError("assistant turn weights must be finite and positive")
    for index in ordinals:
        texts = [item for item in assistants[int(index)]["content"] if item["type"] == "text"]
        if len(texts) != 1 or not str(texts[0].get("text") or "").strip():
            raise ValueError("supervised assistant turn has no unique nonempty text")
    return len(ordinals)


def supervision_mass(row: dict) -> float:
    """Expected turn-normalized mass before the sample multiplier."""
    count = validate_supervision(row)
    weights = row.get("assistant_turn_loss_weights")
    return float(count) if weights is None else sum(float(weights[int(i)]) for i in row["supervised_assistant_ordinals"])
