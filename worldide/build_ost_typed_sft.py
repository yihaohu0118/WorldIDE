"""Build exact typed-leaf and native-preservation rows from released OST train data.

This builder does not infer latent geometry. It promotes only answers whose
released field has an exact numeric, count, or turn-index interpretation. All
other scored turns remain native-answer preservation rows.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping


FORMAT = "arr_spatial.worldide_ost_typed_sft.v1"

# Type -> (operator family, output kind, unit). These are exact properties of
# the released answer field, not reconstructed 3D coordinates.
TYPED_TYPES = {
    "Agent_object_spatial-distance(Estimation)": ("distance", "number", "meters"),
    "Agent_object_spatial-direction(Estimation)": ("direction", "number", "degrees"),
    "Agent_state-position(Estimation)": ("motion", "number", "meters"),
    "Agent_state-orientation(Estimation)": ("motion", "number", "degrees"),
    "Agent_object_spatial-distance(Temporal-loc)": ("temporal_retrieval", "time", "turns"),
    "Agent_object_spatial-direction(Temporal-loc)": ("temporal_retrieval", "time", "turns"),
    "Agent_visible_info-existence(Temporal-loc1)": ("temporal_retrieval", "time", "turns"),
    "Agent_visible_info-existence(Temporal-loc2)": ("temporal_retrieval", "time", "turns"),
    "Agent_visible_info-quantity(Counting)": ("count", "count", "objects"),
}


def source_group(scan_id: str) -> str:
    """Group different captures/regions of one declared source scene."""

    mp3d = re.fullmatch(r"(1mp3d_\d+)_region\d+", scan_id)
    if mp3d:
        return mp3d.group(1)
    scannet = re.match(r"(scene\d+)_\d+", scan_id)
    if scannet:
        return scannet.group(1)
    return scan_id


def split_for(group: str, validation_percent: int = 10) -> str:
    if not 1 <= validation_percent <= 50:
        raise ValueError("validation_percent must be between 1 and 50")
    bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "validation" if bucket < validation_percent else "train"


def typed_target(question_type: str, answer: Any) -> tuple[str, dict[str, Any]] | None:
    spec = TYPED_TYPES.get(question_type)
    if spec is None:
        return None
    operator, kind, unit = spec
    if kind in {"count", "time"}:
        if isinstance(answer, bool):
            raise ValueError("boolean answer cannot be a count or time")
        numeric = int(answer)
        if float(answer) != numeric or numeric < 0:
            raise ValueError("count/time answer must be a nonnegative integer")
        value: int | float = numeric
    else:
        if isinstance(answer, bool):
            raise ValueError("boolean answer cannot be numeric")
        value = float(answer)
        if not math.isfinite(value):
            raise ValueError("numeric answer must be finite")
    return operator, {"status": "known", "kind": kind, "value": value, "unit": unit}


def make_rows(data: list[Mapping[str, Any]], validation_percent: int = 10) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for conversation in data:
        scan_id = str(conversation["scan_id"])
        group = source_group(scan_id)
        split = split_for(group, validation_percent)
        for turn in conversation["user_message"]:
            question = str(turn.get("origin_question") or "").strip()
            if not question:
                continue
            turn_id = int(turn["turn_id"])
            identity = hashlib.sha256(f"{scan_id}\0{turn_id}".encode()).hexdigest()
            if identity in seen:
                raise ValueError(f"duplicate source turn: {scan_id}/{turn_id}")
            seen.add(identity)
            question_type = str(turn.get("type") or "None")
            promoted = typed_target(question_type, turn["answer"])
            row = {
                "format": FORMAT,
                "id": identity,
                "split": split,
                "source_group": group,
                "source_id": scan_id,
                "query_bound": {"turn": turn_id},
                "question_type": question_type,
                "system_prompt": str(conversation.get("system_prompt") or ""),
                "question": question,
                "source_prompt": str(turn.get("prompt") or ""),
                "visible_options": list(turn.get("option") or []),
                "causal_images": [str(value) for value in (turn.get("image_paths") or [])],
                "source_answer": turn["answer"],
            }
            if promoted is None:
                row.update({
                    "mode": "native_preservation",
                    "operator_family": None,
                    "target": str(turn["answer"]),
                })
            else:
                operator, target = promoted
                row.update({
                    "mode": "typed_leaf",
                    "operator_family": operator,
                    "target": target,
                })
            output.append(row)
    return output


def audit(rows: list[Mapping[str, Any]], input_sha256: str) -> dict[str, Any]:
    modes = Counter(str(row["mode"]) for row in rows)
    splits = Counter(str(row["split"]) for row in rows)
    types = Counter(str(row["question_type"]) for row in rows)
    typed_ops = Counter(
        str(row["operator_family"]) for row in rows if row["mode"] == "typed_leaf"
    )
    groups = {
        split: {str(row["source_group"]) for row in rows if row["split"] == split}
        for split in ("train", "validation")
    }
    overlap = groups["train"] & groups["validation"]
    return {
        "format": "arr_spatial.worldide_ost_typed_sft_audit.v1",
        "status": "complete" if not overlap else "failed",
        "input_sha256": input_sha256,
        "rows": len(rows),
        "mode_counts": dict(sorted(modes.items())),
        "split_counts": dict(sorted(splits.items())),
        "question_type_counts": dict(sorted(types.items())),
        "typed_operator_counts": dict(sorted(typed_ops.items())),
        "source_group_counts": {key: len(value) for key, value in groups.items()},
        "source_group_overlap": sorted(overlap),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--validation-percent", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists() or args.audit.exists():
        raise FileExistsError("output and audit paths must be new")
    payload = args.input.read_bytes()
    data = json.loads(payload)
    if not isinstance(data, list):
        raise ValueError("OST input must be a list of conversations")
    rows = make_rows(data, args.validation_percent)
    report = audit(rows, hashlib.sha256(payload).hexdigest())
    if report["status"] != "complete":
        raise ValueError("source groups overlap across splits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    args.audit.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
