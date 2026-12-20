"""Answer-blind OST adapter for WorldIDE typed leaf checkpoints.

Routing uses only the visible question and option list.  The hidden OST type,
ground-truth answer, and benchmark score never enter the plan or renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from .dsl import ProgramError, extract_json
from .build_ost_typed_sft import source_group
from .leaf_schema import LeafResult
from .renderer import AnswerContract, RenderError, render_native


TYPED_INSTRUCTION = (
    " Return one compact JSON object with exactly the keys status, kind, value, "
    "and unit. Use status=known and preserve the physical unit requested by the question."
)


@dataclass(frozen=True)
class NativeTurnPlan:
    mode: str
    output_type: str
    expected_kind: str | None = None
    expected_unit: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"native", "typed"}:
            raise ValueError("turn plan mode must be native or typed")
        if self.mode == "typed" and (self.expected_kind is None or self.expected_unit is None):
            raise ValueError("typed turn plan requires kind and unit")


def plan_visible_turn(question: str, options: Iterable[str]) -> NativeTurnPlan:
    """Choose a generic answer contract from visible syntax only."""

    if any(str(option).strip() for option in options):
        return NativeTurnPlan("native", "choice")
    text = " ".join(str(question or "").casefold().split())
    if (
        re.search(r"\b(?:in|which|what) turn\b", text)
        or "index of the turn" in text
        or re.search(r"\bwhen did\b", text)
    ):
        return NativeTurnPlan("typed", "timestamp", "time", "turns")
    if re.search(r"\bmeters?\b", text):
        return NativeTurnPlan("typed", "number", "number", "meters")
    if re.search(r"\bdegrees?\b", text):
        return NativeTurnPlan("typed", "number", "number", "degrees")
    if re.search(r"\bhow many\b|\bnumber of\b", text):
        return NativeTurnPlan("typed", "number", "count", "objects")
    return NativeTurnPlan("native", "text")


def prompt_for_plan(prompt: str, plan: NativeTurnPlan) -> str:
    return str(prompt) + (TYPED_INSTRUCTION if plan.mode == "typed" else "")


def render_ost_response(raw: str, plan: NativeTurnPlan) -> tuple[str, dict[str, Any]]:
    """Return scorer-compatible text plus a provenance record.

    Invalid typed output is retained verbatim, which naturally scores as an
    invalid prediction.  The adapter never guesses or repairs a value.
    """

    if plan.mode == "native":
        return raw, {"mode": "native", "status": "unchanged"}
    try:
        payload = extract_json(raw)
        if set(payload) != {"status", "kind", "value", "unit"}:
            raise ProgramError("typed response fields changed")
        leaf = LeafResult(
            status=str(payload["status"]),
            kind=str(payload["kind"]),
            value=payload["value"],
            unit=None if payload["unit"] is None else str(payload["unit"]),
        )
        if leaf.status != "known":
            raise ProgramError("typed response is unknown")
        if leaf.kind != plan.expected_kind or leaf.unit != plan.expected_unit:
            raise ProgramError("typed response disagrees with visible answer contract")
        answer = render_native(
            leaf.typed_value(), AnswerContract(plan.output_type),
        )
    except (ProgramError, RenderError, TypeError, ValueError) as error:
        return raw, {
            "mode": "typed", "status": "rejected",
            "reason": type(error).__name__,
        }
    return json.dumps(
        {"answer": answer, "reason": "Deterministic rendering of the typed result."},
        ensure_ascii=False, separators=(",", ":"),
    ), {
        "mode": "typed", "status": "rendered",
        "kind": leaf.kind, "unit": leaf.unit,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_annotation(source: Path, destination: Path) -> dict[str, Any]:
    """Add visible-contract instructions while retaining the official rows."""

    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("OST annotation must be a list")
    counts: Counter[str] = Counter()
    output = []
    for raw in payload:
        row = dict(raw)
        visible_question = str(row.get("origin_question") or row.get("user_message") or "")
        options = list(row.get("option") or [])
        plan = plan_visible_turn(visible_question, options)
        row["user_message"] = prompt_for_plan(str(row.get("user_message") or ""), plan)
        row["worldide_visible_contract"] = {
            "mode": plan.mode,
            "output_type": plan.output_type,
            "expected_kind": plan.expected_kind,
            "expected_unit": plan.expected_unit,
        }
        counts[f"{plan.mode}:{plan.expected_kind or plan.output_type}"] += 1
        output.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    temporary.replace(destination)
    return {
        "format": "arr_spatial.worldide_ost_visible_contract.v1",
        "rows": len(output),
        "input_sha256": _sha256(source),
        "output_sha256": _sha256(destination),
        "route_counts": dict(sorted(counts.items())),
        "routing_fields": ["origin_question", "option"],
        "forbidden_routing_fields": ["type", "answer", "score"],
    }


def build_scene_disjoint_manifest(
    source: Path, training_source: Path, destination: Path,
) -> dict[str, Any]:
    """Retain official test scenes whose normalized source is absent from train."""

    payload = json.loads(source.read_text(encoding="utf-8"))
    training_payload = json.loads(training_source.read_text(encoding="utf-8"))
    scan_ids = sorted({str(row["scan_id"]) for row in payload})
    training_scan_ids = {str(row["scan_id"]) for row in training_payload}
    training_groups = {source_group(scan_id) for scan_id in training_scan_ids}
    admissible = [
        scan_id for scan_id in scan_ids if source_group(scan_id) not in training_groups
    ]
    excluded = sorted(set(scan_ids) - set(admissible))
    evaluation_groups = {source_group(scan_id) for scan_id in admissible}
    overlap = training_groups & evaluation_groups
    if overlap or not admissible:
        raise ValueError("source-group evaluation set is empty or overlaps training")
    manifest = {
        "format": "iclr_spatial.scene_disjoint_eval_manifest.v1",
        "admissible_scene_ids": admissible,
        "excluded_overlapping_scene_ids": excluded,
        "split_rule": "normalized source group absent from the declared training annotation",
        "source_group_overlap": [],
        "input_sha256": _sha256(source),
        "training_input_sha256": _sha256(training_source),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    temporary.replace(destination)
    return {
        "evaluation_scenes": len(admissible),
        "excluded_overlapping_scenes": len(excluded),
        "evaluation_source_groups": len(evaluation_groups),
        "training_source_groups": len(training_groups),
        "source_group_overlap": 0,
        "manifest_sha256": _sha256(destination),
    }


def render_prediction_directory(source: Path, destination: Path) -> dict[str, Any]:
    """Render typed replies after causal inference has completed."""

    destination.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    files = sorted(source.glob("*.json"))
    turns = 0
    for path in files:
        record = json.loads(path.read_text(encoding="utf-8"))
        for turn in record.get("user_message") or []:
            visible_question = str(turn.get("origin_question") or turn.get("prompt") or "")
            plan = plan_visible_turn(visible_question, list(turn.get("option") or []))
            raw = str(turn.get("response") or "")
            rendered, trace = render_ost_response(raw, plan)
            if plan.mode == "typed":
                turn["worldide_typed_response"] = raw
            turn["response"] = rendered
            turn["worldide_render"] = trace
            counts[f"{trace['mode']}:{trace['status']}"] += 1
            turns += 1
        record["worldide_native_rendered"] = True
        target = destination / path.name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)
    return {
        "format": "arr_spatial.worldide_ost_native_render.v1",
        "files": len(files),
        "turns": turns,
        "status_counts": dict(sorted(counts.items())),
        "routing_fields": ["origin_question", "option"],
        "forbidden_routing_fields": ["type", "answer", "score"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--receipt", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path)
    prepare.add_argument("--training-annotation", type=Path)
    render = subparsers.add_parser("render")
    render.add_argument("--input-dir", type=Path, required=True)
    render.add_argument("--output-dir", type=Path, required=True)
    render.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        receipt = prepare_annotation(args.input, args.output)
        if args.manifest is not None:
            if args.training_annotation is None:
                parser.error("--manifest requires --training-annotation")
            receipt["holdout"] = build_scene_disjoint_manifest(
                args.input, args.training_annotation, args.manifest,
            )
    else:
        receipt = render_prediction_directory(args.input_dir, args.output_dir)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
