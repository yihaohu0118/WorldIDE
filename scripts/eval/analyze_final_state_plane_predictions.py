#!/usr/bin/env python3
"""Summarize final State Plane predictions at query, endpoint, and source levels."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable


CONTENT_OPERATORS = {
    "distance",
    "bearing",
    "signed_sector",
    "within_distance",
    "entity_category",
    "closest_turn",
    "extreme_left_turn",
    "extreme_right_turn",
}

PRIMITIVE_OPERATORS = {
    "distance",
    "bearing",
    "entity_category",
    "closest_turn",
    "extreme_left_turn",
    "extreme_right_turn",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def percent(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator


def source_id(state_uid: str) -> str:
    parts = state_uid.split("::")
    if len(parts) != 3 or parts[0] != "state-plane" or len(parts[1]) != 64:
        raise ValueError(f"unexpected state UID: {state_uid}")
    return parts[1]


def summarize(rows: list[dict]) -> dict:
    correct = sum(bool(row["correct_state_correct"]) for row in rows)
    wrong = sum(bool(row["deranged_state_correct"]) for row in rows)
    return {
        "queries": len(rows),
        "correct_source_accuracy_percent": percent(correct, len(rows)),
        "wrong_source_accuracy_percent": percent(wrong, len(rows)),
        "paired_gap_points": percent(correct - wrong, len(rows)),
    }


def endpoint_joint(rows: Iterable[dict], operators: set[str]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["operator"] in operators:
            grouped[row["state_uid"]].append(row)
    if not grouped:
        raise ValueError("no endpoint rows selected")
    correct = sum(all(item["correct_state_correct"] for item in group) for group in grouped.values())
    wrong = sum(all(item["deranged_state_correct"] for item in group) for group in grouped.values())
    return {
        "endpoints": len(grouped),
        "correct_source_all_correct_percent": percent(correct, len(grouped)),
        "wrong_source_all_correct_percent": percent(wrong, len(grouped)),
    }


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = round(probability * (len(ordered) - 1))
    return ordered[index]


def cluster_bootstrap(rows: list[dict], *, seed: int, resamples: int) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[source_id(row["state_uid"])].append(row)
    sources = sorted(grouped)
    rng = random.Random(seed)
    correct_values = []
    wrong_values = []
    gap_values = []
    for _ in range(resamples):
        sample = [rng.choice(sources) for _ in sources]
        selected = [row for source in sample for row in grouped[source]]
        unit = summarize(selected)
        correct_values.append(unit["correct_source_accuracy_percent"])
        wrong_values.append(unit["wrong_source_accuracy_percent"])
        gap_values.append(unit["paired_gap_points"])
    interval = lambda values: [percentile(values, 0.025), percentile(values, 0.975)]
    return {
        "cluster_unit": "held-out object-track source",
        "clusters": len(sources),
        "resamples": resamples,
        "seed": seed,
        "correct_source_accuracy_ci95_percent": interval(correct_values),
        "wrong_source_accuracy_ci95_percent": interval(wrong_values),
        "paired_gap_ci95_points": interval(gap_values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()

    report = json.loads(args.input.read_text(encoding="utf-8"))
    if report.get("format") != "arr_spatial.worldide_state_query_execution.v1":
        raise ValueError("unexpected query execution format")
    rows = report["details"]
    if len(rows) != 5512 or len({row["state_uid"] for row in rows}) != 848:
        raise ValueError("final State Plane coverage changed")

    by_operator = {}
    for operator in sorted({row["operator"] for row in rows}):
        by_operator[operator] = summarize([row for row in rows if row["operator"] == operator])

    content = [row for row in rows if row["operator"] in CONTENT_OPERATORS]
    if len(content) != 4664:
        raise ValueError("content-query coverage changed")
    output = {
        "format": "arr_spatial.final_state_plane_breakdown.v1",
        "status": "complete",
        "source_execution_sha256": sha256(args.input),
        "source_execution_format": report["format"],
        "content_definition": "all evaluated queries except immutable-metadata turn_index",
        "primitive_definition": "distance, bearing, entity category, and available event heads; derived sector and threshold queries omitted",
        "overall": summarize(rows),
        "content_only": summarize(content),
        "by_operator": by_operator,
        "endpoint_joint_content": endpoint_joint(rows, CONTENT_OPERATORS),
        "endpoint_joint_primitive": endpoint_joint(rows, PRIMITIVE_OPERATORS),
        "content_source_cluster_bootstrap": cluster_bootstrap(
            content, seed=args.seed, resamples=args.resamples
        ),
        "claim_boundary": (
            "Descriptive reanalysis of archived selected-WorldIDE State Plane predictions. "
            "Intervals resample held-out object-track sources and do not measure training-seed variation."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
