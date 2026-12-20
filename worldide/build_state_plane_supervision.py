#!/usr/bin/env python3
"""Build query-independent continuous and event State Plane supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


FORMAT = "arr_spatial.worldide_state_plane_supervision.v1"
DISTANCE = "source_verified_arkit_object_plain_object_horizontal_distance"
BEARING = "source_verified_arkit_object_plain_object_signed_bearing"
CLOSEST = "source_verified_arkit_object_temporal_closest_chunk"
LEFT = "source_verified_arkit_object_temporal_extreme_left_chunk"
RIGHT = "source_verified_arkit_object_temporal_extreme_right_chunk"


def plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [plain(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def certificate(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(str(row["object_metric_temporal_certificate"]))


def rebase(path: str, old: Path, new: Path) -> str:
    source = Path(path)
    if source.is_file():
        return str(source)
    try:
        candidate = new / source.relative_to(old)
    except ValueError as error:
        raise FileNotFoundError(source) from error
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise FileNotFoundError(candidate)
    return str(candidate)


def turn_images(messages: Any, old: Path, new: Path) -> list[list[str]]:
    groups = []
    for message in plain(messages):
        if message.get("role") != "user":
            continue
        paths = [
            rebase(str(item["image"]), old, new)
            for item in message.get("content", [])
            if item.get("type") == "image" and item.get("image")
        ]
        if paths:
            groups.append(paths)
    if len(groups) != 4 or any(len(paths) != 4 for paths in groups):
        raise ValueError("state source must contain four four-image causal chunks")
    return groups


def generic_messages(groups: list[list[str]], turn: int) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "Encode the query-independent spatial State Plane for this causal history. "
            "Preserve continuous geometry, entity identity, time, provenance and the "
            "current camera reference frame. Do not answer a downstream question."
        ),
        "image": None,
    }]
    for index, paths in enumerate(groups[:turn], start=1):
        content.append({"type": "text", "text": f"Observation chunk {index}:", "image": None})
        content.extend({"type": "image", "image": path, "image_role": "observation"}
                       for path in paths)
    return [{"role": "user", "content": content}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--old-media-prefix", type=Path, required=True)
    parser.add_argument("--new-media-prefix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-sources", type=int, default=212)
    parser.add_argument("--decode-media", action="store_true")
    parser.add_argument("--legacy-development-only", action="store_true")
    args = parser.parse_args()
    if not args.legacy_development_only:
        raise ValueError(
            "The legacy projected answers lose bearing sign and split by source UID. "
            "Use worldide.compile_release_state_data with raw geometry and physical-video isolation."
        )
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    source = pd.read_parquet(args.source)
    expected = {DISTANCE: 1060, BEARING: 1060, CLOSEST: 1060, LEFT: 539, RIGHT: 521}
    if source["component"].value_counts().to_dict() != expected:
        raise ValueError("object metric/temporal source distribution changed")
    rows = [plain(row) for row in source.to_dict("records")]
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        uid = str(row["source_uid"])
        component = str(row["component"])
        if component in grouped.setdefault(uid, {}):
            raise ValueError("duplicate state source component")
        grouped[uid][component] = row
    if len(grouped) != 1060:
        raise ValueError("state source count changed")

    required = {DISTANCE, BEARING, CLOSEST}
    valid_sources = []
    dropped = []
    prepared: dict[str, tuple[list[list[str]], list[float], list[float]]] = {}
    for uid, components in grouped.items():
        if not required <= set(components):
            raise ValueError("state source lacks a required family")
        try:
            distance_groups = turn_images(components[DISTANCE]["messages"], args.old_media_prefix,
                                          args.new_media_prefix)
            bearing_groups = turn_images(components[BEARING]["messages"], args.old_media_prefix,
                                         args.new_media_prefix)
        except FileNotFoundError as error:
            dropped.append({"source_uid": uid, "missing_media": str(error)})
            continue
        if distance_groups != bearing_groups:
            raise ValueError("metric tracks use different causal observations")
        distances = [float(value) for value in certificate(components[DISTANCE])["plain_numeric_targets"]]
        bearings = [float(value) for value in certificate(components[BEARING])["plain_numeric_targets"]]
        if len(distances) != 4 or len(bearings) != 4:
            raise ValueError("continuous state target length changed")
        prepared[uid] = (distance_groups, distances, bearings)
        valid_sources.append(uid)
    if len(dropped) > 3 or len(valid_sources) < 1057:
        raise ValueError(f"unexpected State Plane media loss: {len(dropped)} sources")

    labels = sorted({certificate(grouped[uid][CLOSEST])["object_label"] for uid in valid_sources})
    label_to_index = {label: index for index, label in enumerate(labels)}
    ordered_sources = sorted(valid_sources, key=lambda uid: hashlib.sha256(
        f"worldide-state-split-v1:{uid}".encode()).hexdigest())
    validation = set(ordered_sources[:args.validation_sources])
    records = []
    media: set[Path] = set()
    for uid in ordered_sources:
        components = grouped[uid]
        groups, distances, bearings = prepared[uid]
        close = certificate(components[CLOSEST])
        left = certificate(components[LEFT])["answer_chunk"] if LEFT in components else -1
        right = certificate(components[RIGHT])["answer_chunk"] if RIGHT in components else -1
        label = str(close["object_label"])
        split = "validation" if uid in validation else "train"
        for turn in range(1, 5):
            distance = distances[turn - 1]
            bearing = bearings[turn - 1]
            radians = math.radians(bearing)
            right_m = distance * math.sin(radians)
            forward_m = distance * math.cos(radians)
            final = turn == 4
            messages = generic_messages(groups, turn)
            paths = [Path(item["image"]) for message in messages
                     for item in message["content"] if item.get("type") == "image"]
            media.update(paths)
            provenance = {
                "format": FORMAT,
                "source_uid": uid,
                "source_gt": "official_arkitscenes_camera_trajectory_plus_aligned_object_center",
                "reference_frame": "camera_at_endpoint",
                "endpoint_turn": turn,
                "object_uid": close["object_uid"],
                "distance_parent_uid": certificate(components[DISTANCE])["parent_uid"],
                "bearing_parent_uid": certificate(components[BEARING])["parent_uid"],
                "benchmark_fields_read": False,
                "teacher_completion": False,
            }
            records.append({
                "uid": f"state-plane::{uid}::{turn}",
                "split": split,
                "source_uid": uid,
                "source_group_sha256": str(components[DISTANCE]["source_group_sha256"]),
                "endpoint_turn": turn,
                "entity_label": label,
                "entity_label_index": label_to_index[label],
                "messages": messages,
                "num_images": len(paths),
                "state_target": [right_m, forward_m, distance, math.sin(radians), math.cos(radians)],
                "state_target_names": ["right_m", "forward_m", "distance_m", "bearing_sin", "bearing_cos"],
                "event_target": [label_to_index[label], int(close["answer_chunk"]), int(left), int(right)],
                "event_mask": [1, int(final), int(final and left > 0), int(final and right > 0)],
                "reference_frame": "camera_at_endpoint",
                "sample_loss_weight": 1.0,
                "state_plane_certificate": json.dumps(provenance, sort_keys=True, separators=(",", ":")),
            })
    frame = pd.DataFrame.from_records(records)
    if frame["uid"].nunique() != len(frame):
        raise ValueError("duplicate State Plane endpoint")
    train_sources = set(frame.loc[frame.split == "train", "source_uid"])
    validation_sources = set(frame.loc[frame.split == "validation", "source_uid"])
    if train_sources & validation_sources:
        raise ValueError("State Plane source leakage")

    decoded = 0
    if args.decode_media:
        for path in sorted(media):
            with Image.open(path) as image:
                image.convert("RGB").load()
            decoded += 1
    args.output_dir.mkdir(parents=True)
    for split in ("train", "validation"):
        frame[frame.split == split].to_parquet(args.output_dir / f"{split}.parquet", index=False)
    vocab = args.output_dir / "entity_labels.json"
    vocab.write_text(json.dumps({"labels": labels}, indent=2) + "\n")
    report = {
        "format": FORMAT,
        "status": "DATA_READY",
        "scientific_question_id": "SQ1",
        "falsifiable_prediction": (
            "A separate continuous State Plane trained on query-independent causal prefixes "
            "supports source-bound geometry and event execution without answer-format interference."
        ),
        "controlled_intervention": (
            "The encoder sees the same causal images and one generic state instruction. Original "
            "questions, options and assistant answers are excluded; targets come from source geometry."
        ),
        "promote_observation": (
            "Source-disjoint continuous and event heads beat deranged-state controls while the "
            "native preservation reader remains unchanged."
        ),
        "reject_observation": "State heads fail source-disjoint execution or ignore source identity.",
        "source_rows": len(source),
        "source_count": len(valid_sources),
        "dropped_sources": dropped,
        "train_sources": len(train_sources),
        "validation_sources": len(validation_sources),
        "train_endpoints": int((frame.split == "train").sum()),
        "validation_endpoints": int((frame.split == "validation").sum()),
        "source_overlap": len(train_sources & validation_sources),
        "entity_labels": len(labels),
        "unique_media": len(media),
        "decoded_media": decoded,
        "media_decode_ok": args.decode_media and decoded == len(media),
        "benchmark_inputs_read": False,
        "benchmark_predictions_or_scores_read": False,
        "questions_options_answers_in_encoder_input": False,
        "source_sha256": sha256(args.source),
        "train_sha256": sha256(args.output_dir / "train.parquet"),
        "validation_sha256": sha256(args.output_dir / "validation.parquet"),
        "vocab_sha256": sha256(vocab),
    }
    (args.output_dir / "REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "DATA_READY").write_text("ok\n")
    if report["media_decode_ok"]:
        (args.output_dir / "MEDIA_DECODE_READY").write_text("ok\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
