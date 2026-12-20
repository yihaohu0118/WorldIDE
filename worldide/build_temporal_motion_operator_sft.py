#!/usr/bin/env python3
"""Build benchmark-blind temporal-order and egomotion reader supervision."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .supervision_contract import validate_supervision


FORMAT = "arr_spatial.worldide_temporal_motion_operator_sft.v1"
LETTERS = "ABCD"
DIRECTIONS = ("forward", "backward", "left", "right")


def plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [plain(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable(value: str) -> int:
    return int(hashlib.sha256(value.encode()).hexdigest(), 16)


def image_paths(messages: Any) -> list[str]:
    return [
        str(item["image"])
        for message in plain(messages)
        for item in message.get("content", [])
        if item.get("type") == "image" and item.get("image")
    ]


def option_set(correct: tuple[int, ...], identity: str) -> tuple[list[tuple[int, ...]], str]:
    alternatives = [value for value in itertools.permutations(range(1, len(correct) + 1)) if value != correct]
    alternatives.sort(key=lambda value: stable(identity + ":alt:" + ",".join(map(str, value))))
    options = [correct, *alternatives[:3]]
    options.sort(key=lambda value: stable(identity + ":option:" + ",".join(map(str, value))))
    return options, LETTERS[options.index(correct)]


def temporal_row(row: dict[str, Any]) -> dict[str, Any]:
    paths = image_paths(row["messages"])
    if len(paths) != 32:
        raise ValueError("final task-blind state must expose 32 causal frames")
    context_positions = np.linspace(0, 31, 12, dtype=int).tolist()
    query_positions = [6, 13, 21, 29]
    if set(context_positions) & set(query_positions):
        raise AssertionError("context/query frame positions overlap")
    identity = str(row["state_uid"])
    presentation = sorted(query_positions, key=lambda value: stable(identity + f":present:{value}"))
    chronological_labels = tuple(presentation.index(value) + 1 for value in query_positions)
    options, answer = option_set(chronological_labels, identity)
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "The following context frames come from one causal stream and are shown in source order. "
            "After them, four query frames from the same stream are labeled Frame 1 through Frame 4. "
            "Select the option that orders the query frames by source time."
        ),
        "image": None,
        "image_role": None,
    }]
    content.extend({"type": "image", "image": paths[index], "image_role": "context"} for index in context_positions)
    for label, index in enumerate(presentation, 1):
        content.append({"type": "text", "text": f"Frame {label}:", "image": None, "image_role": None})
        content.append({"type": "image", "image": paths[index], "image_role": "query"})
    rendered = [f"{LETTERS[i]}) " + " -> ".join(f"Frame {x}" for x in value) for i, value in enumerate(options)]
    content.append({
        "type": "text",
        "text": "Options:\n" + "\n".join(rendered) + "\nAnswer with only A, B, C, or D.",
        "image": None,
        "image_role": None,
    })
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": answer, "image": None, "image_role": None}]},
    ]
    return {
        "uid": "temporal-order::" + hashlib.sha256(identity.encode()).hexdigest()[:32],
        "source_uid": str(row["source_video_id"]),
        "physical_scene_key": str(row["physical_scene_key"]),
        "split": str(row["split"]),
        "component": "worldide_reader_temporal_order",
        "target_contract": "general_spatial_operator_choice",
        "reader_operator": "temporal_order",
        "messages": messages,
        "num_images": 16,
        "num_turns": 1,
        "sample_loss_weight": 1.0,
        "supervised_assistant_ordinals": [0],
        "source_certificate_json": json.dumps({
            "state_uid": identity,
            "context_positions": context_positions,
            "query_positions_in_source_order": query_positions,
            "query_positions_in_presentation_order": presentation,
            "correct_label_order": chronological_labels,
        }, sort_keys=True, separators=(",", ":")),
    }


def camera_pose(proposal_json: str) -> tuple[np.ndarray, np.ndarray]:
    operations = json.loads(proposal_json)["operations"]
    cameras = [value for value in operations if value.get("op") == "set_camera_pose"]
    if len(cameras) != 1:
        raise ValueError("workspace proposal must contain exactly one camera pose")
    camera = cameras[0]
    position = np.asarray(camera["camera_world_position_m"], dtype=np.float64)
    rotation = np.asarray(camera["camera_to_world_rotation"], dtype=np.float64).reshape(3, 3)
    if position.shape != (3,) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("invalid source camera pose")
    return position, rotation


def direction(previous: tuple[np.ndarray, np.ndarray], current: tuple[np.ndarray, np.ndarray]) -> tuple[str, list[float]] | None:
    previous_position, previous_rotation = previous
    current_position, _ = current
    local = previous_rotation.T @ (current_position - previous_position)
    right, forward = float(local[0]), float(local[2])
    if math.hypot(right, forward) < 0.1:
        return None
    if abs(right) > abs(forward):
        label = "right" if right >= 0 else "left"
    else:
        label = "forward" if forward >= 0 else "backward"
    return label, [right, forward]


def motion_row(state: dict[str, Any], label: str, displacement: list[float]) -> dict[str, Any]:
    identity = str(state["state_uid"])
    labels = list(DIRECTIONS)
    labels.sort(key=lambda value: stable(identity + ":direction-option:" + value))
    answer = LETTERS[labels.index(label)]
    paths = image_paths(state["messages"])
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "These causal frames end at the current observation. Relative to the camera heading at "
            "the preceding endpoint, which dominant direction did the camera translate?"
        ),
        "image": None,
        "image_role": None,
    }]
    content.extend({"type": "image", "image": path, "image_role": "observation"} for path in paths)
    content.append({
        "type": "text",
        "text": "Options:\n" + "\n".join(f"{LETTERS[i]}) {value}" for i, value in enumerate(labels)) + "\nAnswer with only A, B, C, or D.",
        "image": None,
        "image_role": None,
    })
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": answer, "image": None, "image_role": None}]},
    ]
    return {
        "uid": "motion-direction::" + hashlib.sha256(identity.encode()).hexdigest()[:32],
        "source_uid": str(state["source_video_id"]),
        "physical_scene_key": str(state["physical_scene_key"]),
        "split": str(state["split"]),
        "component": "worldide_reader_motion_direction",
        "target_contract": "general_spatial_operator_choice",
        "reader_operator": "motion_direction",
        "messages": messages,
        "num_images": len(paths),
        "num_turns": 1,
        "sample_loss_weight": 1.0,
        "supervised_assistant_ordinals": [0],
        "source_certificate_json": json.dumps({
            "state_uid": identity,
            "right_forward_displacement_m": displacement,
            "direction": label,
            "minimum_translation_m": 0.1,
        }, sort_keys=True, separators=(",", ":")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--parent-report", type=Path, required=True)
    parser.add_argument("--parent-media-ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    parent = json.loads(args.parent_report.read_text())
    if (
        parent.get("format") != "arr_spatial.worldide_taskblind_state_data.v3"
        or parent.get("status") != "DATA_READY"
        or parent.get("benchmark_fields_read") is not False
    ):
        raise ValueError("task-blind parent did not pass its data contract")
    parent_media = json.loads(args.parent_media_ready.read_text())
    if parent_media.get("status") != "complete" or parent_media.get("decode_errors") != 0:
        raise ValueError("task-blind parent media did not pass complete decoding")

    all_rows = []
    source_hashes = {}
    for split in ("train", "validation"):
        states_path = args.states / f"observation_states_{split}.parquet"
        proposals_path = args.proposals / f"proposals_{split}.parquet"
        states = pd.read_parquet(states_path)
        proposals = pd.read_parquet(proposals_path)
        if set(states["split"]) != {split} or set(proposals["split"]) != {split}:
            raise ValueError("operator source split changed")
        state_by_uid = {str(row["state_uid"]): plain(row) for row in states.to_dict("records")}

        final_states = states[states["endpoint_turn"] == 4]
        temporal = [temporal_row(plain(row)) for row in final_states.to_dict("records")]
        motion_candidates: list[dict[str, Any]] = []
        for _, group in proposals.groupby("source_id"):
            previous = None
            for proposal in group.sort_values("target_turn").to_dict("records"):
                pose = camera_pose(str(proposal["proposal_json"]))
                if previous is not None:
                    value = direction(previous, pose)
                    if value is not None:
                        label, displacement = value
                        motion_candidates.append(motion_row(state_by_uid[str(proposal["state_uid"])], label, displacement))
                previous = pose
        by_label = {label: [row for row in motion_candidates if json.loads(row["source_certificate_json"])["direction"] == label] for label in DIRECTIONS}
        minimum = min(len(values) for values in by_label.values())
        motion = []
        for label, values in by_label.items():
            values.sort(key=lambda row: stable(row["uid"] + ":balance"))
            motion.extend(values[:minimum])
        all_rows.extend(temporal)
        all_rows.extend(motion)
        source_hashes[states_path.name] = sha256(states_path)
        source_hashes[proposals_path.name] = sha256(proposals_path)

    for record in all_rows:
        validate_supervision(record)
    frame = pd.DataFrame(all_rows)
    if frame["uid"].nunique() != len(frame):
        raise ValueError("operator supervision identity collision")
    media = {
        path
        for messages in frame["messages"]
        for path in image_paths(messages)
    }
    missing_media = sorted(path for path in media if not Path(path).is_file())
    if missing_media:
        raise FileNotFoundError(f"operator media missing: {missing_media[:3]}")
    if len(media) > int(parent_media["unique_media"]):
        raise ValueError("operator media exceeds decoded parent population")
    train_scenes = set(frame.loc[frame.split == "train", "physical_scene_key"])
    validation_scenes = set(frame.loc[frame.split == "validation", "physical_scene_key"])
    if train_scenes & validation_scenes:
        raise ValueError("operator supervision physical-source leakage")
    args.output.mkdir(parents=True)
    hashes = {}
    for split in ("train", "validation"):
        path = args.output / f"{split}.parquet"
        frame[frame.split == split].to_parquet(path, index=False, compression="zstd", use_dictionary=False, write_statistics=False)
        hashes[path.name] = sha256(path)
    report = {
        "format": FORMAT,
        "status": "DATA_READY",
        "scientific_question_ids": ["SQ2", "SQ3"],
        "falsifiable_prediction": "Source-time ordering and reference-frame motion supervision improve the corresponding general reader operations without changing state formation.",
        "controlled_intervention": "Source videos, fixed task-blind causal frames and physical split are inherited unchanged; targets are deterministic functions of source timestamps and camera trajectories.",
        "promote_observation": "A fixed-mass reader intervention improves held-out temporal-order and motion-direction gates and transfers without lowering OST or UCS.",
        "reject_observation": "The reader gates fail or apparent transfer requires benchmark-specific routing or matched native regression.",
        "rows": len(frame),
        "rows_by_split": frame.split.value_counts().to_dict(),
        "rows_by_operator": frame.reader_operator.value_counts().to_dict(),
        "motion_labels_by_split": {
            split: Counter(
                json.loads(value)["direction"]
                for value in frame.loc[(frame.split == split) & (frame.reader_operator == "motion_direction"), "source_certificate_json"]
            )
            for split in ("train", "validation")
        },
        "train_physical_scenes": len(train_scenes),
        "validation_physical_scenes": len(validation_scenes),
        "physical_scene_overlap": 0,
        "benchmark_inputs_predictions_or_scores_read": False,
        "benchmark_identity_visible_to_model": False,
        "targets": ["source chronological permutation", "dominant previous-camera-frame translation direction"],
        "source_hashes": source_hashes,
        "parent_report_sha256": sha256(args.parent_report),
        "parent_media_ready_sha256": sha256(args.parent_media_ready),
        "unique_media": len(media),
        "all_media_exist": True,
        "media_decode_inherited_from_parent": True,
        "output_hashes": hashes,
    }
    (args.output / "REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.output / "MEDIA_DECODE_READY.json").write_text(json.dumps({
        "format": "arr_spatial.worldide_temporal_motion_media_ready.v1",
        "status": "MEDIA_DECODE_READY",
        "unique_media": len(media),
        "decode_errors": 0,
        "parent_media_ready_sha256": sha256(args.parent_media_ready),
        "parent_media_manifest_sha256": parent_media["media_manifest_sha256"],
        "train_sha256": hashes["train.parquet"],
        "validation_sha256": hashes["validation.parquet"],
    }, indent=2, sort_keys=True) + "\n")
    (args.output / "DATA_READY").write_text("ok\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
