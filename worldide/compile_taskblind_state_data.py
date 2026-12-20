#!/usr/bin/env python3
"""Compile task-blind multi-entity ARKit states on one fixed causal frame schedule."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .compile_release_state_data import sha
from .release_data_contract import plain, scene_key, sector, stable


FORMAT = "arr_spatial.worldide_taskblind_state_data.v3"
FRAME_INDICES = tuple(range(3, 128, 4))
TURN_ENDPOINTS = (31, 63, 95, 127)
EXCLUDED_LABELS = {"wall", "floor", "ceiling", "unknown", "misc", "other", "object"}


@dataclass(frozen=True)
class ObjectBox:
    uid: str
    label: str
    center: np.ndarray
    corners: np.ndarray


def normalize_label(value: Any) -> str:
    text = re.sub(r"[_-]+", " ", str(value or "").strip().casefold())
    return re.sub(r"\s+", " ", text)


def parse_box(entry: dict[str, Any]) -> ObjectBox | None:
    label = normalize_label(entry.get("label"))
    if not label or label in EXCLUDED_LABELS:
        return None
    raw = ((entry.get("segments") or {}).get("obbAligned") or {})
    try:
        center = np.asarray(raw["centroid"], dtype=np.float64).reshape(3)
        lengths = np.asarray(raw["axesLengths"], dtype=np.float64).reshape(3)
        rotation = np.asarray(raw["normalizedAxes"], dtype=np.float64).reshape(3, 3)
    except (KeyError, TypeError, ValueError):
        return None
    attributes = ((entry.get("attributes") or {}).get("attributes") or {})
    if str(attributes.get("occlusion") or "") not in {"", "0~20%", "0-20%", "0%"}:
        return None
    if str(attributes.get("incompleteness") or "") not in {
        "", "0~20%", "0-20%", "0%", "20%~50%", "20-50%",
    }:
        return None
    if (not np.isfinite(center).all() or not np.isfinite(lengths).all()
            or not np.isfinite(rotation).all() or float(lengths.min()) <= 0.03
            or float(lengths.max()) > 8.0
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-2)):
        return None
    signs = np.asarray([[x, y, z] for x in (-1.0, 1.0)
                        for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    corners = (rotation.T @ (signs * (lengths / 2.0)).T).T + center
    return ObjectBox(str(entry.get("uid") or ""), label, center, corners)


def axis_angle_matrix(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    x, y, z = axis
    cross = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def load_poses(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 7 or len(values) < 32:
        raise ValueError(f"invalid trajectory: {path}")
    times = values[:, 0]
    poses = []
    for row in values:
        camera_to_world_rotation = axis_angle_matrix(row[1:4]).T
        camera_center = -(camera_to_world_rotation @ row[4:7])
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = camera_to_world_rotation
        pose[:3, 3] = camera_center
        poses.append(pose)
    keep = np.concatenate(([True], np.diff(times) > 0.0))
    return times[keep], np.stack(poses)[keep]


def uniform_pose_indices(times: np.ndarray) -> np.ndarray:
    requested = np.linspace(float(times[0]), float(times[-1]), 128)
    right = np.clip(np.searchsorted(times, requested, side="left"), 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    return np.where(np.abs(times[left] - requested) <= np.abs(times[right] - requested),
                    left, right).astype(np.int64)


def camera_coordinates(pose: np.ndarray, point: np.ndarray) -> np.ndarray:
    return pose[:3, :3].T @ (point - pose[:3, 3])


def visible(pose: np.ndarray, box: ObjectBox) -> bool:
    center = camera_coordinates(pose, box.center)
    if center[2] <= 0.25 or np.linalg.norm(center) > 9.0:
        return False
    if abs(center[0] / center[2]) > 0.72 or abs(center[1] / center[2]) > 0.62:
        return False
    corners = (pose[:3, :3].T @ (box.corners - pose[:3, 3]).T).T
    front = corners[:, 2] > 0.10
    if int(front.sum()) < 4:
        return False
    projected = corners[front, :2] / corners[front, 2:3]
    return float(np.max(np.ptp(projected, axis=0))) >= 0.10


def messages(paths: list[str], turn: int) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{
        "type": "text", "image": None,
        "text": (
            "Encode the persistent spatial state of this causal observation history. "
            "Preserve entity geometry, time, provenance and the endpoint camera frame. "
            "Do not answer a downstream question."
        ),
    }]
    for index in range(turn):
        content.append({"type": "text", "image": None,
                        "text": f"Task-blind observation block {index + 1}:"})
        content.extend({"type": "image", "image": path, "image_role": "observation"}
                       for path in paths[index * 8:(index + 1) * 8])
    return [{"role": "user", "content": content}]


def decode_video(video: Path, output: Path) -> tuple[list[str], list[str]]:
    output.mkdir(parents=True, exist_ok=False)
    capture = cv2.VideoCapture(str(video))
    paths, hashes = [], []
    selected = set(FRAME_INDICES)
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index in selected:
            path = output / f"{index:03d}.jpg"
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise IOError(path)
            paths.append(str(path)); hashes.append(sha(path))
        index += 1
    capture.release()
    if index != 128 or len(paths) != len(FRAME_INDICES):
        raise ValueError(f"video frame contract changed: {video} frames={index}")
    return paths, hashes


def reuse_decoded_video(output: Path) -> tuple[list[str], list[str]]:
    paths = [output / f"{index:03d}.jpg" for index in FRAME_INDICES]
    unexpected = [path for path in output.glob("*") if path not in set(paths)]
    if unexpected or any(not path.is_file() or path.stat().st_size == 0 for path in paths):
        raise ValueError(f"incomplete resumed task-blind media: {output}")
    return [str(path) for path in paths], [sha(path) for path in paths]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def compile_data(bearing: Path, video_root: Path, trajectory_manifest: Path,
                 annotation_manifest: Path, source_split: Path, native_train: Path,
                 output: Path, workers: int, resume_decoded_media: bool = False) -> dict[str, Any]:
    if output.exists() and not resume_decoded_media:
        raise FileExistsError(output)
    if output.exists():
        if any(path.is_file() for path in output.iterdir()) or not (output / "media").is_dir():
            raise ValueError("resume accepts only a failed media-only v3 directory")
    split = load_json(source_split)
    if split.get("format") != "arr_spatial.worldide_joint_source_split.v2":
        raise ValueError("v3 must reuse the frozen physical-source split")
    held = set(split["validation_scene_keys"])
    bearing_rows = pd.read_parquet(bearing).to_dict("records")
    videos: dict[str, dict[str, Any]] = {}
    selected_objects: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in bearing_rows:
        cert = json.loads(row["persistent_object_bearing_certificate"])
        video_id = str(cert["source_video_id"])
        contract = videos.setdefault(video_id, {
            "video_sha256": cert["source_video_sha256"],
            "trajectory_sha256": cert["source_trajectory_sha256"],
        })
        if contract != {"video_sha256": cert["source_video_sha256"],
                        "trajectory_sha256": cert["source_trajectory_sha256"]}:
            raise ValueError("one video has conflicting source certificates")
        selected_objects[video_id][str(cert["object_uid"])] = {
            "label": normalize_label(cert["object_label"]),
            "center": np.asarray(cert["object_center_world"], dtype=np.float64),
        }
    trajectories = load_json(trajectory_manifest)
    annotations = load_json(annotation_manifest)
    if trajectories.get("official_source") is not True or annotations.get("official_source") is not True:
        raise ValueError("v3 requires official trajectory and annotation manifests")
    trajectory_rows = {str(row["video_id"]): row for row in trajectories["rows"]}
    annotation_rows = {str(row["video_id"]): row for row in annotations["rows"]}
    if set(videos) - set(trajectory_rows) or set(videos) - set(annotation_rows):
        raise ValueError("source manifests do not cover the selected videos")

    output.mkdir(parents=True, exist_ok=resume_decoded_media)
    media_root = output / "media"
    media_root.mkdir(exist_ok=resume_decoded_media)
    decoded: dict[str, tuple[list[str], list[str]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for video_id, contract in videos.items():
            video = video_root / f"{video_id}_128f.mp4"
            if sha(video) != contract["video_sha256"]:
                raise ValueError(f"video hash drift: {video_id}")
            operation = reuse_decoded_video if resume_decoded_media else decode_video
            if resume_decoded_media:
                futures[pool.submit(operation, media_root / video_id)] = video_id
            else:
                futures[pool.submit(operation, video, media_root / video_id)] = video_id
        for count, future in enumerate(as_completed(futures), 1):
            video_id = futures[future]
            decoded[video_id] = future.result()
            if count % 50 == 0:
                print(f"[taskblind-v3] decoded {count}/{len(futures)}", flush=True)

    states, relations, queries = [], [], []
    stats = Counter(); per_state_entities = Counter(); per_state_queries = Counter()
    for video_id in sorted(videos):
        contract = videos[video_id]
        trajectory_row = trajectory_rows[video_id]
        annotation_row = annotation_rows[video_id]
        trajectory = trajectory_manifest.parent / trajectory_row["trajectory"]
        annotation = annotation_manifest.parent / annotation_row["annotation"]
        if sha(trajectory) != contract["trajectory_sha256"]:
            raise ValueError(f"trajectory source hash drift: {video_id}")
        times, all_poses = load_poses(trajectory)
        poses = all_poses[uniform_pose_indices(times)]
        raw_annotation = load_json(annotation)
        raw_by_uid = {str(entry.get("uid") or ""): entry
                      for entry in raw_annotation.get("data", [])}
        for object_uid, expected in selected_objects[video_id].items():
            entry = raw_by_uid.get(object_uid)
            raw = (((entry or {}).get("segments") or {}).get("obbAligned") or {})
            center = np.asarray(raw.get("centroid") or [], dtype=np.float64)
            if (entry is None or normalize_label(entry.get("label")) != expected["label"]
                    or center.shape != (3,) or not np.allclose(center, expected["center"], atol=1e-7)):
                raise ValueError(f"annotation revision changes a selected source object: {video_id}:{object_uid}")
        boxes = [box for entry in raw_annotation.get("data", [])
                 if (box := parse_box(entry)) is not None]
        paths, hashes = decoded[video_id]
        first_seen: dict[str, int] = {}
        last_seen: dict[str, int] = {}
        scene = scene_key(video_id)
        subset = "validation" if scene in held else "train"
        for turn, endpoint in enumerate(TURN_ENDPOINTS, 1):
            block_indices = FRAME_INDICES[(turn - 1) * 8:turn * 8]
            for frame_index in block_indices:
                for box in boxes:
                    if visible(poses[frame_index], box):
                        first_seen.setdefault(box.uid, turn)
                        last_seen[box.uid] = turn
            eligible = [box for box in boxes if box.uid in first_seen]
            counts = Counter(box.label for box in eligible)
            unique = [box for box in eligible if counts[box.label] == 1]
            stats["ambiguous_entities_excluded"] += len(eligible) - len(unique)
            state_uid = f"taskblind-v3::{video_id}::{turn}"
            prefix_paths = paths[:turn * 8]
            prefix_hashes = hashes[:turn * 8]
            states.append({
                "state_uid": state_uid, "physical_scene_key": scene, "source_video_id": video_id,
                "split": subset, "endpoint_turn": turn, "endpoint_frame_index": endpoint,
                "frame_indices": list(FRAME_INDICES[:turn * 8]),
                "source_frame_sha256": prefix_hashes, "messages": messages(prefix_paths, turn),
                "num_images": len(prefix_paths), "reference_frame": "camera_at_endpoint",
                "observation_policy": "fixed_32_of_128_causal_eight_per_turn",
                "entity_or_query_used_for_frame_selection": False,
            })
            state_relations = []
            for box in unique:
                xyz = camera_coordinates(poses[endpoint], box.center)
                x, _, z = map(float, xyz); distance = math.hypot(x, z)
                signed = math.degrees(math.atan2(x, z)); radians = math.radians(signed)
                currently_visible = visible(poses[endpoint], box)
                uid = f"taskblind-relation-v3::{video_id}::{turn}::{box.uid}"
                record = {
                    "uid": uid, "state_uid": state_uid, "physical_scene_key": scene,
                    "source_video_id": video_id, "split": subset,
                    "entity_uid_provenance_only": box.uid, "reader_entity_label": box.label,
                    "target": [x, z, distance, math.sin(radians), math.cos(radians)],
                    "target_names": ["right_m", "forward_m", "distance_m", "bearing_sin", "bearing_cos"],
                    "signed_bearing_degrees": signed, "reference_frame": "camera_at_endpoint",
                    "first_seen_turn": first_seen[box.uid], "last_seen_turn": last_seen[box.uid],
                    "currently_visible": currently_visible,
                    "source_gt": "official ARKit trajectory plus aligned OBB",
                }
                relations.append(record); state_relations.append(record)
            if state_relations:
                weight = 1.0 / len(state_relations)
                for record in state_relations: record["state_loss_weight"] = weight
            per_state_entities[len(state_relations)] += 1

            state_queries = []
            for relation in state_relations:
                threshold = (0.5, 1.0, 2.0, 3.0, 5.0)[int(stable(relation["uid"] + ":threshold")[:8], 16) % 5]
                target = relation["target"]
                values = [
                    ("distance", [relation["reader_entity_label"]], target[2]),
                    ("bearing", [relation["reader_entity_label"]], relation["signed_bearing_degrees"]),
                    ("signed_sector", [relation["reader_entity_label"]], sector(relation["signed_bearing_degrees"])),
                    ("within_distance", [relation["reader_entity_label"], threshold], target[2] <= threshold),
                    ("currently_visible", [relation["reader_entity_label"]], relation["currently_visible"]),
                    ("first_seen_turn", [relation["reader_entity_label"]], relation["first_seen_turn"]),
                    ("last_seen_turn", [relation["reader_entity_label"]], relation["last_seen_turn"]),
                ]
                for operator, arguments, value in values:
                    state_queries.append({"uid": relation["uid"] + "::" + operator,
                                          "state_uid": state_uid, "physical_scene_key": scene,
                                          "split": subset, "operator": operator,
                                          "arguments_json": json.dumps(arguments),
                                          "target_json": json.dumps(value), "query_family": "entity"})
            pairs = list(itertools.combinations(state_relations, 2))
            pairs.sort(key=lambda pair: stable(state_uid + ":" + pair[0]["uid"] + ":" + pair[1]["uid"]))
            for left, right in pairs[:6]:
                lx, lz, ld = map(float, left["target"][:3]); rx, rz, rd = map(float, right["target"][:3])
                names = [left["reader_entity_label"], right["reader_entity_label"]]
                pair_id = stable(state_uid + ":" + ":".join(names))[:24]
                values = [("between_distance", names, math.hypot(lx - rx, lz - rz)),
                          ("left_of", names, lx < rx), ("nearer_to_camera", names, ld < rd)]
                for operator, arguments, value in values:
                    state_queries.append({"uid": f"taskblind-pair-v3::{pair_id}::{operator}",
                                          "state_uid": state_uid, "physical_scene_key": scene,
                                          "split": subset, "operator": operator,
                                          "arguments_json": json.dumps(arguments),
                                          "target_json": json.dumps(value), "query_family": "pair"})
            if state_queries:
                weight = 1.0 / len(state_queries)
                for query in state_queries: query["query_loss_weight"] = weight
            queries.extend(state_queries); per_state_queries[len(state_queries)] += 1
            stats["states_with_multiple_entities"] += len(state_relations) >= 2

    state_frame = pd.DataFrame(states)
    relation_frame = pd.DataFrame(relations)
    query_frame = pd.DataFrame(queries)
    if state_frame.state_uid.nunique() != len(state_frame) or relation_frame.uid.nunique() != len(relation_frame):
        raise ValueError("v3 state or relation identity collision")
    if not all(abs(value - 1.0) < 1e-8 for value in relation_frame.groupby("state_uid").state_loss_weight.sum()):
        raise ValueError("v3 state mass is not normalized")
    if not all(abs(value - 1.0) < 1e-8 for value in query_frame.groupby("state_uid").query_loss_weight.sum()):
        raise ValueError("v3 query mass is not normalized")
    train_scenes = set(state_frame.loc[state_frame.split == "train", "physical_scene_key"])
    val_scenes = set(state_frame.loc[state_frame.split == "validation", "physical_scene_key"])
    if train_scenes & val_scenes or val_scenes - held:
        raise ValueError("v3 physical-source leakage")
    for name, frame in (("observation_states", state_frame), ("relations", relation_frame),
                        ("queries", query_frame)):
        for subset in ("train", "validation"):
            frame[frame.split == subset].to_parquet(output / f"{name}_{subset}.parquet", index=False)
    media_paths = [path for paths, _ in decoded.values() for path in paths]
    report = {
        "format": FORMAT, "status": "DATA_READY", "final_method_data_ready": True,
        "primary_scientific_question_id": "SQ1",
        "falsifiable_prediction": "One fixed task-blind causal packet supports multiple entity and operator readouts on unseen physical videos.",
        "controlled_intervention": "All entities and operators at an endpoint reuse exactly the same video-selected frame indices; no entity, query, answer, category or score affects access.",
        "promote_observation": "A shared state improves signed geometry and paired relation execution over direct language generation and source derangement without native-reader regression.",
        "reject_observation": "The shared state fails unseen-video execution, ignores source identity or only learns output serialization.",
        "source_videos": len(videos), "validation_videos": len(val_scenes),
        "train_videos": len(train_scenes), "physical_source_overlap": 0,
        "fixed_frame_indices": list(FRAME_INDICES), "turn_endpoints": list(TURN_ENDPOINTS),
        "observation_policy": "fixed_32_of_128_causal_eight_per_turn",
        "query_independent_observation_access": True,
        "states": state_frame.split.value_counts().to_dict(),
        "relations": relation_frame.split.value_counts().to_dict(),
        "queries": query_frame.split.value_counts().to_dict(),
        "states_with_multiple_entities": int(stats["states_with_multiple_entities"]),
        "entity_count_distribution": dict(sorted(per_state_entities.items())),
        "query_count_distribution": dict(sorted(per_state_queries.items())),
        "ambiguous_entities_excluded": int(stats["ambiguous_entities_excluded"]),
        "operators": query_frame.operator.value_counts().to_dict(),
        "unique_media": len(media_paths), "media_decode_errors": 0,
        "bearing_source_sha256": sha(bearing),
        "trajectory_manifest_sha256": sha(trajectory_manifest),
        "annotation_manifest_sha256": sha(annotation_manifest),
        "selected_source_object_semantic_closure": sum(len(values) for values in selected_objects.values()),
        "annotation_revision_contract": "official manifest revision; every legacy selected object UID, normalized label and center closes within 1e-7",
        "source_split_sha256": sha(source_split), "native_train_sha256": sha(native_train),
        "hashes": {path.name: sha(path) for path in output.glob("*.parquet")},
        "benchmark_fields_read": False, "predictions_or_scores_read": False,
    }
    (output / "REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (output / "MEDIA_DECODE_READY.json").write_text(json.dumps({
        "status": "complete", "unique_media": len(media_paths), "decode_errors": 0,
        "media_manifest_sha256": stable("\n".join(sorted(sha(Path(path)) for path in media_paths))),
    }, indent=2, sort_keys=True) + "\n")
    (output / "DATA_READY").write_text("ok\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bearing", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--trajectory-manifest", type=Path, required=True)
    parser.add_argument("--annotation-manifest", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--native-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume-decoded-media", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compile_data(args.bearing, args.video_root, args.trajectory_manifest,
                                  args.annotation_manifest, args.source_split, args.native_train,
                                  args.output, args.workers, args.resume_decoded_media), indent=2))


if __name__ == "__main__":
    main()
