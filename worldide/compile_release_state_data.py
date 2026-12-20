#!/usr/bin/env python3
"""Compile signed geometry, video-grouped state targets and an isolated native pool."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import tempfile

import pandas as pd
from PIL import Image

from .build_state_plane_supervision import generic_messages
from .release_data_contract import plain, row_scenes, scene_key, sector, stable

FORMAT = "arr_spatial.worldide_release_state_data.v2"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def media_groups(row: dict, old: Path, new: Path) -> list[list[str]]:
    groups = []
    for msg in row["messages"]:
        if msg["role"] != "user":
            continue
        group = []
        for item in msg["content"]:
            if item.get("type") != "image":
                continue
            path = Path(item["image"])
            if not path.is_file():
                path = new / path.relative_to(old)
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
            group.append(str(path))
        groups.append(group)
    if len(groups) != 4 or any(len(group) != 4 for group in groups):
        raise ValueError("geometry rows require four chronological four-frame chunks")
    return groups


def decode(path: str) -> None:
    with Image.open(path) as image:
        image.convert("RGB").load()


def compile_data(raw_path: Path, native_path: Path, native_decode: Path,
                 old_media: Path, new_media: Path, out: Path, registry_path: Path | None = None) -> dict:
    if out.exists():
        raise FileExistsError(out)
    raw = [plain(row) for row in pd.read_parquet(raw_path).to_dict("records")]
    native_frame = pd.read_parquet(native_path)
    recovered = {}
    if registry_path:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        if registry["native_parent_sha256"] != sha(native_path):
            raise ValueError("source registry is bound to a different native parent")
        recovered = {record["uid"]: record["scene_key"] for record in registry["records"]}
    raw_tracks = {}
    source_to_scene = {}
    hash_to_scene = {}
    for row in raw:
        cert = json.loads(row["continual_metric_certificate"])
        key = (str(cert["source_uid"]), str(cert["track"]))
        if key in raw_tracks:
            raise ValueError("duplicate raw geometry track")
        raw_tracks[key] = (row, cert)
        group = scene_key(str(cert["source_video_id"]))
        source_to_scene[str(cert["source_uid"])] = group
        hash_to_scene[str(cert["source_trajectory_sha256"])] = group
    if len(source_to_scene) != 1060:
        raise ValueError("raw geometry source population changed")
    arkit_scenes = set(source_to_scene.values())
    event_scene_keys = set()
    for row in native_frame[native_frame.component == "official_ost_train_multiturn_scene"].to_dict("records"):
        cert = json.loads(row["ost_official_train_certificate"])
        group = scene_key(cert["scan_id"])
        event_scene_keys.add(group)
        hash_to_scene[str(row["source_group_sha256"])] = group
    all_scenes = arkit_scenes | event_scene_keys
    validation = {scene for scene in all_scenes if int(stable("worldide-video-split-v2:" + scene)[:8], 16) % 5 == 0}
    split_manifest = {
        "format": "arr_spatial.worldide_joint_source_split.v2",
        "primary_scientific_question_id": "SQ1",
        "assignment": "sha256 physical source key modulo 5; bucket zero is validation",
        "validation_scene_keys": sorted(validation),
        "train_scene_keys": sorted(all_scenes - validation),
        "scene_key_rule": "ARKit video; ScanNet physical scene across captures; MP3D source across regions",
        "checkpoint_training_must_exclude_validation_scene_keys": True,
        "existing_full_parent_checkpoints_valid_for_unseen_video_claim": False,
    }
    states = {}
    targets = []
    queries = []
    seen_media = set()
    signed_checks = 0
    negative_endpoints = 0
    for uid, scene in sorted(source_to_scene.items()):
        distance_row, distance_cert = raw_tracks[(uid, "object_horizontal_distance")]
        bearing_row, bearing_cert = raw_tracks[(uid, "object_signed_bearing")]
        if distance_cert["object_uid"] != bearing_cert["object_uid"]:
            raise ValueError("object track identity conflict")
        groups = media_groups(distance_row, old_media, new_media)
        if groups != media_groups(bearing_row, old_media, new_media):
            raise ValueError("distance/bearing media conflict")
        source_history = []
        for idx, (dist, bear) in enumerate(zip(distance_cert["turns"], bearing_cert["turns"], strict=True)):
            turn = idx + 1
            if dist["turn"] != turn or bear["turn"] != turn or dist["future_frames_visible"] or bear["future_frames_visible"]:
                raise ValueError("noncausal source geometry")
            if dist["current_object_camera_xyz_m"] != bear["current_object_camera_xyz_m"]:
                raise ValueError("object XYZ conflict")
            x, _, z = map(float, dist["current_object_camera_xyz_m"])
            distance = math.hypot(x, z)
            signed = math.degrees(math.atan2(x, z))
            if abs(distance - dist["source_gt_value"]) > 1e-6 or abs(signed - bear["signed_source_gt_degrees"]) > 1e-6:
                raise ValueError("source geometry does not close")
            signed_checks += 1
            negative_endpoints += signed < 0
            source_history.append((x, z, distance, signed))
            indices = [v for t in distance_cert["turns"][:turn] for v in t["new_frame_indices"]]
            hashes = [v for t in distance_cert["turns"][:turn] for v in t["new_frame_sha256"]]
            identity = {"scene": scene, "frames": indices, "content_sha256": hashes}
            state_uid = "state-v2::" + stable(json.dumps(identity, sort_keys=True))
            paths = [path for group in groups[:turn] for path in group]
            seen_media.update(paths)
            split = "validation" if scene in validation else "train"
            record = {
                "state_uid": state_uid, "scene_key": scene, "split": split,
                "endpoint_turn": turn, "endpoint_frame_index": indices[-1],
                "messages": generic_messages(groups, turn), "num_images": len(paths),
                "frame_indices": indices, "source_frame_sha256": hashes,
                "reference_frame": "camera_at_endpoint", "encoder_entity_visible": False,
            }
            if state_uid in states:
                previous = states[state_uid]
                if previous["source_frame_sha256"] != hashes or previous["scene_key"] != scene:
                    raise ValueError("shared state provenance conflict")
            else:
                states[state_uid] = record
            radians = math.radians(signed)
            target_uid = f"relation-v2::{uid}::{turn}"
            targets.append({
                "uid": target_uid, "state_uid": state_uid, "source_uid": uid,
                "scene_key": scene, "split": split,
                "entity_uid_provenance_only": distance_cert["object_uid"],
                "reader_entity_label": distance_cert["object_label"],
                "target": [x, z, distance, math.sin(radians), math.cos(radians)],
                "target_names": ["right_m", "forward_m", "distance_m", "bearing_sin", "bearing_cos"],
                "signed_bearing_degrees": signed, "reference_frame": "camera_at_endpoint",
                "source_gt_precision": "unrounded camera XYZ and signed_source_gt_degrees",
                "source_video_id": distance_cert["source_video_id"],
                "source_trajectory_sha256": distance_cert["source_trajectory_sha256"],
                "source_annotation_sha256": distance_cert["source_annotation_sha256"],
                "source_parent_uid": distance_row["uid"], "endpoint_turn": turn,
            })
            threshold = (0.5, 1.0, 2.0, 3.0, 5.0)[int(stable("threshold-v2:" + target_uid)[:8], 16) % 5]
            values = [
                ("distance", [], distance), ("bearing", [], signed),
                ("signed_sector", [], sector(signed)), ("within_distance", [threshold], distance <= threshold),
                ("closest_turn", [], min(range(turn), key=lambda i: source_history[i][2]) + 1),
                ("farthest_turn", [], max(range(turn), key=lambda i: source_history[i][2]) + 1),
                ("min_right_turn", [], min(range(turn), key=lambda i: source_history[i][0]) + 1),
                ("max_right_turn", [], max(range(turn), key=lambda i: source_history[i][0]) + 1),
            ]
            for op, args, value in values:
                queries.append({
                    "uid": target_uid + "::" + op, "relation_uid": target_uid,
                    "state_uid": state_uid, "scene_key": scene, "split": split,
                    "reader_entity_label": distance_cert["object_label"],
                    "operator": op, "arguments_json": json.dumps(args), "target_json": json.dumps(value),
                    "causal_history_turns": turn, "target_source": "raw geometry only",
                    "nontrivial_temporal_query": not op.endswith("turn") or turn > 1,
                })
    target_frame = pd.DataFrame(targets)
    ambiguous = target_frame.groupby(["state_uid", "reader_entity_label"])["entity_uid_provenance_only"].nunique()
    bad = set(ambiguous[ambiguous > 1].index)
    target_frame["semantic_grounding_ambiguous"] = [(s, e) in bad for s, e in zip(target_frame.state_uid, target_frame.reader_entity_label)]
    admissible = target_frame[~target_frame.semantic_grounding_ambiguous].copy()
    query_frame = pd.DataFrame(queries)
    query_frame = query_frame[query_frame.relation_uid.isin(admissible.uid)].copy()
    admissible["state_loss_weight"] = 1 / admissible.groupby("state_uid").uid.transform("size")
    query_frame["query_loss_weight"] = 1 / query_frame.groupby("state_uid").uid.transform("size")

    validation_media = set()
    for state in states.values():
        if state["split"] == "validation":
            validation_media.update(item["image"] for m in state["messages"] for item in m["content"] if item.get("type") == "image")
    kept = []
    excluded = []
    unresolved = []
    for row in native_frame.to_dict("records"):
        scenes = row_scenes(row, source_to_scene, hash_to_scene)
        if row["uid"] in recovered:
            scenes.add(recovered[row["uid"]])
        if not scenes:
            unresolved.append(str(row["uid"]))
        images = {str(item["image"]) for m in row["messages"] for item in m["content"] if item.get("type") == "image" and item.get("image")}
        if scenes & validation or images & validation_media:
            excluded.append({"uid": str(row["uid"]), "component": row["component"], "scene_keys": sorted(scenes)})
        else:
            kept.append(row)
    native_train = pd.DataFrame(kept, columns=native_frame.columns)
    original_mass = native_frame.groupby("component").sample_loss_weight.sum()
    retained_mass = native_train.groupby("component").sample_loss_weight.sum()
    for component, mass in original_mass.items():
        if component not in retained_mass or retained_mass[component] <= 0:
            raise ValueError("source holdout empties a native component")
        mask = native_train.component == component
        native_train.loc[mask, "sample_loss_weight"] *= mass / retained_mass[component]
    decode_report = json.loads(native_decode.read_text(encoding="utf-8"))
    if decode_report.get("status") != "complete" or decode_report.get("failures"):
        raise ValueError("native parent lacks completed media decode")
    native_manifest = set((native_decode.parent / "media.txt").read_text(encoding="utf-8").splitlines())
    additional = sorted(seen_media - native_manifest)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(decode, additional))

    out.mkdir(parents=True)
    dump(out / "source_split.json", split_manifest)
    native_train.to_parquet(out / "native_train.parquet", index=False)
    pd.DataFrame(states.values()).to_parquet(out / "observation_states.parquet", index=False)
    target_frame.to_parquet(out / "relation_targets_all.parquet", index=False)
    for split in ("train", "validation"):
        admissible[admissible.split == split].to_parquet(out / f"relations_{split}.parquet", index=False)
        query_frame[query_frame.split == split].to_parquet(out / f"queries_{split}.parquet", index=False)
    dump(out / "native_exclusions.json", excluded)
    report = {
        "format": FORMAT, "status": "DATA_READY", "primary_scientific_question_id": "SQ1",
        "falsifiable_prediction": "One query-independent observation state supports entity-grounded geometry and causal temporal readouts on source-video-disjoint validation.",
        "controlled_intervention": "Correct versus source-deranged cached state with identical entity/operator reader; all train components exclude the frozen validation physical sources.",
        "promote_observation": "Paired state-level accuracy improves over the same native-data-only recipe on withheld physical sources.",
        "reject_observation": "Gain vanishes after signed-geometry correction, source isolation, or entity grounding.",
        "coordinate_convention": "positive camera X is right; positive bearing is clockwise; positive Z is forward",
        "bearing_targets": "signed_source_gt_degrees, cross-checked against atan2(camera_X,camera_Z)",
        "signed_geometry_checks": signed_checks, "negative_bearing_endpoints": negative_endpoints,
        "physical_arkit_videos": len(arkit_scenes), "heldout_arkit_videos": len(arkit_scenes & validation),
        "unique_observation_states": len(states), "raw_entity_endpoints": len(targets),
        "ambiguous_entity_endpoints_excluded": int(target_frame.semantic_grounding_ambiguous.sum()),
        "relation_counts": admissible.split.value_counts().to_dict(),
        "query_counts": query_frame.split.value_counts().to_dict(),
        "native_source_rows": len(native_frame), "native_train_rows": len(native_train),
        "native_exclusion_components": dict(Counter(row["component"] for row in excluded)),
        "native_component_loss_mass_preserved": all(math.isclose(float(v), float(native_train.groupby('component').sample_loss_weight.sum()[c]), abs_tol=1e-8) for c, v in original_mass.items()),
        "head_source_overlap": 0, "native_identified_validation_source_overlap": 0,
        "validation_frame_path_overlap_with_native_train": 0,
        "native_media_decode_receipt_sha256": sha(native_decode),
        "additional_media_decoded": len(additional), "media_decode_status": "complete",
        "query_encoder_inputs": "causal images and generic instruction only",
        "observation_access_policy": "object-track evidence bridge inherited from the source builder",
        "query_independent_observation_access": False,
        "final_method_data_ready": False,
        "reader_inputs": "entity label and benchmark-independent operator",
        "groundtruth_entity_uid_visible_to_model": False,
        "all_unresolved_parent_source_identities_audited": not unresolved,
        "unresolved_parent_source_rows": len(unresolved),
        "native_source_registry_sha256": sha(registry_path) if registry_path else None,
        "unresolved_identity_boundary": "Rows without recoverable physical source identity require the existing parent provenance registry before unseen-scene claims.",
        "fresh_base_training_required_for_unseen_video_claim": True,
        "existing_reader_scores_transferred_to_new_recipe": False,
        "cost_reduction_kind": "dataset reuse accounting; latency and repeated-perception comparison not measured",
        "hashes": {p.name: sha(p) for p in sorted(out.glob('*.parquet'))},
        "raw_geometry_sha256": sha(raw_path), "native_parent_sha256": sha(native_path),
    }
    dump(out / "REPORT.json", report)
    dump(out / "MEDIA_DECODE_READY.json", {"status": "complete", "parent_receipt_sha256": sha(native_decode), "additional_media_decoded": len(additional)})
    (out / "DATA_READY").write_text("ok\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-geometry", type=Path, required=True)
    parser.add_argument("--native-parent", type=Path, required=True)
    parser.add_argument("--native-media-audit", type=Path, required=True)
    parser.add_argument("--old-media-prefix", type=Path, required=True)
    parser.add_argument("--new-media-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-registry", type=Path)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    inputs = (args.raw_geometry, args.native_parent, args.native_media_audit, args.old_media_prefix, args.new_media_prefix)
    if args.refresh:
        if not (args.output / "REPORT.json").is_file():
            raise ValueError("refresh requires an existing compiled data package")
        with tempfile.TemporaryDirectory(prefix=".worldide-data-build-", dir=args.output.parent) as working:
            candidate = Path(working) / "data"
            report = compile_data(*inputs, candidate, args.source_registry)
            # Build and validate the candidate completely before publishing replacements.
            ready = args.output / "DATA_READY"
            ready.unlink(missing_ok=True)
            for path in candidate.iterdir():
                if path.name != "DATA_READY":
                    path.replace(args.output / path.name)
            (candidate / "DATA_READY").replace(ready)
    else:
        report = compile_data(*inputs, args.output, args.source_registry)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
