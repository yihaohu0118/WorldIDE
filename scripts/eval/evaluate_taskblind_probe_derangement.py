#!/usr/bin/env python3
"""Evaluate a fixed taskblind probe after same-turn cross-video state substitution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from train_taskblind_state_probe import Probe, circular_error, json_value, load_features, sector


def score_queries(queries: pd.DataFrame, relations: pd.DataFrame) -> pd.DataFrame:
    lookup = {(str(row.state_uid), str(row.reader_entity_label)): row
              for row in relations.itertuples(index=False)}
    records = []
    for row in queries.itertuples(index=False):
        arguments = json.loads(row.arguments_json); target = json.loads(row.target_json)
        left = lookup[(str(row.state_uid), str(arguments[0]))]
        if row.operator == "distance":
            value = float(left.pred_distance_m); correct = abs(value - float(target)) <= 0.25
        elif row.operator == "bearing":
            value = float(left.pred_bearing_degrees); correct = float(circular_error(value, float(target))) <= 15.0
        elif row.operator == "signed_sector":
            value = sector(float(left.pred_bearing_degrees)); correct = value == target
        elif row.operator == "within_distance":
            value = bool(float(left.pred_distance_m) <= float(arguments[1])); correct = value == bool(target)
        elif row.operator == "currently_visible":
            value = bool(left.pred_currently_visible); correct = value == bool(target)
        elif row.operator == "first_seen_turn":
            value = int(left.pred_first_seen_turn); correct = value == int(target)
        elif row.operator == "last_seen_turn":
            value = int(left.pred_last_seen_turn); correct = value == int(target)
        else:
            right = lookup[(str(row.state_uid), str(arguments[1]))]
            if row.operator == "between_distance":
                value = math.hypot(float(left.pred_right_m - right.pred_right_m),
                                   float(left.pred_forward_m - right.pred_forward_m))
                correct = abs(value - float(target)) <= 0.25
            elif row.operator == "left_of":
                value = bool(left.pred_right_m < right.pred_right_m); correct = value == bool(target)
            elif row.operator == "nearer_to_camera":
                value = bool(left.pred_distance_m < right.pred_distance_m); correct = value == bool(target)
            else:
                raise ValueError(row.operator)
        records.append({"uid": row.uid, "state_uid": row.state_uid,
                        "physical_scene_key": row.physical_scene_key,
                        "operator": row.operator, "prediction_json": json_value(value),
                        "correct": bool(correct)})
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--correct-queries", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    if args.output_dir.exists(): raise FileExistsError(args.output_dir)
    features, markers = load_features(args.features)
    state_index = {str(uid): index for index, uid in enumerate(features["state_ids"])}
    relations = pd.read_parquet(args.data / "relations_validation.parquet").copy()
    queries = pd.read_parquet(args.data / "queries_validation.parquet")
    correct = pd.read_parquet(args.correct_queries).sort_values("uid").reset_index(drop=True)
    saved = torch.load(args.probe, map_location="cpu", weights_only=False)
    labels = saved["entity_labels"]; label_to_index = {label: index for index, label in enumerate(labels)}
    model = Probe(features["features"].shape[1], len(labels))
    model.load_state_dict(saved["model"])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    validation_states = [index for index, split in enumerate(features["splits"]) if str(split) == "validation"]
    by_turn: dict[int, list[int]] = {}
    for index in validation_states: by_turn.setdefault(int(features["turns"][index]), []).append(index)
    donors = {}
    for state_uid in sorted(set(relations.state_uid.astype(str))):
        index = state_index[state_uid]; scene = str(features["scenes"][index]); turn = int(features["turns"][index])
        candidates = [other for other in by_turn[turn] if str(features["scenes"][other]) != scene]
        donors[state_uid] = min(candidates, key=lambda other: hashlib.sha256(
            f"worldide-taskblind-derange-v3:{state_uid}:{features['state_ids'][other]}".encode()).hexdigest())
    raw = np.stack([features["features"][donors[str(uid)]] for uid in relations.state_uid]).astype(np.float32)
    x = (raw - saved["feature_mean"]) / saved["feature_std"]
    entity = np.asarray([label_to_index[str(label)] for label in relations.reader_entity_label], dtype=np.int64)
    continuous, first, last, visible = [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(x), 256):
            outputs = model(torch.from_numpy(x[start:start+256]).to(device),
                            torch.from_numpy(entity[start:start+256]).to(device))
            continuous.append(outputs[0].cpu()); first.append(outputs[1].argmax(-1).cpu()+1)
            last.append(outputs[2].argmax(-1).cpu()+1); visible.append((outputs[3]>=0).cpu())
    prediction = torch.cat(continuous).numpy() * saved["target_std"] + saved["target_mean"]
    for index, name in enumerate(("pred_right_m","pred_forward_m","pred_distance_m",
                                  "pred_bearing_sin","pred_bearing_cos")):
        relations[name] = prediction[:,index]
    relations["pred_bearing_degrees"] = np.degrees(np.arctan2(prediction[:,3],prediction[:,4]))
    relations["pred_first_seen_turn"] = torch.cat(first).numpy()
    relations["pred_last_seen_turn"] = torch.cat(last).numpy()
    relations["pred_currently_visible"] = torch.cat(visible).numpy().astype(bool)
    wrong = score_queries(queries, relations).sort_values("uid").reset_index(drop=True)
    if wrong.uid.tolist() != correct.uid.tolist(): raise ValueError("query alignment failed")
    merged = correct[["uid","physical_scene_key","operator","correct"]].rename(
        columns={"correct":"correct_source_correct"}).copy()
    merged["deranged_state_correct"] = wrong.correct
    merged["deranged_prediction_json"] = wrong.prediction_json
    video = merged.groupby("physical_scene_key")[["correct_source_correct","deranged_state_correct"]].mean()
    delta = (video.correct_source_correct.astype(float)
             - video.deranged_state_correct.astype(float)).to_numpy()
    rng=np.random.default_rng(args.seed); draws=rng.integers(0,len(delta),size=(args.resamples,len(delta)))
    boot=delta[draws].mean(axis=1)
    by_operator={}
    for operator,group in merged.groupby("operator"):
        by_operator[operator]={"queries":len(group),
            "correct_source_accuracy_percent":100*float(group.correct_source_correct.mean()),
            "deranged_state_accuracy_percent":100*float(group.deranged_state_correct.mean()),
            "gap_points":100*float((group.correct_source_correct.astype(float)
                                     - group.deranged_state_correct.astype(float)).mean())}
    result={
        "format":"arr_spatial.taskblind_probe_derangement.v1","status":"complete",
        "arm":saved["result"]["arm"],"checkpoint_marker_sha256":markers[0]["model_marker_sha256"],
        "queries":len(merged),"physical_videos":len(video),
        "correct_source_accuracy_percent":100*float(merged.correct_source_correct.mean()),
        "deranged_state_accuracy_percent":100*float(merged.deranged_state_correct.mean()),
        "gap_points":100*float((merged.correct_source_correct.astype(float)
                                 - merged.deranged_state_correct.astype(float)).mean()),
        "source_cluster_gap_ci95_points":[100*float(np.quantile(boot,.025)),100*float(np.quantile(boot,.975))],
        "by_operator":by_operator,
        "derangement":"same turn; different validation physical video; deterministic SHA-256 donor",
        "claim_boundary":"Matched auxiliary source substitution on taskblind-v3; native reader is separate."
    }
    args.output_dir.mkdir(parents=True)
    merged.to_parquet(args.output_dir/"deranged_query_predictions.parquet",index=False)
    (args.output_dir/"RESULT.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__ == "__main__": main()
