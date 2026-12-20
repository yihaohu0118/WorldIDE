#!/usr/bin/env python3
"""Fit a matched multi-operator probe and emit per-relation/query predictions."""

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


FORMAT = "arr_spatial.taskblind_state_probe.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_features(root: Path) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    files = sorted(root.glob("shard*.npz"), key=lambda p: int(p.stem.removeprefix("shard")))
    if not files:
        raise ValueError("no feature shards")
    parts = [np.load(path) for path in files]
    keys = set(parts[0].files)
    if any(set(part.files) != keys for part in parts):
        raise ValueError("feature shard schema mismatch")
    data = {key: np.concatenate([part[key] for part in parts], axis=0) for key in keys}
    state_ids = list(map(str, data["state_ids"].tolist()))
    if len(state_ids) != len(set(state_ids)) or len(state_ids) != 2756:
        raise ValueError(f"unexpected state feature coverage: {len(state_ids)}")
    order = np.argsort(data["state_ids"])
    markers = [json.loads(path.with_suffix(".json").read_text()) for path in files]
    if any(marker.get("state_kind") != "taskblind_v3" for marker in markers):
        raise ValueError("non-taskblind feature shard")
    if len({marker["model_marker_sha256"] for marker in markers}) != 1:
        raise ValueError("feature shards mix checkpoints")
    return {key: value[order] for key, value in data.items()}, markers


def circular_error(left: np.ndarray | float, right: np.ndarray | float) -> np.ndarray:
    return np.abs((np.asarray(left) - np.asarray(right) + 180.0) % 360.0 - 180.0)


def sector(value: float) -> str:
    degrees = (value + 180.0) % 360.0 - 180.0
    if -45.0 <= degrees < 45.0:
        return "ahead"
    if 45.0 <= degrees < 135.0:
        return "right"
    if -135.0 <= degrees < -45.0:
        return "left"
    return "behind"


class Probe(torch.nn.Module):
    def __init__(self, width: int, labels: int) -> None:
        super().__init__()
        self.entity = torch.nn.Embedding(labels, 64)
        self.trunk = torch.nn.Sequential(
            torch.nn.LayerNorm(width + 64),
            torch.nn.Linear(width + 64, 768),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(768, 512),
            torch.nn.GELU(),
        )
        self.continuous = torch.nn.Linear(512, 5)
        self.first_seen = torch.nn.Linear(512, 4)
        self.last_seen = torch.nn.Linear(512, 4)
        self.visible = torch.nn.Linear(512, 1)

    def forward(self, features: torch.Tensor, entities: torch.Tensor):
        hidden = self.trunk(torch.cat([features, self.entity(entities)], dim=-1))
        return (self.continuous(hidden), self.first_seen(hidden), self.last_seen(hidden),
                self.visible(hidden).squeeze(-1))


def json_value(value: Any) -> str:
    if isinstance(value, (np.bool_, bool)):
        value = bool(value)
    elif isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, (np.floating,)):
        value = float(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("official_base", "joint", "worldide"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=413)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.epochs != 80 or args.seed != 413:
        raise ValueError("probe protocol is frozen at 80 epochs and seed 413")

    feature_data, markers = load_features(args.features)
    state_index = {str(uid): index for index, uid in enumerate(feature_data["state_ids"])}
    relations = pd.concat([
        pd.read_parquet(args.data / f"relations_{split}.parquet")
        for split in ("train", "validation")
    ], ignore_index=True)
    queries = pd.read_parquet(args.data / "queries_validation.parquet")
    if len(relations) != 7620 or len(queries) != 14435:
        raise ValueError("taskblind-v3 population changed")
    if set(relations.state_uid) - set(state_index):
        raise ValueError("relation target lacks state feature")

    train = relations.split.to_numpy() == "train"
    validation = ~train
    labels = sorted(set(relations.loc[train, "reader_entity_label"]))
    if set(relations.reader_entity_label) - set(labels):
        raise ValueError("validation has unseen entity label")
    label_to_index = {label: index for index, label in enumerate(labels)}
    relation_features = feature_data["features"][[state_index[str(v)] for v in relations.state_uid]].astype(np.float32)
    relation_labels = np.asarray([label_to_index[str(v)] for v in relations.reader_entity_label], dtype=np.int64)
    targets = np.stack(relations.target.map(lambda v: np.asarray(v, dtype=np.float32)))
    first_targets = relations.first_seen_turn.to_numpy(dtype=np.int64) - 1
    last_targets = relations.last_seen_turn.to_numpy(dtype=np.int64) - 1
    visible_targets = relations.currently_visible.to_numpy(dtype=np.float32)
    weights = relations.state_loss_weight.to_numpy(dtype=np.float32)

    mean = relation_features[train].mean(axis=0, keepdims=True)
    std = relation_features[train].std(axis=0, keepdims=True)
    std[std < 1e-5] = 1.0
    target_mean = targets[train].mean(axis=0, keepdims=True)
    target_std = targets[train].std(axis=0, keepdims=True)
    target_std[target_std < 1e-5] = 1.0
    relation_features = (relation_features - mean) / std
    normalized_targets = (targets - target_mean) / target_std

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    model = Probe(relation_features.shape[1], len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    x = torch.from_numpy(relation_features)
    entity = torch.from_numpy(relation_labels)
    y = torch.from_numpy(normalized_targets)
    first = torch.from_numpy(first_targets)
    last = torch.from_numpy(last_targets)
    visible = torch.from_numpy(visible_targets)
    row_weights = torch.from_numpy(weights)
    train_indices = torch.from_numpy(np.flatnonzero(train))
    history = []
    model.train()
    for _ in range(args.epochs):
        permutation = train_indices[torch.randperm(len(train_indices), generator=generator)]
        losses = []
        for start in range(0, len(permutation), args.batch_size):
            batch = permutation[start:start + args.batch_size]
            continuous, first_logits, last_logits, visible_logits = model(
                x[batch].to(device), entity[batch].to(device))
            per_row = torch.nn.functional.smooth_l1_loss(
                continuous, y[batch].to(device), reduction="none").mean(dim=-1)
            per_row = per_row + 0.2 * torch.nn.functional.cross_entropy(
                first_logits, first[batch].to(device), reduction="none")
            per_row = per_row + 0.2 * torch.nn.functional.cross_entropy(
                last_logits, last[batch].to(device), reduction="none")
            per_row = per_row + 0.2 * torch.nn.functional.binary_cross_entropy_with_logits(
                visible_logits, visible[batch].to(device), reduction="none")
            batch_weights = row_weights[batch].to(device)
            loss = (per_row * batch_weights).sum() / batch_weights.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(sum(losses) / len(losses))

    model.eval()
    continuous_parts, first_parts, last_parts, visible_parts = [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(x), 256):
            outputs = model(x[start:start + 256].to(device), entity[start:start + 256].to(device))
            continuous_parts.append(outputs[0].cpu())
            first_parts.append(outputs[1].argmax(dim=-1).cpu() + 1)
            last_parts.append(outputs[2].argmax(dim=-1).cpu() + 1)
            visible_parts.append((outputs[3] >= 0).cpu())
    predicted = torch.cat(continuous_parts).numpy() * target_std + target_mean
    predicted_first = torch.cat(first_parts).numpy()
    predicted_last = torch.cat(last_parts).numpy()
    predicted_visible = torch.cat(visible_parts).numpy().astype(bool)

    relation_output = relations.copy()
    for index, name in enumerate(("pred_right_m", "pred_forward_m", "pred_distance_m",
                                  "pred_bearing_sin", "pred_bearing_cos")):
        relation_output[name] = predicted[:, index]
    relation_output["pred_bearing_degrees"] = np.degrees(np.arctan2(predicted[:, 3], predicted[:, 4]))
    relation_output["pred_first_seen_turn"] = predicted_first
    relation_output["pred_last_seen_turn"] = predicted_last
    relation_output["pred_currently_visible"] = predicted_visible
    relation_output["distance_target_error_m"] = np.abs(predicted[:, 2] - targets[:, 2])
    relation_output["bearing_target_error_degrees"] = circular_error(
        relation_output.pred_bearing_degrees.to_numpy(), relations.signed_bearing_degrees.to_numpy())
    relation_output["distance_consistency_residual_m"] = np.abs(
        predicted[:, 2] - np.hypot(predicted[:, 0], predicted[:, 1]))
    relation_output["bearing_consistency_residual_degrees"] = circular_error(
        relation_output.pred_bearing_degrees.to_numpy(),
        np.degrees(np.arctan2(predicted[:, 0], predicted[:, 1])))

    lookup = {(str(row.state_uid), str(row.reader_entity_label)): row
              for row in relation_output.itertuples(index=False)}
    if len(lookup) != len(relation_output):
        raise ValueError("taskblind entity labels are not unique within state")
    query_rows = []
    for row in queries.itertuples(index=False):
        arguments = json.loads(row.arguments_json)
        target = json.loads(row.target_json)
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
                raise ValueError(f"unknown operator: {row.operator}")
        query_rows.append({
            "uid": str(row.uid), "state_uid": str(row.state_uid),
            "physical_scene_key": str(row.physical_scene_key), "operator": str(row.operator),
            "arguments_json": str(row.arguments_json), "target_json": str(row.target_json),
            "prediction_json": json_value(value), "correct": bool(correct),
        })
    query_output = pd.DataFrame.from_records(query_rows)
    val_relations = relation_output[relation_output.split == "validation"].copy()
    by_operator = {operator: {
        "queries": int(len(group)), "accuracy_percent": 100.0 * float(group.correct.mean())
    } for operator, group in query_output.groupby("operator")}
    entity_ops = {"distance", "bearing", "signed_sector", "within_distance",
                  "currently_visible", "first_seen_turn", "last_seen_turn"}
    entity_queries = query_output[query_output.operator.isin(entity_ops)]
    entity_queries = entity_queries.copy()
    entity_queries['entity_label'] = entity_queries.arguments_json.map(lambda value: json.loads(value)[0])
    entity_groups = entity_queries.groupby(['state_uid', 'entity_label'])
    if not entity_groups.size().eq(7).all() or not entity_groups.operator.nunique().eq(7).all():
        raise ValueError('entity joint must contain all seven entity operations')
    entity_joint = entity_groups.correct.all()
    endpoint_joint = query_output.groupby("state_uid").correct.all()
    result = {
        "format": FORMAT, "status": "complete", "arm": args.arm,
        "checkpoint_marker_sha256": markers[0]["model_marker_sha256"],
        "coverage": {"states": len(state_index), "relations": len(relations),
                     "validation_relations": len(val_relations), "validation_queries": len(query_output),
                     "validation_endpoints": int(query_output.state_uid.nunique()),
                     "validation_physical_videos": int(query_output.physical_scene_key.nunique())},
        "training": {"epochs": args.epochs, "seed": args.seed, "batch_size": args.batch_size,
                     "optimizer": "AdamW", "learning_rate": 1e-3, "weight_decay": 1e-3,
                     "loss_history": history, "validation_used_for_training_or_selection": False},
        "content_query_accuracy_percent": 100.0 * float(query_output.correct.mean()),
        "entity_relation_joint_accuracy_percent": 100.0 * float(entity_joint.mean()),
        "endpoint_joint_accuracy_percent": 100.0 * float(endpoint_joint.mean()),
        "distance_consistency_residual_m": {
            "mean": float(val_relations.distance_consistency_residual_m.mean()),
            "median": float(val_relations.distance_consistency_residual_m.median())},
        "bearing_consistency_residual_degrees": {
            "mean": float(val_relations.bearing_consistency_residual_degrees.mean()),
            "median": float(val_relations.bearing_consistency_residual_degrees.median())},
        "by_operator": by_operator,
        "feature_files": {path.name: sha256(path) for path in sorted(args.features.glob("shard*.npz"))},
        "data_sha256": {name: sha256(args.data / name) for name in (
            "REPORT.json", "DATA_AUDIT.json", "relations_train.parquet",
            "relations_validation.parquet", "queries_validation.parquet")},
        "claim_boundary": "Matched auxiliary probe on frozen taskblind-v3 encoder features; native benchmark scores are unchanged."
    }
    args.output_dir.mkdir(parents=True)
    relation_output.to_parquet(args.output_dir / "relation_predictions.parquet", index=False)
    query_output.to_parquet(args.output_dir / "query_predictions.parquet", index=False)
    torch.save({"model": model.state_dict(), "entity_labels": labels, "feature_mean": mean,
                "feature_std": std, "target_mean": target_mean, "target_std": target_std,
                "result": result}, args.output_dir / "state_probe.pt")
    (args.output_dir / "RESULT.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "training"},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
