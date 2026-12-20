#!/usr/bin/env python3
"""Train and score a separate continuous/event head on cached State Plane features."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


FORMAT = "arr_spatial.worldide_state_plane_head.v1"


def load(root: Path) -> dict[str, np.ndarray]:
    files = sorted(root.glob("shard*.npz"), key=lambda path: int(path.stem.removeprefix("shard")))
    if not files:
        raise ValueError("no State Plane feature shards")
    parts = [np.load(path) for path in files]
    data = {key: np.concatenate([part[key] for part in parts], axis=0)
            for key in parts[0].files}
    order = np.argsort(data["ids"])
    return {key: value[order] for key, value in data.items()}


def angle_error(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.abs((left - right + 180.0) % 360.0 - 180.0)


def exact_p(left_only: int, right_only: int) -> float:
    total = left_only + right_only
    if total == 0:
        return 1.0
    lower = min(left_only, right_only)
    log_probabilities = [
        math.lgamma(total + 1) - math.lgamma(index + 1)
        - math.lgamma(total - index + 1) - total * math.log(2.0)
        for index in range(lower + 1)
    ]
    maximum = max(log_probabilities)
    tail = math.exp(maximum) * sum(math.exp(value - maximum) for value in log_probabilities)
    return min(1.0, 2.0 * tail)


class StateHead(torch.nn.Module):
    def __init__(self, width: int, labels: int) -> None:
        super().__init__()
        self.trunk = torch.nn.Sequential(
            torch.nn.LayerNorm(width),
            torch.nn.Linear(width, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 512),
            torch.nn.GELU(),
        )
        self.continuous = torch.nn.Linear(512, 5)
        self.category = torch.nn.Linear(512, labels)
        self.events = torch.nn.ModuleList(torch.nn.Linear(512, 4) for _ in range(3))

    def forward(self, values: torch.Tensor):
        hidden = self.trunk(values)
        return self.continuous(hidden), self.category(hidden), [head(hidden) for head in self.events]


def geometry_correct(prediction: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    distance = np.abs(prediction[:, 2] - target[:, 2]) <= 0.25
    right = np.abs(prediction[:, 0] - target[:, 0]) <= 0.25
    forward = np.abs(prediction[:, 1] - target[:, 1]) <= 0.25
    predicted_bearing = np.degrees(np.arctan2(prediction[:, 3], prediction[:, 4]))
    target_bearing = np.degrees(np.arctan2(target[:, 3], target[:, 4]))
    bearing = angle_error(predicted_bearing, target_bearing) <= 15.0
    return {"distance": distance, "right": right, "forward": forward,
            "bearing": bearing, "joint": distance & right & forward & bearing}


def derangement(data: dict[str, np.ndarray], validation: np.ndarray,
                continuous: np.ndarray, labels: np.ndarray) -> np.ndarray:
    groups: dict[int, list[int]] = defaultdict(list)
    for index in np.flatnonzero(validation):
        groups[int(data["turns"][index])].append(index)
    output = np.empty(np.sum(validation), dtype=np.int64)
    for row, index in enumerate(np.flatnonzero(validation)):
        options = [candidate for candidate in groups[int(data["turns"][index])]
                   if str(data["sources"][candidate]) != str(data["sources"][index])]
        output[row] = min(options, key=lambda candidate: hashlib.sha256(
            f"worldide-state-head-derange-v1:{data['ids'][index]}:{data['ids'][candidate]}".encode()
        ).hexdigest())
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=413)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    data = load(args.features)
    train = data["splits"] == "train"
    validation = data["splits"] == "validation"
    if int(train.sum()) != 3392 or int(validation.sum()) != 848:
        raise ValueError("State Plane split coverage changed")
    features = data["features"].astype(np.float32)
    targets = data["state_targets"].astype(np.float32)
    mean = features[train].mean(axis=0, keepdims=True)
    std = features[train].std(axis=0, keepdims=True); std[std < 1e-5] = 1.0
    target_mean = targets[train].mean(axis=0, keepdims=True)
    target_std = targets[train].std(axis=0, keepdims=True); target_std[target_std < 1e-5] = 1.0
    features = (features - mean) / std
    normalized_targets = (targets - target_mean) / target_std
    labels = data["labels"].astype(np.int64)
    label_count = int(labels.max()) + 1
    if label_count != 18:
        raise ValueError("entity label vocabulary changed")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); generator = torch.Generator().manual_seed(args.seed)
    model = StateHead(features.shape[1], label_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    x = torch.from_numpy(features)
    y = torch.from_numpy(normalized_targets)
    category = torch.from_numpy(labels)
    event_targets = torch.from_numpy(data["event_targets"].astype(np.int64))
    event_masks = torch.from_numpy(data["event_masks"].astype(bool))
    train_indices = torch.from_numpy(np.flatnonzero(train))
    batch_size = 256
    history = []
    model.train()
    for epoch in range(args.epochs):
        permutation = train_indices[torch.randperm(len(train_indices), generator=generator)]
        losses = []
        for start in range(0, len(permutation), batch_size):
            batch = permutation[start:start + batch_size]
            continuous_out, category_out, event_out = model(x[batch].to(device))
            loss = torch.nn.functional.smooth_l1_loss(continuous_out, y[batch].to(device))
            loss = loss + 0.25 * torch.nn.functional.cross_entropy(
                category_out, category[batch].to(device))
            for head_index, logits in enumerate(event_out, start=1):
                mask = event_masks[batch, head_index]
                if bool(mask.any()):
                    target = event_targets[batch, head_index][mask].to(device) - 1
                    loss = loss + 0.2 * torch.nn.functional.cross_entropy(logits[mask.to(device)], target)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(sum(losses) / len(losses))

    model.eval(); predictions=[]; category_predictions=[]; event_predictions=[[], [], []]
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            continuous_out, category_out, event_out = model(x[start:start + batch_size].to(device))
            predictions.append(continuous_out.cpu())
            category_predictions.append(category_out.argmax(dim=-1).cpu())
            for index, logits in enumerate(event_out):
                event_predictions[index].append(logits.argmax(dim=-1).cpu() + 1)
    prediction = torch.cat(predictions).numpy() * target_std + target_mean
    category_prediction = torch.cat(category_predictions).numpy()
    event_prediction = np.stack([torch.cat(values).numpy() for values in event_predictions], axis=1)
    val_indices = np.flatnonzero(validation)
    correct = geometry_correct(prediction[val_indices], targets[val_indices])
    wrong_indices = derangement(data, validation, prediction, labels)
    wrong = geometry_correct(prediction[wrong_indices], targets[val_indices])
    correct_only = int(np.sum(correct["joint"] & ~wrong["joint"]))
    wrong_only = int(np.sum(~correct["joint"] & wrong["joint"]))
    event_metrics = {}
    for offset, name in enumerate(("closest_turn", "extreme_left_turn", "extreme_right_turn"), start=1):
        mask = data["event_masks"][val_indices, offset].astype(bool)
        event_metrics[name] = {
            "cases": int(mask.sum()),
            "correct": int(np.sum(event_prediction[val_indices, offset - 1][mask]
                                  == data["event_targets"][val_indices, offset][mask])),
        }
        event_metrics[name]["accuracy_percent"] = (
            100.0 * event_metrics[name]["correct"] / event_metrics[name]["cases"]
            if event_metrics[name]["cases"] else None
        )
    result = {
        "format": FORMAT,
        "status": "complete",
        "scientific_question_ids": ["SQ1", "SQ3"],
        "falsifiable_prediction": (
            "A separate head over query-independent cached features supports continuous and "
            "event execution while the native reader weights remain frozen."
        ),
        "controlled_intervention": (
            "The frozen VLM feature and State Plane head are fixed across correct-source and "
            "source-deranged execution; only the cached source state changes."
        ),
        "validation_endpoints": int(validation.sum()),
        "geometry": {name: {"correct": int(values.sum()),
                             "accuracy_percent": 100.0 * float(values.mean())}
                     for name, values in correct.items()},
        "deranged_geometry_joint": {
            "correct_source": int(correct["joint"].sum()),
            "deranged_source": int(wrong["joint"].sum()),
            "correct_only": correct_only,
            "deranged_only": wrong_only,
            "mcnemar_exact_p": exact_p(correct_only, wrong_only),
        },
        "category": {
            "correct": int(np.sum(category_prediction[val_indices] == labels[val_indices])),
            "accuracy_percent": 100.0 * float(np.mean(category_prediction[val_indices] == labels[val_indices])),
            "classes": label_count,
        },
        "events": event_metrics,
        "training": {"epochs": args.epochs, "seed": args.seed, "optimizer": "AdamW",
                     "validation_used_for_training_or_selection": False,
                     "loss_history": history},
        "claim_boundary": (
            "Source-disjoint State Plane head gate over frozen VLM features; native benchmark "
            "scores require the unchanged reader plus executor integration."
        ),
    }
    args.output_dir.mkdir(parents=True)
    torch.save({
        "model": model.state_dict(), "feature_mean": mean, "feature_std": std,
        "target_mean": target_mean, "target_std": target_std, "result": result,
    }, args.output_dir / "state_head.pt")
    (args.output_dir / "RESULT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "training"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
