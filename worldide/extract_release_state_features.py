#!/usr/bin/env python3
"""Extract one query-independent VLM feature for every release observation state."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from .checkpoint_identity import resolve_checkpoint_identity
from .run_typed_leaf_eval_batched import chunks, configure_pixels, encode_batch


FORMAT = "arr_spatial.worldide_release_state_feature_shard.v1"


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


def processor_messages(messages: Any, old_media: str, new_media: str) -> list[dict[str, Any]]:
    values = plain(messages)
    for message in values:
        if message.get("role") != "user":
            raise ValueError("release state encoder input must be user-only")
        for item in message.get("content", []):
            text = str(item.get("text") or "")
            if "The question for this turn is:" in text or "Respond with only" in text:
                raise ValueError("query text leaked into the state encoder")
            image = item.get("image")
            if image:
                image = str(image)
                if old_media and image.startswith(old_media):
                    image = new_media + image[len(old_media):]
                if not Path(image).is_file() or Path(image).stat().st_size == 0:
                    raise FileNotFoundError(image)
                item["image"] = image
            else:
                item.pop("image", None)
            if item.get("image_role") is None:
                item.pop("image_role", None)
    return values


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--layers", default="-1,-5,-9")
    parser.add_argument("--old-media-prefix", default="")
    parser.add_argument("--new-media-prefix", default="")
    parser.add_argument("--kind", choices=("geometry", "event", "taskblind_v3"), default="geometry")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.output.exists():
        raise ValueError("invalid shard or existing output")
    report = json.loads((args.data / "REPORT.json").read_text(encoding="utf-8"))
    audit = json.loads((args.data / "DATA_AUDIT.json").read_text(encoding="utf-8"))
    expected_report = ("arr_spatial.worldide_taskblind_state_data.v3"
                       if args.kind == "taskblind_v3"
                       else "arr_spatial.worldide_release_state_data.v2")
    if (report.get("format") != expected_report or report.get("status") != "DATA_READY"
            or audit.get("status") != "PASS"
            or (args.kind != "taskblind_v3" and audit.get("release_identity_gate") != "PASS")
            or (args.kind == "taskblind_v3"
                and audit.get("query_independent_observation_access") is not True)):
        raise ValueError("release state data did not pass its provenance gate")
    layer_indices = tuple(int(value) for value in args.layers.split(","))
    if not layer_indices or len(layer_indices) != len(set(layer_indices)):
        raise ValueError("invalid layer selection")
    if args.kind == "geometry":
        states = [plain(row) for row in pd.read_parquet(
            args.data / "observation_states.parquet").to_dict("records")]
        if len(states) != report["unique_observation_states"]:
            raise ValueError("observation state count changed")
    elif args.kind == "taskblind_v3":
        frames = [pd.read_parquet(args.data / f"observation_states_{split}.parquet")
                  for split in ("train", "validation")]
        states = [plain(row) for row in pd.concat(frames, ignore_index=True).to_dict("records")]
        if len(states) != sum(report["states"].values()):
            raise ValueError("task-blind state count changed")
    else:
        event_report = json.loads((args.data / "events" / "REPORT.json").read_text(encoding="utf-8"))
        if (event_report.get("status") != "DATA_READY"
                or event_report.get("physical_scene_overlap") != 0
                or event_report.get("benchmark_test_fields_read") is not False):
            raise ValueError("event state data did not pass its provenance gate")
        frames = [pd.read_parquet(args.data / "events" / f"{split}.parquet")
                  for split in ("train", "validation")]
        states = [plain(row) for row in pd.concat(frames, ignore_index=True).to_dict("records")]
        if len(states) != event_report["records"]:
            raise ValueError("event state count changed")
    uid_field = "uid" if args.kind == "event" else "state_uid"
    balanced = sorted(states, key=lambda row: (-int(row["num_images"]), str(row[uid_field])))
    selected = [row for index, row in enumerate(balanced) if index % args.shards == args.shard]
    selected.sort(key=lambda row: (int(row["num_images"]), str(row[uid_field])))

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
    processor.tokenizer.padding_side = "left"
    configure_pixels(processor, args.max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True,
        attn_implementation="flash_attention_2",
    ).eval()
    image_token_id = int(getattr(model.config, "image_token_id"))
    state_ids, splits, scenes, turns, feature_parts = [], [], [], [], []
    started = time.time()
    completed = 0
    for group in chunks(selected, args.batch_size):
        messages_field = "state_messages" if args.kind == "event" else "messages"
        batch = [{"messages": processor_messages(row[messages_field], args.old_media_prefix,
                                                   args.new_media_prefix)} for row in group]
        inputs = {key: value.to("cuda") for key, value in encode_batch(processor, batch).items()}
        with torch.inference_mode():
            outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden_layers = [outputs.hidden_states[index] for index in layer_indices]
        attention = inputs["attention_mask"].to(hidden_layers[0].dtype).unsqueeze(-1)
        image_mask = (inputs["input_ids"] == image_token_id).to(hidden_layers[0].dtype).unsqueeze(-1)
        if bool((image_mask.sum(dim=1) == 0).any()):
            raise RuntimeError("release state input has no image tokens")
        pooled = []
        for hidden in hidden_layers:
            pooled.extend([
                hidden[:, -1, :],
                (hidden * image_mask).sum(dim=1) / image_mask.sum(dim=1),
                (hidden * attention).sum(dim=1) / attention.sum(dim=1),
            ])
        feature_parts.append(torch.cat(pooled, dim=-1).float().cpu().numpy().astype(np.float16))
        for row in group:
            scene_field = "scene_key" if args.kind == "geometry" else "physical_scene_key"
            turn_field = "turn" if args.kind == "event" else "endpoint_turn"
            state_ids.append(str(row[uid_field])); splits.append(str(row["split"]))
            scenes.append(str(row[scene_field])); turns.append(int(row[turn_field]))
        completed += len(group)
        print(f"[{args.shard}] {completed}/{len(selected)}", flush=True)
        del outputs, inputs
    matrix = np.concatenate(feature_parts, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, state_ids=np.asarray(state_ids), splits=np.asarray(splits),
        scenes=np.asarray(scenes), turns=np.asarray(turns, dtype=np.int16), features=matrix,
    )
    marker = {
        "format": FORMAT, "status": "complete", "scientific_question_id": "SQ1",
        "shard": args.shard, "shards": args.shards, "states": len(state_ids),
        "feature_shape": list(matrix.shape), "feature_dtype": str(matrix.dtype),
        "layers": list(layer_indices),
        "pooling_per_layer": ["last", "image_mean", "attention_mean"],
        "query_text_independent": True,
        "query_independent_observation_access": (
            bool(report.get("query_independent_observation_access"))
            if args.kind != "event" else None
        ),
        "entity_identifier_visible_to_encoder": False,
        "state_kind": args.kind,
        "release_report_sha256": sha256(args.data / "REPORT.json"),
        "release_audit_sha256": sha256(args.data / "DATA_AUDIT.json"),
        "model_marker_sha256": resolve_checkpoint_identity(args.model),
        "output_sha256": sha256(args.output), "seconds": time.time() - started,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(marker, sort_keys=True))


if __name__ == "__main__":
    main()
