#!/usr/bin/env python3
"""Extract query-independent multi-layer features for a separate State Plane head."""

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


FORMAT = "arr_spatial.worldide_state_plane_feature_shard.v1"


def plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [plain(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def processor_messages(messages: Any) -> list[dict[str, Any]]:
    """Remove nullable compatibility fields rejected by older qwen_vl_utils."""

    values = plain(messages)
    for message in values:
        for item in message.get("content", []):
            if item.get("image") is None:
                item.pop("image", None)
            if item.get("image_role") is None:
                item.pop("image_role", None)
    return values


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--layers", default="-1,-5,-9")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.output.exists():
        raise ValueError("invalid shard or existing output")
    report = json.loads((args.state_dir / "REPORT.json").read_text())
    if (report.get("format") != "arr_spatial.worldide_state_plane_supervision.v1"
            or report.get("status") != "DATA_READY"
            or report.get("questions_options_answers_in_encoder_input") is not False):
        raise ValueError("State Plane data are not ready")
    layer_indices = tuple(int(value) for value in args.layers.split(","))
    if not layer_indices or len(set(layer_indices)) != len(layer_indices):
        raise ValueError("invalid layer selection")
    frames = [pd.read_parquet(args.state_dir / f"{split}.parquet")
              for split in ("train", "validation")]
    values = [plain(row) for row in pd.concat(frames, ignore_index=True).to_dict("records")]
    balanced = sorted(values, key=lambda value: (-int(value["num_images"]), str(value["uid"])))
    selected = [value for index, value in enumerate(balanced) if index % args.shards == args.shard]
    selected.sort(key=lambda value: (int(value["num_images"]), str(value["uid"])))

    processor = AutoProcessor.from_pretrained(
        args.model, trust_remote_code=True, use_fast=True,
        fix_mistral_regex=False,
    )
    processor.tokenizer.padding_side = "left"
    configure_pixels(processor, args.max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True,
        attn_implementation="flash_attention_2",
    ).eval()
    image_token_id = int(getattr(model.config, "image_token_id"))
    ids, splits, sources, turns, labels = [], [], [], [], []
    state_targets, event_targets, event_masks, features = [], [], [], []
    started = time.time()
    completed = 0
    for group in chunks(selected, args.batch_size):
        batch = [{"messages": processor_messages(value["messages"])} for value in group]
        inputs = {key: value.to("cuda") for key, value in encode_batch(processor, batch).items()}
        with torch.inference_mode():
            outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        selected_layers = []
        for index in layer_indices:
            try:
                selected_layers.append(outputs.hidden_states[index])
            except IndexError as error:
                raise ValueError(f"model lacks selected layer {index}") from error
        attention = inputs["attention_mask"].to(selected_layers[0].dtype).unsqueeze(-1)
        image_mask = (inputs["input_ids"] == image_token_id).to(selected_layers[0].dtype).unsqueeze(-1)
        if bool((image_mask.sum(dim=1) == 0).any()):
            raise RuntimeError("State Plane input has no image tokens")
        pooled = []
        for hidden in selected_layers:
            pooled.append(hidden[:, -1, :])
            pooled.append((hidden * image_mask).sum(dim=1) / image_mask.sum(dim=1))
            pooled.append((hidden * attention).sum(dim=1) / attention.sum(dim=1))
        matrix = torch.cat(pooled, dim=-1).float().cpu().numpy().astype(np.float16)
        features.append(matrix)
        for value in group:
            ids.append(str(value["uid"])); splits.append(str(value["split"]))
            sources.append(str(value["source_uid"])); turns.append(int(value["endpoint_turn"]))
            labels.append(int(value["entity_label_index"]))
            state_targets.append(list(map(float, value["state_target"])))
            event_targets.append(list(map(int, value["event_target"])))
            event_masks.append(list(map(int, value["event_mask"])))
        completed += len(group)
        print(f"[{args.shard}] {completed}/{len(selected)}", flush=True)
        del outputs, inputs
    matrix = np.concatenate(features, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        ids=np.asarray(ids), splits=np.asarray(splits), sources=np.asarray(sources),
        turns=np.asarray(turns, dtype=np.int16), labels=np.asarray(labels, dtype=np.int16),
        state_targets=np.asarray(state_targets, dtype=np.float32),
        event_targets=np.asarray(event_targets, dtype=np.int16),
        event_masks=np.asarray(event_masks, dtype=np.int8), features=matrix,
    )
    marker = {
        "format": FORMAT,
        "status": "complete",
        "scientific_question_id": "SQ1",
        "shard": args.shard,
        "shards": args.shards,
        "endpoints": len(ids),
        "feature_shape": list(matrix.shape),
        "feature_dtype": str(matrix.dtype),
        "layers": list(layer_indices),
        "pooling_per_layer": ["last", "image_mean", "attention_mean"],
        "query_independent": True,
        "state_report_sha256": sha256(args.state_dir / "REPORT.json"),
        "model_marker_sha256": resolve_checkpoint_identity(args.model),
        "output_sha256": sha256(args.output),
        "seconds": time.time() - started,
    }
    args.output.with_suffix(".json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    print(json.dumps(marker, sort_keys=True))


if __name__ == "__main__":
    main()
