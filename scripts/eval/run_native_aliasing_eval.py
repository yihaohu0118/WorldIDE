#!/usr/bin/env python3
"""Run frozen native VLM readout on taskblind-v3 aliasing cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any


def plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def processor_messages(messages: Any, media_root: Path | None = None) -> list[dict[str, Any]]:
    values = plain(messages)
    for message in values:
        for item in message.get("content", []):
            if item.get("image") is None:
                item.pop("image", None)
            elif media_root is not None and str(item["image"]).startswith("media/"):
                item["image"] = str((media_root / str(item["image"])).resolve())
            if item.get("text") is None:
                item.pop("text", None)
            if item.get("image_role") is None:
                item.pop("image_role", None)
    return values


def chunks(values: list[dict[str, Any]], size: int):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def encode(processor, values: list[dict[str, Any]], media_root: Path | None = None) -> dict[str, Any]:
    from qwen_vl_utils import process_vision_info
    rendered, all_images = [], []
    for value in values:
        messages = processor_messages(value["messages"], media_root=media_root)
        rendered.append(processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True))
        images, videos, _ = process_vision_info(
            messages, image_patch_size=processor.image_processor.patch_size,
            return_video_kwargs=True, return_video_metadata=True)
        if videos:
            raise RuntimeError("aliasing cases use images only")
        all_images.extend(images or [])
    kwargs = {"text": rendered, "padding": True, "return_tensors": "pt"}
    if all_images:
        kwargs["images"] = all_images
    return processor(**kwargs)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_identity(model_dir: Path) -> str:
    for name in ("MATERIALIZATION_COMPLETE.json", "model.safetensors.index.json", "config.json"):
        candidate = model_dir / name
        if candidate.is_file():
            return sha256(candidate)
    return hashlib.sha256(str(model_dir).encode()).hexdigest()


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--media-root", type=Path, default=None, help="Base directory for portable media/... paths.")
    args = parser.parse_args()
    if args.output.exists() or not 0 <= args.shard < args.shards:
        raise ValueError("invalid shard or existing output")
    values = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    selected = [value for index, value in enumerate(values) if index % args.shards == args.shard]
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
    processor.tokenizer.padding_side = "left"
    size = processor.image_processor.size
    processor.image_processor.size = {"shortest_edge": int(size["shortest_edge"]),
                                      "longest_edge": args.max_pixels}
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True,
        attn_implementation="flash_attention_2").eval()
    output = []
    started = time.time()
    for group in chunks(selected, args.batch_size):
        inputs = {key: value.to("cuda") for key, value in encode(processor, group, media_root=args.media_root).items()}
        width = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=12, do_sample=False, use_cache=True)
        replies = processor.batch_decode(generated[:, width:], skip_special_tokens=True)
        for case, reply in zip(group, replies):
            output.append({
                "case_id": case["case_id"], "arm": args.arm,
                "state_uid": case["state_uid"], "physical_scene_key": case["physical_scene_key"],
                "operator": case["operator"], "arguments": case["arguments"],
                "target": case["target"], "response": reply.strip(),
            })
        print(f"[{args.shard}] {len(output)}/{len(selected)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in output))
    temporary.replace(args.output)
    marker = {
        "format": "arr_spatial.native_aliasing_eval_shard.v1", "status": "complete",
        "arm": args.arm, "shard": args.shard, "shards": args.shards,
        "cases": len(output), "cases_sha256": sha256(args.cases),
        "model_marker_sha256": checkpoint_identity(args.model),
        "output_sha256": sha256(args.output), "seconds": time.time() - started,
    }
    args.output.with_suffix(".json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    print(json.dumps(marker, sort_keys=True))


if __name__ == "__main__":
    main()
