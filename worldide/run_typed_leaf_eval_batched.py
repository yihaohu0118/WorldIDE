"""Batched Transformers evaluation for a WorldIDE typed-leaf checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    temporary.replace(path)


def configure_pixels(processor, maximum: int) -> None:
    size = getattr(processor.image_processor, "size", None)
    if not isinstance(size, dict) or int(size.get("shortest_edge", 0)) <= 0:
        raise RuntimeError("processor image-size contract is unavailable")
    processor.image_processor.size = {
        "shortest_edge": int(size["shortest_edge"]), "longest_edge": int(maximum),
    }


def chunks(values: list[dict], size: int):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def image_count(value: dict) -> int:
    return sum(
        content.get("type") == "image"
        for message in value["messages"]
        for content in message.get("content") or []
    )


def encode_batch(processor, values: list[dict]) -> dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    rendered, all_images = [], []
    for value in values:
        messages = value["messages"]
        rendered.append(processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        ))
        images, videos, _ = process_vision_info(
            messages, image_patch_size=processor.image_processor.patch_size,
            return_video_kwargs=True, return_video_metadata=True,
        )
        if videos:
            raise RuntimeError("typed-leaf cases must contain images, not videos")
        all_images.extend(images or [])
    kwargs = {
        "text": rendered, "padding": True, "return_tensors": "pt",
    }
    if all_images:
        kwargs["images"] = all_images
    return processor(**kwargs)


def main() -> int:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.batch_size < 1:
        raise ValueError("invalid shard or batch size")
    ready = json.loads((args.data_dir / "DATA_READY.json").read_text())
    if ready.get("status") != "DATA_READY" or ready.get("current_target_in_prompt") is not False:
        raise ValueError("typed-leaf data are not ready")
    values = [
        json.loads(line) for line in (args.data_dir / "cases.jsonl").read_text().splitlines()
        if line.strip()
    ]
    selected = [
        value for index, value in enumerate(values)
        if index % args.shards == args.shard
        and not (args.output_dir / f"{value['id']}.json").exists()
    ]
    selected.sort(key=lambda value: (image_count(value), len(value["messages"]), value["id"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(
        args.model, trust_remote_code=True, use_fast=True,
    )
    processor.tokenizer.padding_side = "left"
    configure_pixels(processor, args.max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="flash_attention_2",
    ).eval()
    started = time.time()
    completed = 0
    for group in chunks(selected, args.batch_size):
        inputs = {
            key: raw.to("cuda") for key, raw in encode_batch(processor, group).items()
        }
        width = int(inputs["input_ids"].shape[1])
        before = time.time()
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, use_cache=True,
            )
        replies = processor.batch_decode(
            generated[:, width:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        elapsed = time.time() - before
        for row, value in enumerate(group):
            atomic_json(args.output_dir / f"{value['id']}.json", {
                "format": "arr_spatial.worldide_typed_leaf_prediction.v1",
                "status": "complete", "id": value["id"],
                "source_id": value["source_id"], "turn_id": value["turn_id"],
                "operator_family": value["operator_family"],
                "question_type": value["question_type"], "target": value["target"],
                "reply": replies[row].strip(),
                "input_tokens": int(inputs["attention_mask"][row].sum()),
                "output_tokens": int(generated.shape[1] - width),
                "seconds": elapsed / len(group), "batch_size": len(group),
                "engine": "transformers_batched",
            })
            completed += 1
        print(f"[{args.shard}] {completed}/{len(selected)} batch={len(group)}", flush=True)
        del inputs, generated
    atomic_json(args.output_dir / f"DONE_BATCHED_{args.shard}.json", {
        "format": "arr_spatial.worldide_typed_leaf_shard.v1",
        "status": "complete", "model": str(args.model.resolve()),
        "shard": args.shard, "shards": args.shards,
        "cases": len(selected), "seconds": time.time() - started,
        "batch_size": args.batch_size, "engine": "transformers_batched",
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
