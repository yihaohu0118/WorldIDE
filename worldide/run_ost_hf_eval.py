"""Complete causal OST inference with one Transformers model per GPU shard.

The original question, previous generated replies, chronological images and
visible typed-answer instruction are kept in each conversation. Predictions
are written atomically per scan for resumable official scoring.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from .checkpoint_identity import assert_model_dir_readable, resolve_checkpoint_identity
from .run_typed_leaf_eval_batched import atomic_json


MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 256 * 28 * 28
FORMAT = "arr_spatial.worldide_ost_hf_inference.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def conversations(path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("OST annotation must contain a list")
    grouped: dict[str, dict[str, Any]] = {}
    for raw in rows:
        scan_id = str(raw["scan_id"])
        record = grouped.setdefault(scan_id, {
            "scan_id": scan_id, "system_prompt": raw["system_prompt"],
            "user_message": [],
        })
        if record["system_prompt"] != raw["system_prompt"]:
            raise ValueError("system prompt changed within a scan")
        turn = dict(raw)
        turn["image_paths"] = list(turn.pop("new_observations"))
        turn["prompt"] = turn.pop("user_message")
        record["user_message"].append(turn)
    for record in grouped.values():
        record["user_message"].sort(key=lambda row: int(row["turn_id"]))
        actual = [int(row["turn_id"]) for row in record["user_message"]]
        if actual != list(range(1, len(actual) + 1)):
            raise ValueError("noncontiguous turn ids")
    return grouped


def user_turn(system_prompt: str, turn: dict, image_root: Path) -> dict:
    content = [{"type": "text", "text": system_prompt}]
    for relative in turn["image_paths"]:
        path = image_root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        content.append({"type": "image", "image": str(path)})
    content.append({"type": "text", "text": turn["prompt"]})
    return {"role": "user", "content": content}


def infer_group(model, processor, scans: list[dict], image_root: Path,
                max_new_tokens: int, max_model_len: int) -> list[dict]:
    """Advance independent OST conversations one causal turn at a time in batch."""

    import torch
    from PIL import Image

    histories: list[list[dict]] = [[] for _ in scans]
    cached_images: list[list[Any]] = [[] for _ in scans]
    rounds = max(len(scan["user_message"]) for scan in scans)
    for round_index in range(rounds):
        active = [i for i, scan in enumerate(scans)
                  if round_index < len(scan["user_message"])]
        rendered, all_images = [], []
        for index in active:
            scan = scans[index]
            turn = scan["user_message"][round_index]
            histories[index].append(user_turn(scan["system_prompt"], turn, image_root))
            for relative in turn["image_paths"]:
                with Image.open(image_root / relative) as image:
                    cached_images[index].append(image.convert("RGB"))
            rendered.append(processor.apply_chat_template(
                histories[index], tokenize=False,
                add_generation_prompt=True, add_vision_id=True,
            ))
            all_images.extend(cached_images[index])
        inputs = processor(
            text=rendered, images=all_images,
            padding=True, return_tensors="pt",
        )
        if any(
            int(tokens) + max_new_tokens > max_model_len
            for tokens in inputs["attention_mask"].sum(dim=1)
        ):
            raise RuntimeError("OST causal prefix exceeds max model length")
        inputs = {key: value.to("cuda") for key, value in inputs.items()}
        width = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            generated = model.generate(
                **inputs, do_sample=False, max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        replies = processor.batch_decode(
            generated[:, width:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        for index, reply in zip(active, replies, strict=True):
            turn = scans[index]["user_message"][round_index]
            turn["response"] = reply.strip()
            turn["causal_support_view"] = "full"
            turn["causal_support_total_turns"] = int(turn["turn_id"])
            turn["causal_support_selected_turns"] = list(
                range(1, int(turn["turn_id"]) + 1)
            )
            histories[index].append({"role": "assistant", "content": reply.strip()})
        del inputs, generated
    for scan in scans:
        scan["inference_format"] = FORMAT
        scan["causal_support_view"] = "full"
        scan["decoding"] = "greedy_transformers"
    for images in cached_images:
        for image in images:
            image.close()
    return scans


def main() -> int:
    import torch
    from PIL import ImageFile
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--batch-scans", type=int, default=4)
    parser.add_argument("--max-scans", type=int, default=0,
                        help="bound a smoke run; zero processes the assigned complete shard")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard assignment")
    if args.batch_scans < 1:
        raise ValueError("batch-scans must be positive")
    assert_model_dir_readable(args.model)
    model_identity = resolve_checkpoint_identity(args.model)
    if not args.image_root.is_dir():
        raise FileNotFoundError(args.image_root)

    grouped = conversations(args.annotation)
    assigned = sorted(grouped)[args.shard_index::args.shard_count]
    if args.max_scans:
        assigned = assigned[:args.max_scans]
    pending = [scan for scan in assigned if not (args.output / f"{scan}.json").is_file()]
    args.output.mkdir(parents=True, exist_ok=True)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
    processor.tokenizer.padding_side = "left"
    processor.image_processor.size = {
        "shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS,
    }
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="flash_attention_2",
    ).eval()
    started = time.time()
    completed = 0
    for start in range(0, len(pending), args.batch_scans):
        ids = pending[start:start + args.batch_scans]
        scans = infer_group(
            model, processor, [grouped[scan_id] for scan_id in ids],
            args.image_root, args.max_new_tokens, args.max_model_len,
        )
        for scan_id, scan in zip(ids, scans, strict=True):
            atomic_json(args.output / f"{scan_id}.json", scan)
            completed += 1
        if completed % 12 == 0 or completed == len(pending):
            print(f"[{args.shard_index}] {completed}/{len(pending)} scans", flush=True)
    atomic_json(args.output.parent / f"DONE_{args.shard_index}.json", {
        "format": FORMAT, "status": "complete",
        "shard_index": args.shard_index, "shard_count": args.shard_count,
        "assigned_scans": len(assigned), "new_scans": len(pending),
        "annotation_sha256": sha256(args.annotation),
        "model_identity_sha256": model_identity,
        "model_config_sha256": sha256(args.model / "config.json"),
        "engine": "transformers_bf16_flash_attention_2",
        "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "batch_scans": args.batch_scans,
        "max_pixels": MAX_PIXELS,
        "seconds": time.time() - started,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
