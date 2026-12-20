"""Matched, cache-only UCS-Bench model inference on all causal questions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
import time
import zipfile

from .cache_ucs_frames import packet_key, atomic_json
from .checkpoint_identity import assert_model_dir_readable, resolve_checkpoint_identity


MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 256 * 28 * 28
LABEL = re.compile(r"^\s*(?:answer\s*:\s*)?([A-E])(?:\b|[.):])", re.IGNORECASE)
FORMAT = "arr_spatial.worldide_ucs_hf_inference.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prompt(question: str, options: dict[str, str]) -> str:
    labels = tuple(options)
    if labels != tuple("ABCDE"[:len(options)]):
        raise ValueError("UCS options are not contiguous from A")
    choices = "\n".join(f"{label}. {value}" for label, value in options.items())
    return (
        "You are evaluating a video understanding task. Based on the video frames "
        "provided, answer the following multiple choice question.\n\n"
        f"Question: {question}\n\nOptions:\n{choices}\n\nInstructions:\n"
        "- Respond with ONLY the letter of your answer (e.g., \"A\" or \"B\").\n"
        "- Do not include any explanation or additional text.\n\nYour answer:"
    )


def predict_label(reply: str, options: dict[str, str]) -> str:
    stripped = reply.strip().upper()
    if stripped in options:
        return stripped
    match = LABEL.match(reply)
    value = match.group(1).upper() if match else ""
    return value if value in options else ""


def prediction_path(directory: Path, qid: str) -> Path:
    return directory / f"{hashlib.sha256(qid.encode()).hexdigest()}.json"


def prepare(processor, rows: list[dict], cache_dir: Path):
    from PIL import Image

    conversations, image_batches, counts = [], [], []
    for row in rows:
        query_time = max(float(value) for value in row["query_times"])
        cache = cache_dir / f"{packet_key(str(row['video_path']), query_time)}.zip"
        if not cache.is_file():
            raise FileNotFoundError(f"UCS cache-only miss: {cache}")
        with zipfile.ZipFile(cache) as packet:
            metadata = json.loads(packet.read("meta.json"))
            if metadata.get("encoding") != "jpeg_rgb_q90":
                raise ValueError(f"invalid UCS frame encoding: {cache}")
            images = [
                Image.open(BytesIO(packet.read(f"frame_{index:03d}.jpg"))).convert("RGB")
                for index in range(len(metadata["indices"]))
            ]
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt(row["question"], row["options"])})
        conversations.append(processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True,
        ))
        image_batches.append(images)
        counts.append(len(images))
    inputs = processor(
        text=conversations, images=image_batches,
        padding=True, return_tensors="pt",
    )
    return inputs, counts, image_batches


def prepared_batches(rows: list[dict], batch_size: int, cache_dir: Path,
                     processors: list):
    """Prepare future batches on distinct processors while the GPU generates."""

    batches = [rows[index:index + batch_size] for index in range(0, len(rows), batch_size)]
    if not batches:
        return
    workers = len(processors)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            index: pool.submit(prepare, processors[index], batches[index], cache_dir)
            for index in range(min(workers, len(batches)))
        }
        for index, batch in enumerate(batches):
            inputs, counts, images = futures.pop(index).result()
            following = index + workers
            if following < len(batches):
                futures[following] = pool.submit(
                    prepare, processors[index % workers], batches[following], cache_dir,
                )
            yield index * batch_size, batch, inputs, counts, images


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prefetch-workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard")
    if not 1 <= args.batch_size <= 8:
        raise ValueError("batch size must be 1..8")
    assert_model_dir_readable(args.model)
    model_identity = resolve_checkpoint_identity(args.model)
    ready = json.loads((args.cache_dir / "DATA_READY.json").read_text())
    if (ready.get("status") != "DATA_READY"
            or ready.get("expected_packets") != 7287
            or ready.get("cache_format") != "jpeg90_zip"):
        raise ValueError("complete UCS frame cache is not ready")
    if ready.get("questions_sha256") != sha256(args.questions):
        raise ValueError("UCS questions differ from frame cache source")
    rows = [json.loads(line) for line in args.questions.open() if line.strip()]
    if len(rows) != 8114 or len({str(row["qid"]) for row in rows}) != len(rows):
        raise ValueError("UCS question population is incomplete")
    assigned = rows[args.shard_index::args.shard_count]
    if args.max_rows:
        assigned = assigned[:args.max_rows]
    args.output.mkdir(parents=True, exist_ok=True)
    pending = [row for row in assigned if not prediction_path(args.output, str(row["qid"])).is_file()]

    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
    processor.tokenizer.padding_side = "left"
    processor.image_processor.size = {
        "shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS,
    }
    prep_processors = [
        AutoProcessor.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
        for _ in range(args.prefetch_workers)
    ]
    for prep_processor in prep_processors:
        prep_processor.tokenizer.padding_side = "left"
        prep_processor.image_processor.size = {
            "shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS,
        }
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="flash_attention_2",
    ).eval()
    started = time.monotonic()
    for start, batch, inputs, frame_counts, image_batches in prepared_batches(
        pending, args.batch_size, args.cache_dir, prep_processors,
    ):
        input_tokens = [int(value) for value in inputs["attention_mask"].sum(dim=1)]
        if max(input_tokens) + args.max_new_tokens > args.max_model_len:
            raise RuntimeError("UCS causal input exceeds frozen model length")
        inputs = {key: value.to("cuda") for key, value in inputs.items()}
        width = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            generated = model.generate(
                **inputs, do_sample=False, use_cache=True,
                max_new_tokens=args.max_new_tokens,
            )
        replies = processor.batch_decode(
            generated[:, width:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        for row, raw, frames, tokens in zip(
            batch, replies, frame_counts, input_tokens, strict=True,
        ):
            qid = str(row["qid"])
            atomic_json(prediction_path(args.output, qid), {
                "format": FORMAT, "qid": qid,
                "video_uid": row["video_uid"],
                "query_timestamp": row["query_timestamp"],
                "predicted_label": predict_label(raw, row["options"]),
                "raw_reply": raw.strip(), "frames": frames,
                "input_tokens": tokens, "decoding": "greedy_transformers",
            })
        for images in image_batches:
            for image in images:
                image.close()
        if (start // args.batch_size) % 10 == 0 or start + len(batch) == len(pending):
            print(f"[{args.shard_index}] {start + len(batch)}/{len(pending)} questions", flush=True)
    atomic_json(args.output.parent / f"DONE_{args.shard_index}.json", {
        "format": FORMAT, "status": "complete",
        "shard_index": args.shard_index, "shard_count": args.shard_count,
        "assigned_questions": len(assigned), "new_questions": len(pending),
        "model_identity_sha256": model_identity,
        "model_config_sha256": sha256(args.model / "config.json"),
        "questions_sha256": sha256(args.questions),
        "cache_ready_sha256": sha256(args.cache_dir / "DATA_READY.json"),
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
        "prefetch_workers": args.prefetch_workers,
        "max_model_len": args.max_model_len, "seconds": round(time.monotonic() - started, 2),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    })


if __name__ == "__main__":
    main()
