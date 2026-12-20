#!/usr/bin/env python3
"""Minimal plug-and-play inference script for WorldIDE-Qwen3-VL-8B (arXiv:2611.41228).

Supports loading directly from a Hugging Face Hub repo ID (e.g.
``yihsh/WorldIDE-Qwen3-VL-8B``) or a local checkpoint directory, with the
paper's exact greedy decoding and visual resolution budget.

Examples:
  python scripts/eval/infer_worldide.py \
      --model yihsh/WorldIDE-Qwen3-VL-8B \
      --images frame_00.jpg frame_01.jpg frame_02.jpg \
      --question "After the camera turned right, which side is the sofa on?"

  python scripts/eval/infer_worldide.py \
      --model /path/to/WorldIDE-Qwen3-VL-8B \
      --image-dir /path/to/chronological_frames \
      --question "Which object appeared first: the chair or the table?"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(images: List[Path], image_dir: Path | None, max_frames: int) -> List[Path]:
    paths: List[Path] = list(images)
    if image_dir is not None:
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        discovered = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        paths.extend(discovered)
    if not paths:
        raise ValueError("Provide at least one image via --images or --image-dir")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
    if max_frames > 0 and len(paths) > max_frames:
        # Deterministic uniform causal sampling preserving endpoints.
        step = (len(paths) - 1) / max(1, max_frames - 1)
        indices = sorted({round(i * step) for i in range(max_frames)})
        paths = [paths[i] for i in indices]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="yihsh/WorldIDE-Qwen3-VL-8B",
        help="Hugging Face repo ID or local directory for WorldIDE-Qwen3-VL-8B.",
    )
    parser.add_argument("--images", nargs="*", type=Path, default=[], help="Ordered visual history frames.")
    parser.add_argument("--image-dir", type=Path, default=None, help="Directory of chronologically ordered frames.")
    parser.add_argument("--question", required=True, help="Spatial query text.")
    parser.add_argument("--max-frames", type=int, default=32, help="Maximum frames to feed (0 disables subsampling).")
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28, help="Min visual pixels per frame.")
    parser.add_argument("--max-pixels", type=int, default=256 * 28 * 28, help="Max visual pixels per frame (200704).")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--attn-implementation", default="flash_attention_2", help="flash_attention_2 or sdpa.")
    args = parser.parse_args()

    frame_paths = collect_images(args.images, args.image_dir, args.max_frames)

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=True,
        use_fast=True,
        fix_mistral_regex=False,
    )
    processor.image_processor.size = {
        "shortest_edge": int(args.min_pixels),
        "longest_edge": int(args.max_pixels),
    }

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    ).eval()

    pil_images = []
    try:
        for p in frame_paths:
            with Image.open(p) as im:
                pil_images.append(im.convert("RGB"))
        content = [{"type": "image", "image": im} for im in pil_images]
        content.append({"type": "text", "text": args.question})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            add_vision_id=True,
        )
        inputs = processor(
            text=[text],
            images=pil_images,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        width = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
            )
        answer = processor.batch_decode(
            generated[:, width:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        print(answer)
    finally:
        for im in pil_images:
            im.close()


if __name__ == "__main__":
    main()
