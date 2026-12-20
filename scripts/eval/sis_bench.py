"""Cache and evaluate SIS-Bench with the official 32-image input and scorer."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from collections import deque
import itertools
import io
import hashlib
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vocabulary_sha(model):
    raw = json.loads((Path(model) / "tokenizer.json").read_text())
    identity = {"vocab": raw["model"]["vocab"], "added_tokens": raw["added_tokens"], "decoder": raw["decoder"]}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def official(code):
    sys.path.insert(0, str(Path(code) / "lora"))
    from src.eval import eval as evaluator
    spec = importlib.util.spec_from_file_location("sis_official_dataset", Path(code) / "eval/src/uav/vqa/uav_dataset.py")
    dataset_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dataset_module)
    return evaluator, dataset_module


def init_prepare(code, model, media, cache):
    global PREP
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    evaluator, dataset_module = official(code)
    processor = AutoProcessor.from_pretrained(model, local_files_only=True, fix_mistral_regex=False)
    dataset = object.__new__(dataset_module.SISBenchDataset)
    dataset.frames_dir, dataset.max_frames, dataset.min_frames = media, 32, 8
    dataset.image_size = None
    dataset.min_pixels, dataset.max_pixels = 256 * 28 * 28, 512 * 28 * 28
    dataset.prompt_template = dataset_module.UAV_PROMPT_TEMPLATES["default"]
    PREP = evaluator, processor, dataset, Path(cache)


def prepare_video(job):
    import torch
    evaluator, processor, dataset, cache = PREP
    video, rows = job
    key = hashlib.sha256(video.encode()).hexdigest()[:24]
    receipt = cache / "packets" / (key + ".json")
    packet = receipt.with_suffix(".pt.gz")
    if receipt.exists() and packet.exists():
        return json.loads(receipt.read_text())
    source = dataset._resolve_video_input(rows[0])
    if source is None:
        return None
    frames = dataset._load_images(rows[0])
    if not 1 <= len(frames) <= 32:
        raise ValueError(f"Invalid frame coverage: {video}: {len(frames)}")
    items, vision = [], None
    for row in rows:
        prompt = dataset.prompt_template.format(question=row["question"], options_str=dataset._format_options(row["options"]))
        messages = [{"role": "user", "content": [{"type": "image", "image": image} for image in frames] + [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Match the main official QwenVL adapter's image conversion call.
        from qwen_vl_utils import process_vision_info
        images, videos = process_vision_info(messages)
        assert not videos
        inputs = dict(processor(text=[text], images=images, return_tensors="pt", padding=True))
        current = {k: inputs.pop(k) for k in ("pixel_values", "image_grid_thw")}
        if vision is None:
            # The Qwen visual encoder casts the official float inputs to its bf16 weights.
            vision = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in current.items()}
        elif not torch.equal(vision["image_grid_thw"], current["image_grid_thw"]):
            raise ValueError("Question-dependent video grid")
        if any(not torch.is_tensor(v) for v in inputs.values()):
            raise TypeError(f"Unsupported processor outputs: {inputs.keys()}")
        meta = {**row, "id": row["question_id"], "num_frames": len(frames)}
        items.append({"id": row["question_id"], "inputs": inputs, "metadata": meta})
    tmp = packet.with_suffix(f".tmp.{os.getpid()}")
    with gzip.open(tmp, "wb", compresslevel=1) as handle:
        torch.save({"vision": vision, "items": items}, handle)
    tmp.replace(packet)
    result = {"key": key, "video": video, "questions": len(items), "ids": [i["id"] for i in items],
              "frames": len(frames), "bytes": packet.stat().st_size}
    atomic(receipt, result)
    return result


def prepare(args):
    rows = [json.loads(x) for x in args.annotation.read_text().splitlines() if x.strip()]
    groups = defaultdict(list)
    for row in rows:
        groups[row["video_name"]].append(row)
    assert len(rows) == 4856 and len({r["question_id"] for r in rows}) == 4856
    excluded = set()
    if args.media_audit:
        audit = json.loads(args.media_audit.read_text())
        assert audit["checked_videos"] == len(groups)
        excluded = {x["video"] for x in audit["bad"]}
    failed_rows = [r for r in rows if r["video_name"] in excluded]
    groups = {v: rs for v, rs in groups.items() if v not in excluded}
    expected_videos = len(groups)
    args.cache.mkdir(parents=True, exist_ok=True)
    (args.cache / "packets").mkdir(exist_ok=True)
    started, done = time.time(), {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_prepare,
                             initargs=(str(args.code), str(args.model), str(args.media), str(args.cache))) as pool:
        while len(done) < len(groups):
            pending = {pool.submit(prepare_video, (v, r)): v for v, r in groups.items() if v not in done}
            for future in as_completed(pending):
                result = future.result()
                if result is not None:
                    done[result["video"]] = result
                    if len(done) % 20 == 0:
                        atomic(args.cache / "PROGRESS.json", {"videos": len(done), "expected": expected_videos,
                               "questions": sum(x["questions"] for x in done.values()), "updated": time.time()})
            if len(done) < len(groups):
                if time.time() - started > args.wait_seconds:
                    raise RuntimeError(f"Missing media: {len(done)}/{expected_videos}")
                time.sleep(15)
    result = {"status": "DATA_READY", "format": "worldide.sis.cache.v1", "questions": 4856-len(failed_rows), "videos": expected_videos,
              "official_questions": 4856, "complete_media": not failed_rows,
              "scope": "available_media_only" if failed_rows else "complete_official_split", "failed_media_questions": failed_rows,
              "annotation_sha256": sha(args.annotation), "official_code_revision": "df449787ebe0e4d536509683cd3331f1bb52f8bd",
              "dataset_revision": "da50acd6e80cf27413caa27cf90aaf9a6d04e16b",
              "dataset_code_sha256": sha(args.code / "eval/src/uav/vqa/uav_dataset.py"),
              "scorer_code_sha256": sha(args.code / "lora/src/eval/eval.py"),
              "processor": str(args.model), "processor_config_sha256": sha(args.model / "preprocessor_config.json"),
              "tokenizer_sha256": sha(args.model / "tokenizer.json"), "vocabulary_sha256": vocabulary_sha(args.model),
              "max_frames": 32, "min_frames": 1,
              "min_pixels": 200704, "max_pixels": 401408, "prompt_style": "official_main_default",
              "input_representation": "32 sampled images, matching official main Qwen adapter",
              "packets": sorted(done.values(), key=lambda x: x["key"]), "finished": time.time()}
    contract = {k: result[k] for k in ("annotation_sha256", "dataset_code_sha256", "scorer_code_sha256", "tokenizer_sha256", "vocabulary_sha256", "max_frames", "min_pixels", "max_pixels", "prompt_style")}
    result["protocol_sha256"] = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    atomic(args.cache / "DATA_READY.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "packets"}), flush=True)


def evaluate(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig
    torch.set_num_threads(2)
    ready_path = args.cache / ("SMOKE_READY.json" if args.probe else "DATA_READY.json")
    ready = json.loads(ready_path.read_text())
    if args.probe:
        assert args.limit > 0 and ready["status"] == "SMOKE_READY"
    else:
        assert ready["status"] == "DATA_READY" and ready["official_questions"] == 4856
        assert ready["complete_media"] or args.allow_media_failure
    assert ready["vocabulary_sha256"] == vocabulary_sha(args.model), "token IDs differ from frozen inputs"
    assigned = ready["packets"][args.shard::args.shards]
    args.output.mkdir(parents=True, exist_ok=True)
    pred = args.output / "predictions"
    pred.mkdir(exist_ok=True)
    selected = [rec for rec in assigned if any(not (pred / (q + ".json")).exists() for q in rec["ids"])]
    tokenizer = AutoTokenizer.from_pretrained(ready["processor"], local_files_only=True, fix_mistral_regex=False)
    generation_config = GenerationConfig.from_pretrained(ready["processor"], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, local_files_only=True,
            dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="flash_attention_2").eval()
    marker = next(
        (args.model / name for name in ("MATERIALIZATION_COMPLETE.json", "model.safetensors.index.json", "config.json")
         if (args.model / name).is_file()),
        None,
    )
    if marker is None:
        raise FileNotFoundError(f"No checkpoint identity file found in {args.model}")
    identity = sha(marker)
    started, count, compute_seconds = time.time(), 0, 0.0
    cache_identity = ready.get("protocol_sha256", sha(ready_path))

    def load_packet(rec):
        plain = args.cache / "packets" / (rec["key"] + ".pt")
        if plain.exists():
            return torch.load(plain, map_location="cpu", weights_only=True)
        with gzip.open(args.cache / "packets" / (rec["key"] + ".pt.gz"), "rb") as handle:
            # torch.load seeks inside its ZIP container; a GzipFile would
            # repeatedly inflate the same video tensor after backward seeks.
            raw = handle.read()
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    def rows_with_prefetch():
        records = iter(selected)
        with ThreadPoolExecutor(max_workers=2) as pool:
            queue = deque(pool.submit(load_packet, rec) for rec in itertools.islice(records, 4))
            while queue:
                packet = queue.popleft().result()
                nxt = next(records, None)
                if nxt is not None:
                    queue.append(pool.submit(load_packet, nxt))
                for row in packet["items"]:
                    if not (pred / (row["id"] + ".json")).exists():
                        yield {**row, "vision": packet["vision"]}

    all_rows = rows_with_prefetch()
    if args.limit:
        all_rows = itertools.islice(all_rows, args.limit)
    while batch := list(itertools.islice(all_rows, args.batch_size)):
        width = max(x["inputs"]["input_ids"].shape[1] for x in batch)
        inputs = {}
        for name in batch[0]["inputs"]:
            tensors = []
            for row in batch:
                x = row["inputs"][name]
                if x.ndim != 2 or x.shape[0] != 1:
                    raise ValueError(f"Unsupported text tensor: {name}: {x.shape}")
                value = tokenizer.pad_token_id if name == "input_ids" else 0
                tensors.append(torch.nn.functional.pad(x, (width - x.shape[1], 0), value=value))
            inputs[name] = torch.cat(tensors).to("cuda")
        for name in batch[0]["vision"]:
            inputs[name] = torch.cat([row["vision"][name] for row in batch]).to("cuda")
        tick = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(**inputs, generation_config=generation_config, max_new_tokens=128, do_sample=False, use_cache=True)
        replies = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
        elapsed = time.time() - tick
        compute_seconds += elapsed
        for row, reply in zip(batch, replies):
            atomic(pred / (row["id"] + ".json"), {"id": row["id"], "response": reply,
                   "metadata": row["metadata"], "model_identity": identity,
                   "cache_sha256": cache_identity, "seconds_per_item": elapsed / len(batch)})
            count += 1
        print(f"shard={args.shard} new={count} batch={len(batch)} compute_seconds={elapsed:.3f}", flush=True)
        del inputs, generated
    if args.limit:
        atomic(args.output / f"SMOKE_{args.shard}.json", {"status": "complete", "questions": count,
               "peak_hbm": torch.cuda.max_memory_allocated(), "seconds": time.time() - started,
               "compute_seconds": compute_seconds, "batch_size": args.batch_size})
        return
    expected = [q for p in assigned for q in p["ids"]]
    assert all((pred / (q + ".json")).exists() for q in expected)
    atomic(args.output / f"DONE_{args.shard}.json", {"status": "complete", "questions": len(expected),
           "model_identity": identity, "shard": args.shard, "shards": args.shards,
           "peak_hbm": torch.cuda.max_memory_allocated(), "seconds": time.time() - started,
           "compute_seconds": compute_seconds, "batch_size": args.batch_size})


def score(args):
    evaluator, _ = official(args.code)
    ready = json.loads((args.cache / "DATA_READY.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted((args.output / "predictions").glob("*.json"))]
    expected = {q for p in ready["packets"] for q in p["ids"]}
    assert len(rows) == len(expected) == ready["questions"]
    assert {r["id"] for r in rows} == expected
    assert len({r["model_identity"] for r in rows}) == 1
    assert {r["cache_sha256"] for r in rows} == {ready["protocol_sha256"]}
    assert sha(args.code / "lora/src/eval/eval.py") == ready["scorer_code_sha256"]
    scores = evaluator.compute_accuracy(rows)
    result = {"status": "complete" if ready["complete_media"] else "media_incomplete", "format": "worldide.sis.result.v1", "scientific_question_id": "SQ4",
              "complete_coverage": ready["complete_media"], "questions": len(rows), "videos": ready["videos"],
              "model_identity": rows[0]["model_identity"], "official_scores": scores,
              "cache_sha256": sha(args.cache / "DATA_READY.json"),
              "invalid_answers": sum(evaluator.extract_answer(r["response"]) is None for r in rows),
              "reporting_convention": "single-run official main 32-image inputs with Transformers inference; official question-weighted accuracy",
              "media_recovery": ready.get("media_recovery"),
              "finished": time.time()}
    correct = scores["overall"]["correct"]
    missing = len(ready["failed_media_questions"])
    result["full_population_overall_bounds"] = {"lower": 100*correct/4856, "upper": 100*(correct+missing)/4856, "unmeasured_questions": missing}
    result["failed_media_questions"] = [{k:r[k] for k in ("question_id","video_name","task_type")} for r in ready["failed_media_questions"]]
    if not ready["complete_media"]:
        result["available_media_scores"] = result.pop("official_scores")
        result["reporting_convention"] = "4,852 measured queries; official scorer on available media; full 4,856-query score is bounded, not measured"
    atomic(args.output / ("RESULT.json" if ready["complete_media"] else "RESULT_PROVISIONAL.json"), result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "evaluate", "score"])
    for name in ["code", "model", "annotation", "media", "cache", "output"]:
        p.add_argument("--" + name, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--wait-seconds", type=int, default=14400)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--probe", action="store_true", help="Integration smoke only; never a complete benchmark result")
    p.add_argument("--media-audit", type=Path)
    p.add_argument("--allow-media-failure", action="store_true", help="Available-media diagnostic with explicit full-population bounds")
    args = p.parse_args()
    if args.action == "prepare": prepare(args)
    elif args.action == "evaluate": evaluate(args)
    else: score(args)


if __name__ == "__main__":
    main()
