"""Answer SIS target queries from a deterministic wrong-video prefix state."""

import argparse
from copy import deepcopy
import gzip
import hashlib
import io
import json
from pathlib import Path
import time


def atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def packet_for(cache: Path, key: str):
    import torch
    plain = cache / "packets" / (key + ".pt")
    if plain.is_file():
        return torch.load(plain, map_location="cpu", weights_only=True)
    with gzip.open(cache / "packets" / (key + ".pt.gz"), "rb") as handle:
        return torch.load(io.BytesIO(handle.read()), map_location="cpu", weights_only=True)


def cut_for(item: dict, image_token: int) -> int:
    ids = item["inputs"]["input_ids"][0]
    positions = (ids == image_token).nonzero(as_tuple=False).flatten()
    assert len(positions) > 0
    return int(positions[-1]) + 1


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    assert 0 <= args.shard_index < args.shard_count and not args.output.exists()
    ready = json.loads((args.cache / "DATA_READY.json").read_text())
    assert ready["status"] == "DATA_READY" and ready["complete_media"]
    packets = ready["packets"]
    assert ready["questions"] == 4856 and len(packets) == 1601
    assigned = list(enumerate(packets))[args.shard_index::args.shard_count]
    model_identity = None
    for candidate in ("MATERIALIZATION_COMPLETE.json", "model.safetensors.index.json", "config.json"):
        path = args.model / candidate
        if path.is_file():
            model_identity = hashlib.sha256(path.read_bytes()).hexdigest()
            break
    if model_identity is None:
        raise FileNotFoundError(f"No checkpoint identity file found in {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(ready["processor"], local_files_only=True,
                                               fix_mistral_regex=False)
    generation = GenerationConfig.from_pretrained(ready["processor"], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="flash_attention_2",
    ).eval()
    image_token = int(model.config.image_token_id)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    predictions = args.output / "predictions"
    predictions.mkdir()
    started = time.time()
    questions = videos = 0

    for global_index, target_rec in assigned:
        source_rec = packets[(global_index + 1) % len(packets)]
        assert source_rec["key"] != target_rec["key"]
        source = packet_for(args.cache, source_rec["key"])
        target = packet_for(args.cache, target_rec["key"])
        source_first = source["items"][0]
        source_cut = cut_for(source_first, image_token)
        source_text = {key: value.to("cuda") for key, value in source_first["inputs"].items()}
        source_vision = {key: value.to("cuda") for key, value in source["vision"].items()}
        source_positions, source_rope = model.model.get_rope_index(
            source_text["input_ids"], source_vision.get("image_grid_thw"),
            source_vision.get("video_grid_thw"), attention_mask=source_text["attention_mask"],
        )
        prefix_input = {"input_ids": source_text["input_ids"][:, :source_cut],
                        "attention_mask": source_text["attention_mask"][:, :source_cut],
                        "position_ids": source_positions[:, :, :source_cut], **source_vision}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            wrong_state = model(**prefix_input, use_cache=True, return_dict=True)
        state_id = hashlib.sha256((model_identity + ":wrong:" + source_rec["key"] +
                                   ":" + str(source_cut)).encode()).hexdigest()

        for item in target["items"]:
            target_cut = cut_for(item, image_token)
            target_ids = item["inputs"]["input_ids"].to("cuda")
            suffix = target_ids[:, target_cut:]
            length = source_cut + suffix.shape[1]
            model.model.rope_deltas = source_rope
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(
                    input_ids=suffix,
                    attention_mask=torch.ones((1, length), dtype=torch.long, device="cuda"),
                    past_key_values=deepcopy(wrong_state.past_key_values),
                    cache_position=torch.arange(source_cut, length, device="cuda"),
                    generation_config=generation, max_new_tokens=args.max_new_tokens,
                    do_sample=False, use_cache=True,
                )
            reply = tokenizer.batch_decode(generated[:, suffix.shape[1]:], skip_special_tokens=True)[0]
            atomic(predictions / (item["id"] + ".json"), {
                "id": item["id"], "response": reply, "metadata": item["metadata"],
                "model_identity": model_identity, "cache_sha256": ready["protocol_sha256"],
                "state_id": state_id, "state_source_key": source_rec["key"],
                "target_source_key": target_rec["key"], "state_source_deranged": True,
            })
            questions += 1
        videos += 1
        print(f"shard={args.shard_index} videos={videos} questions={questions}", flush=True)
        del wrong_state, prefix_input, source_vision, source, target

    atomic(args.output / f"DONE_{args.shard_index}.json", {
        "format": "arr_spatial.sis_deranged_prefix_shard.v1", "status": "complete",
        "scientific_question_id": "SQ3", "model_identity": model_identity,
        "shard": args.shard_index, "shards": args.shard_count,
        "videos": videos, "questions": questions, "seconds": time.time() - started,
        "peak_hbm_bytes": torch.cuda.max_memory_allocated(),
    })


if __name__ == "__main__":
    main()
