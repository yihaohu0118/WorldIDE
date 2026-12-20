"""Answer SIS queries from one query-independent visual-prefix KV state per video."""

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


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--direct-predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--strict-exact", action="store_true")
    args = parser.parse_args()
    assert 0 <= args.shard_index < args.shard_count
    assert not args.output.exists()
    ready = json.loads((args.cache / "DATA_READY.json").read_text())
    assert ready["status"] == "DATA_READY" and ready["complete_media"]
    assert ready["questions"] == 4856 and ready["videos"] == len(ready["packets"]) == 1601
    packets = ready["packets"][args.shard_index::args.shard_count]
    if args.max_videos is not None:
        packets = packets[:args.max_videos]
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
    counters = {"videos": 0, "questions": 0, "multi_question_videos": 0,
                "exact_replies": 0, "prefix_encodes": 0, "full_encodes_control": 0}
    prefix_seconds = suffix_seconds = 0.0
    started = time.time()

    for rec in packets:
        packet = packet_for(args.cache, rec["key"])
        items = packet["items"]
        assert len(items) == rec["questions"] and {row["id"] for row in items} == set(rec["ids"])
        first_ids = items[0]["inputs"]["input_ids"][0]
        image_positions = (first_ids == image_token).nonzero(as_tuple=False).flatten()
        assert len(image_positions) > 0
        cut = int(image_positions[-1]) + 1
        assert cut < len(first_ids)
        prefix_ids = first_ids[:cut]
        for item in items[1:]:
            ids = item["inputs"]["input_ids"][0]
            assert len(ids) > cut and torch.equal(ids[:cut], prefix_ids)
            assert int((ids == image_token).nonzero(as_tuple=False).flatten()[-1]) + 1 == cut

        vision = {key: value.to("cuda") for key, value in packet["vision"].items()}
        position_rows = []
        rope_rows = []
        for item in items:
            text = {key: value.to("cuda") for key, value in item["inputs"].items()}
            positions, rope = model.model.get_rope_index(
                text["input_ids"], vision.get("image_grid_thw"),
                vision.get("video_grid_thw"), attention_mask=text["attention_mask"],
            )
            position_rows.append(positions)
            rope_rows.append(rope)
        assert all(torch.equal(row[:, :, :cut], position_rows[0][:, :, :cut])
                   for row in position_rows[1:])
        first_text = {key: value.to("cuda") for key, value in items[0]["inputs"].items()}
        prefix_input = {"input_ids": first_text["input_ids"][:, :cut],
                        "attention_mask": first_text["attention_mask"][:, :cut],
                        "position_ids": position_rows[0][:, :, :cut], **vision}
        tick = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = model(**prefix_input, use_cache=True, return_dict=True)
        prefix_seconds += time.perf_counter() - tick
        counters["prefix_encodes"] += 1
        state_id = hashlib.sha256((model_identity + ":" + rec["key"] + ":" +
                                   str(cut)).encode()).hexdigest()

        for item, rope in zip(items, rope_rows, strict=True):
            ids = item["inputs"]["input_ids"].to("cuda")
            suffix = ids[:, cut:]
            length = cut + suffix.shape[1]
            model.model.rope_deltas = rope
            tick = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(
                    input_ids=suffix,
                    attention_mask=torch.ones((1, length), dtype=torch.long, device="cuda"),
                    past_key_values=deepcopy(state.past_key_values),
                    cache_position=torch.arange(cut, length, device="cuda"),
                    generation_config=generation,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            suffix_seconds += time.perf_counter() - tick
            reply = tokenizer.batch_decode(generated[:, suffix.shape[1]:], skip_special_tokens=True)[0]
            exact = None
            if args.direct_predictions is not None:
                direct = json.loads((args.direct_predictions / (item["id"] + ".json")).read_text())
                assert direct["model_identity"] == model_identity
                exact = reply == direct["response"]
            counters["questions"] += 1
            counters["exact_replies"] += int(exact is True)
            counters["full_encodes_control"] += 1
            atomic(predictions / (item["id"] + ".json"), {
                "id": item["id"], "response": reply, "metadata": item["metadata"],
                "model_identity": model_identity, "cache_sha256": ready["protocol_sha256"],
                "state_id": state_id, "state_boundary_tokens": cut,
                "query_independent_visual_prefix": True,
                "direct_reply_exact": exact,
            })
            if args.strict_exact and exact is not True:
                raise AssertionError(f"cached reply differs from direct reply: {item['id']}")
            del generated
        counters["videos"] += 1
        counters["multi_question_videos"] += int(len(items) > 1)
        print(f"shard={args.shard_index} videos={counters['videos']} questions={counters['questions']} exact={counters['exact_replies']}", flush=True)
        del state, prefix_input, vision, packet

    atomic(args.output / f"DONE_{args.shard_index}.json", {
        "format": "arr_spatial.sis_shared_prefix_shard.v1", "status": "complete",
        "scientific_question_id": "SQ1", "model_identity": model_identity,
        "shard": args.shard_index, "shards": args.shard_count,
        "population": counters, "prefix_seconds": prefix_seconds,
        "suffix_seconds": suffix_seconds, "seconds": time.time() - started,
        "peak_hbm_bytes": torch.cuda.max_memory_allocated(),
    })


if __name__ == "__main__":
    main()
