#!/usr/bin/env python3
"""Run frozen ablation checkpoints on cached native cross-operation pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


EXPECTED_ROWS_BY_ARM = {
    "without_trajectory": 39091,
    "without_categorical": 14837,
    "without_metric": 42927,
    "without_observer_motion": 39561,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=sorted(EXPECTED_ROWS_BY_ARM), required=True)
    parser.add_argument("--model", type=Path, required=True, help="Path to materialized model directory.")
    parser.add_argument("--cases", type=Path, required=True, help="Path to native_aliasing_cases.jsonl.")
    parser.add_argument("--cache", type=Path, required=True, help="Path to pre-materialized native cache dir.")
    parser.add_argument("--runner", type=Path, required=True, help="Path to cached native aliasing runner script.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory for shard predictions.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs (one per shard).")
    args = parser.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    ready = json.loads((args.cache / "DATA_READY.json").read_text())
    if ready["cases"] != 1252 or ready["shards"] != len(gpus):
        raise ValueError(f"Cache shards ({ready['shards']}) must match GPU count ({len(gpus)})")
    if sha256_file(args.cases) != ready["cases_sha256"]:
        raise ValueError("Cases file SHA-256 does not match cached inputs")

    marker_path = args.model / "MATERIALIZATION_COMPLETE.json"
    if marker_path.is_file():
        marker = json.loads(marker_path.read_text())
        expected_rows = EXPECTED_ROWS_BY_ARM[args.arm]
        if marker.get("sft_train_data", {}).get("rows") != expected_rows:
            raise ValueError(f"Expected {expected_rows} training rows for {args.arm}")
        for item in marker["shards"]:
            if (args.model / item["name"]).stat().st_size != item["bytes"]:
                raise ValueError(f"Shard byte size mismatch for {item['name']}")
        model_identity_sha = sha256_file(marker_path)
    else:
        fallback = args.model / "model.safetensors.index.json"
        if not fallback.is_file():
            fallback = args.model / "config.json"
        model_identity_sha = sha256_file(fallback)
    proc_identity = {name: sha256_file(args.model / name) for name in ready["processor_identity"]}
    if proc_identity != ready["processor_identity"]:
        raise ValueError(f"Processor identity mismatch for {args.arm}")

    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    (args.output / "predictions").mkdir()
    (args.output / "logs").mkdir()

    launch = {
        "status": "launched",
        "arm": args.arm,
        "model_marker_sha256": model_identity_sha,
        "cases_sha256": ready["cases_sha256"],
        "input_cache_ready_sha256": sha256_file(args.cache / "DATA_READY.json"),
        "runner_sha256": sha256_file(args.runner),
        "gpus": [int(g) for g in gpus],
        "shards": len(gpus),
        "batch_size": ready.get("batch_size", 2),
        "max_new_tokens": 12,
        "max_pixels": 200704,
        "time_unix": time.time(),
    }
    (args.output / "LAUNCH.json").write_text(json.dumps(launch, indent=2) + "\n")

    processes = []
    handles = []
    started = time.time()
    for shard_idx, gpu_id in enumerate(gpus):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["OMP_NUM_THREADS"] = "4"
        log_handle = (args.output / "logs" / f"shard{shard_idx}.log").open("w")
        handles.append(log_handle)
        cmd = [
            str(args.python),
            str(args.runner),
            "--model",
            str(args.model),
            "--cases",
            str(args.cases),
            "--cache",
            str(args.cache),
            "--arm",
            args.arm,
            "--shard",
            str(shard_idx),
            "--output",
            str(args.output / "predictions" / f"shard{shard_idx}.jsonl"),
        ]
        processes.append(subprocess.Popen(cmd, env=env, stdout=log_handle, stderr=subprocess.STDOUT))

    codes = [p.wait() for p in processes]
    for handle in handles:
        handle.close()
    if any(codes):
        (args.output / "FAILED.json").write_text(json.dumps({"returncodes": codes}, indent=2) + "\n")
        raise RuntimeError(f"{args.arm}: shard failure {codes}")

    markers = [
        json.loads((args.output / "predictions" / f"shard{i}.json").read_text())
        for i in range(len(gpus))
    ]
    if sum(x["cases"] for x in markers) != 1252:
        raise RuntimeError("Incomplete case coverage across shards")
    (args.output / "RESULT.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "arm": args.arm,
                "cases": 1252,
                "pairs": 626,
                "seconds": time.time() - started,
                "model_marker_sha256": launch["model_marker_sha256"],
                "cases_sha256": ready["cases_sha256"],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"COMPLETE {args.arm}", flush=True)


if __name__ == "__main__":
    main()
