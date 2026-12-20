"""Train a matched WorldIDE leave-one-family-out control with flexible GPU count."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


BASE_CONFIG_SHA = "5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661"
BASE_INDEX_SHA = "520b2e05079402e9468a8701d03d1154d14b2599593afb6effa7fb60c1bff070"
BASE_TOKENIZER_SHA = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
TRAINER_SHA = "31eefd0fb9567ac806c054ba81b3d6137a1e71f4514504f7949e2c4705d1c9ef"
GLOBAL_BATCH_SIZE = 32


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--trainer-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--python", type=Path, default=Path(sys.executable))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs (1, 2, 4, or 8 GPUs).")
    p.add_argument("--per-device-batch-size", type=int, default=4)
    p.add_argument("--port", type=int, default=29829)
    p.add_argument("--allow-shared-gpus", action="store_true")
    p.add_argument("--skip-base-sha-check", action="store_true")
    args = p.parse_args()

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError(f"Invalid --gpus list: {args.gpus!r}")
    if args.output.exists():
        raise FileExistsError(f"Fresh output directory required: {args.output}")
    world = len(gpus)
    per_device = args.per_device_batch_size
    if per_device < 1 or GLOBAL_BATCH_SIZE % (world * per_device) != 0:
        raise ValueError(f"world ({world}) * per_device ({per_device}) must divide {GLOBAL_BATCH_SIZE}")
    accumulation = GLOBAL_BATCH_SIZE // (world * per_device)

    report = json.loads((args.data / "REPORT.json").read_text())
    audit = json.loads((args.data / "EFFECTIVE_AUDIT.json").read_text())
    media = json.loads((args.data / "MEDIA_DECODE_READY.json").read_text())
    train = args.data / "train.parquet"
    trainer = args.trainer_root / "scripts/train_qwen3vl_sft.py"
    ds = args.trainer_root / "configs/deepspeed_zero3_sft.json"
    zero = json.loads(ds.read_text())["zero_optimization"]

    if report.get("format") != "arr_spatial.worldide_family_ablation.v1" or report.get("status") != "DATA_READY":
        raise ValueError("ablation data not ready")
    if sha(train) != report.get("train_sha256") or audit.get("status") != "PASS" or media.get("bad_count") != 0:
        raise ValueError("ablation audit mismatch")
    if sha(trainer) != TRAINER_SHA or audit.get("trainer_sha256") != TRAINER_SHA:
        raise ValueError("trainer identity mismatch")
    if not args.skip_base_sha_check:
        if (
            sha(args.base / "config.json") != BASE_CONFIG_SHA
            or sha(args.base / "model.safetensors.index.json") != BASE_INDEX_SHA
            or sha(args.base / "tokenizer.json") != BASE_TOKENIZER_SHA
        ):
            raise ValueError("base identity mismatch (pass --skip-base-sha-check to override)")
    if zero.get("stage") != 3 or any(
        zero.get(k, {}).get("device", "none") != "none" for k in ("offload_param", "offload_optimizer")
    ):
        raise ValueError("GPU-only ZeRO-3 contract failed")

    if not args.allow_shared_gpus:
        for gpu in gpus:
            pids = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            if pids:
                raise RuntimeError(f"GPU {gpu} busy: {pids} (pass --allow-shared-gpus to override)")

    args.output.mkdir(parents=True)
    launch = {
        "format": "arr_spatial.worldide_family_ablation_launch.v1",
        "status": "launched",
        "scientific_question_id": "SQ2",
        "arm": report["arm"],
        "ablated_family": report["ablated_family"],
        "falsifiable_prediction": report["falsifiable_prediction"],
        "controlled_intervention": report["controlled_intervention"],
        "promote_observation": report["promote_observation"],
        "reject_observation": report["reject_observation"],
        "train_sha256": report["train_sha256"],
        "trainer_sha256": TRAINER_SHA,
        "base_identity": {
            "config": sha(args.base / "config.json"),
            "index": sha(args.base / "model.safetensors.index.json") if (args.base / "model.safetensors.index.json").is_file() else None,
            "tokenizer": sha(args.base / "tokenizer.json"),
        },
        "gpus": gpus,
        "world_size": world,
        "global_batch": GLOBAL_BATCH_SIZE,
        "per_device_batch": per_device,
        "gradient_accumulation": accumulation,
        "optimizer_updates": 1421,
        "seed": 509,
        "learning_rate": 2e-6,
        "scheduler": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "parameter_offload": "none",
        "optimizer_offload": "none",
        "created": time.time(),
    }
    (args.output / "LAUNCH.json").write_text(json.dumps(launch, indent=2, sort_keys=True) + "\n")
    env = {k: v for k, v in os.environ.items() if k not in {"LD_LIBRARY_PATH", "LD_PRELOAD"}}
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(args.port),
        "WORLD_SIZE": str(world),
        "LOCAL_WORLD_SIZE": str(world),
        "PYTHONPATH": str(args.trainer_root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    command = [
        str(args.python), str(trainer),
        "--model", str(args.base),
        "--train", str(train),
        "--output", str(args.output),
        "--deepspeed", str(ds),
        "--epochs", "2",
        "--max-steps", "1421",
        "--max-length", "32768",
        "--max-pixels", "200704",
        "--per-device-batch-size", str(per_device),
        "--gradient-accumulation-steps", str(accumulation),
        "--lr", "2e-6",
        "--lr-scheduler-type", "cosine",
        "--warmup-ratio", ".03",
        "--weight-decay", ".01",
        "--logging-steps", "5",
        "--save-strategy", "no",
        "--dataloader-num-workers", "0",
        "--no-dataloader-pin-memory",
        "--media-homogeneous-batches",
        "--sample-normalized-loss",
        "--attn-implementation", "flash_attention_2",
        "--gradient-checkpointing",
        "--seed", "509",
        "--trainer-seed", "509",
    ]
    processes = []
    try:
        with (args.output / "train.log").open("w") as log:
            for rank in range(world):
                proc = subprocess.Popen(
                    command,
                    env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                processes.append(proc)
            (args.output / "RANKS.json").write_text(
                json.dumps({"pids": [p.pid for p in processes], "pgid": os.getpgrp()}) + "\n"
            )
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None, 0) for p in processes):
                    raise RuntimeError("training rank failed; inspect train.log")
                time.sleep(5)
            if any(p.returncode for p in processes):
                raise RuntimeError("training failed; inspect train.log")
        subprocess.run(
            [str(args.python), str(args.trainer_root / "scripts/verify_hf_materialization.py"), str(args.output / "final_model"), "--write-marker"],
            env=env,
            check=True,
        )
        (args.output / "TRAINING_COMPLETE").write_text("matched family ablation complete; evaluation pending\n")
    except BaseException:
        (args.output / "TRAINING_FAILED").write_text("inspect train.log\n")
        for proc in processes:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
        raise


if __name__ == "__main__":
    main()
