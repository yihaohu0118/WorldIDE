"""Launch audited WorldIDE / Joint one-epoch SFT with flexible GPU count."""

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

SUPPORTED_FORMATS = {
    "arr_spatial.protected_native_mass.v1": (
        45472,
        "arr_spatial.protected_native_mass_launch.v1",
    ),
    "arr_spatial.chrono_sis_joint.v1": (
        45472,
        "arr_spatial.chrono_sis_joint_launch.v1",
    ),
    "arr_spatial.sis_author_visual_sft.v1": (
        5911,
        "arr_spatial.sis_author_visual_sft_launch.v1",
    ),
    "arr_spatial.sis_author_mc_sft.v1": (
        3911,
        "arr_spatial.sis_author_mc_sft_launch.v1",
    ),
}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_base_identity(base_dir: Path, skip_sha_check: bool) -> dict:
    for required in ("config.json", "tokenizer.json"):
        if not (base_dir / required).is_file():
            raise FileNotFoundError(f"Base model directory missing {required}: {base_dir}")
    config_sha = sha(base_dir / "config.json")
    tokenizer_sha = sha(base_dir / "tokenizer.json")
    index_path = base_dir / "model.safetensors.index.json"
    index_sha = sha(index_path) if index_path.is_file() else None
    if not skip_sha_check:
        if (
            config_sha != BASE_CONFIG_SHA
            or index_sha != BASE_INDEX_SHA
            or tokenizer_sha != BASE_TOKENIZER_SHA
        ):
            raise ValueError(
                "Base model differs from official Qwen/Qwen3-VL-8B-Instruct pin "
                "(pass --skip-base-sha-check to train from another checkpoint)."
            )
    marker_path = base_dir / "MATERIALIZATION_COMPLETE.json"
    return {
        "config": config_sha,
        "weight_index": index_sha,
        "tokenizer": tokenizer_sha,
        "marker_sha256": sha(marker_path) if marker_path.is_file() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Rebased training directory containing train.parquet & REPORT.json.")
    parser.add_argument("--audit", type=Path, default=None, help="Path to EFFECTIVE_AUDIT.json (defaults to <data>/EFFECTIVE_AUDIT.json).")
    parser.add_argument("--base", required=True, type=Path, help="Local path to Qwen3-VL-8B-Instruct checkpoint.")
    parser.add_argument("--trainer-root", type=Path, default=Path(__file__).resolve().parents[2], help="Root of the WorldIDE code directory.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Python executable for training ranks.")
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory for checkpoint and logs.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs (1, 2, 4, or 8 GPUs; global batch stays 32).")
    parser.add_argument("--per-device-batch-size", type=int, default=4, help="Per-GPU micro-batch size (must divide 32 / num_gpus).")
    parser.add_argument("--port", type=int, default=29827)
    parser.add_argument("--allow-shared-gpus", action="store_true", help="Skip strict GPU idle preflight check.")
    parser.add_argument("--skip-base-sha-check", action="store_true", help="Allow initializing from a base model other than pinned Qwen3-VL-8B-Instruct.")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Fresh output directory required (already exists): {args.output}")
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError(f"Invalid --gpus list: {args.gpus!r}")
    world_size = len(gpus)
    if args.per_device_batch_size < 1 or GLOBAL_BATCH_SIZE % (world_size * args.per_device_batch_size) != 0:
        raise ValueError(
            f"world_size ({world_size}) * per_device_batch_size ({args.per_device_batch_size}) "
            f"must evenly divide global_batch_size ({GLOBAL_BATCH_SIZE})."
        )
    grad_accum = GLOBAL_BATCH_SIZE // (world_size * args.per_device_batch_size)

    audit_path = args.audit or (args.data / "EFFECTIVE_AUDIT.json")
    report = json.loads((args.data / "REPORT.json").read_text())
    audit = json.loads(audit_path.read_text())
    trainer = args.trainer_root / "scripts/train_qwen3vl_sft.py"
    config = args.trainer_root / "configs/deepspeed_zero3_sft.json"
    zero = json.loads(config.read_text())["zero_optimization"]

    if report.get("format") not in SUPPORTED_FORMATS or report.get("status") != "DATA_READY":
        raise ValueError(f"Training bundle not ready or unsupported format: {report.get('format')!r}")
    expected_rows, launch_format = SUPPORTED_FORMATS[report["format"]]
    train_file = args.data / report.get("train_file", "train.parquet")
    if report["train_sha256"] != sha(train_file) or report["rows"] != expected_rows:
        raise ValueError("Training parquet SHA-256 or row count does not match REPORT.json")
    if sha(trainer) != TRAINER_SHA:
        raise ValueError("Frozen trainer SHA-256 mismatch")
    base_identity = check_base_identity(args.base, skip_sha_check=args.skip_base_sha_check)

    if audit.get("status") != "PASS" or audit.get("failures") or audit.get("trainer_sha256") != TRAINER_SHA:
        raise ValueError("Effective supervision audit failed")
    if report["train_sha256"] not in {entry["sha256"] for entry in audit["files"].values()}:
        raise ValueError("EFFECTIVE_AUDIT.json does not bind train.parquet")
    if zero.get("stage") != 3 or any(
        zero.get(key, {}).get("device", "none") != "none"
        for key in ("offload_param", "offload_optimizer")
    ):
        raise ValueError("GPU-only ZeRO-3 contract failed")

    inventory = []
    if not args.allow_shared_gpus:
        for gpu in gpus:
            pids = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            info = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu), "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            if pids:
                raise RuntimeError(f"GPU {gpu} occupied by PIDs {pids} (pass --allow-shared-gpus to override)")
            inventory.append({"gpu": gpu, "nvml": info, "cuda_pids": []})

    args.output.mkdir(parents=True)
    launch = {
        "format": launch_format,
        "status": "launched",
        "scientific_question_id": "SQ2",
        "arm": report["arm"],
        "falsifiable_prediction": report["falsifiable_prediction"],
        "controlled_intervention": report["controlled_intervention"],
        "promote_observation": report["promote_observation"],
        "reject_observation": report["reject_observation"],
        "train_sha256": report["train_sha256"],
        "report_sha256": sha(args.data / "REPORT.json"),
        "audit_sha256": sha(audit_path),
        "trainer_sha256": TRAINER_SHA,
        "base_portable_identity": base_identity,
        "gpus": gpus,
        "world_size": world_size,
        "global_batch": GLOBAL_BATCH_SIZE,
        "per_device_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "epochs": 1,
        "seed": 509,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,
        "learning_rate": 2e-6,
        "parameter_offload": "none",
        "optimizer_offload": "none",
        "expected_optimizer_updates": (report["rows"] + GLOBAL_BATCH_SIZE - 1) // GLOBAL_BATCH_SIZE,
        "gpu_inventory": inventory,
        "launcher_pid": os.getpid(),
        "launcher_pgid": os.getpgrp(),
        "launched_unix": time.time(),
        "evaluation_status": "pending",
    }
    (args.output / "LAUNCH.json").write_text(json.dumps(launch, indent=2) + "\n")

    clean_environment = {k: v for k, v in os.environ.items() if k not in {"LD_LIBRARY_PATH", "LD_PRELOAD"}}
    environment = {
        **clean_environment,
        "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpus),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(args.port),
        "WORLD_SIZE": str(world_size),
        "LOCAL_WORLD_SIZE": str(world_size),
        "PYTHONPATH": str(args.trainer_root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    command = [
        str(args.python), str(trainer),
        "--model", str(args.base),
        "--train", str(train_file),
        "--output", str(args.output),
        "--deepspeed", str(config),
        "--epochs", "1",
        "--max-steps", "-1",
        "--max-length", "32768",
        "--max-pixels", "200704",
        "--per-device-batch-size", str(args.per_device_batch_size),
        "--gradient-accumulation-steps", str(grad_accum),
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
            for rank in range(world_size):
                process = subprocess.Popen(
                    command,
                    env={**environment, "RANK": str(rank), "LOCAL_RANK": str(rank)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                processes.append(process)
            (args.output / "RANKS.json").write_text(
                json.dumps({"pids": [process.pid for process in processes], "pgid": os.getpgrp()}) + "\n"
            )
            while any(process.poll() is None for process in processes):
                if any(process.poll() not in (None, 0) for process in processes):
                    raise RuntimeError("training rank failed; inspect train.log")
                time.sleep(5)
            if any(process.returncode for process in processes):
                raise RuntimeError("training failed; inspect train.log")
        subprocess.run(
            [str(args.python), str(args.trainer_root / "scripts/verify_hf_materialization.py"), str(args.output / "final_model"), "--write-marker"],
            env=environment,
            check=True,
        )
        (args.output / "TRAINING_COMPLETE").write_text("one epoch complete; evaluation pending\n")
    except BaseException:
        (args.output / "TRAINING_FAILED").write_text("inspect train.log before retrying\n")
        for process in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        raise


if __name__ == "__main__":
    main()
