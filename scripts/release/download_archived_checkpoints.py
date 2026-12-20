#!/usr/bin/env python3
"""Download and SHA-256 verify archived WorldIDE control/ablation checkpoints.

The primary WorldIDE checkpoint is hosted directly as a standard Hugging Face
model repo (``yihsh/WorldIDE-Qwen3-VL-8B``). The matched Joint Control and
archived family ablations are hosted in the public Hugging Face Storage Bucket
``HU22333/arr-spatial-dev2-archive`` and indexed in ``models/ARTIFACT_INVENTORY.json``.

Example:
  python scripts/release/download_archived_checkpoints.py \
      --arm chrono_source35 \
      --output ./checkpoints/worldide_joint_control
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


BUCKET_ID = "HU22333/arr-spatial-dev2-archive"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inventory(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def download_bucket_prefix(prefix: str, dest: Path) -> list[str]:
    """Download all files under ``prefix`` from the public HF bucket."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        if hasattr(api, "list_bucket_tree") and hasattr(api, "download_bucket_files"):
            entries = list(api.list_bucket_tree(BUCKET_ID, prefix=prefix, recursive=True))
            paths = [e.path for e in entries if getattr(e, "type", "file") == "file"]
            dest.mkdir(parents=True, exist_ok=True)
            pairs = []
            for remote_path in paths:
                rel = remote_path[len(prefix):].lstrip("/")
                local_file = dest / rel
                local_file.parent.mkdir(parents=True, exist_ok=True)
                pairs.append((remote_path, local_file))
            api.download_bucket_files(BUCKET_ID, files=pairs)
            return [p[0] for p in pairs]
    except Exception as exc:
        print(f"Bucket API unavailable ({exc}); falling back to direct HTTP resolution...")

    raise RuntimeError(
        "Please install huggingface-hub >= 1.0 (or use `hf buckets cp "
        f"hf://buckets/{BUCKET_ID}/{prefix} {dest}`) to fetch bucket-archived checkpoints."
    )


def main() -> None:
    default_inv = Path(__file__).resolve().parents[2] / "models" / "ARTIFACT_INVENTORY.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=("chrono_source35", "without_categorical", "without_observer_motion"),
        required=True,
        help="Archived checkpoint arm to download.",
    )
    parser.add_argument("--inventory", type=Path, default=default_inv)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inv = load_inventory(args.inventory)
    match = next((c for c in inv["checkpoints"] if c["arm"] == args.arm), None)
    if match is None or not match.get("bucket_prefix"):
        raise ValueError(f"Arm {args.arm!r} has no archived bucket prefix in {args.inventory}")

    files = download_bucket_prefix(match["bucket_prefix"], args.output)
    verified = {}
    for shard_name, expected_sha in match.get("shard_sha256", {}).items():
        local_shard = args.output / shard_name
        if not local_shard.is_file():
            raise FileNotFoundError(f"Missing expected shard after download: {local_shard}")
        actual = sha256_file(local_shard)
        if actual != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {shard_name}: {actual} != {expected_sha}")
        verified[shard_name] = actual

    print(
        json.dumps(
            {
                "arm": args.arm,
                "output": str(args.output),
                "downloaded_files": len(files),
                "verified_shards": verified,
                "ready_for_transformers": (args.output / "config.json").is_file(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
