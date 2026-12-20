"""Checkpoint identity helpers compatible with standard Hugging Face model directories."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_model_dir_readable(model_path: Path) -> None:
    """Validate that a local Hugging Face checkpoint directory is readable."""
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_path}")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Model directory lacks config.json (not a valid Hugging Face checkpoint): {model_path}"
        )


def resolve_checkpoint_identity(model_path: Path) -> str:
    """Return a deterministic SHA-256 identity for any local HF checkpoint.

    Uses ``MATERIALIZATION_COMPLETE.json`` when present (matching internal frozen
    receipts), and cleanly falls back to ``model.safetensors.index.json``,
    ``model.safetensors``, or ``config.json`` for standard Hugging Face downloads.
    """
    assert_model_dir_readable(model_path)
    for candidate in (
        "MATERIALIZATION_COMPLETE.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "config.json",
    ):
        target = model_path / candidate
        if target.is_file():
            return sha256_file(target)
    raise FileNotFoundError(f"Unable to compute checkpoint identity for {model_path}")
