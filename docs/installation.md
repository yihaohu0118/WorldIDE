# Installation

Run all commands from the repository root. The pinned GPU reproduction environment targets **Linux x86_64, Python 3.11 (tested on 3.11.15), CUDA 12.6, and Ampere/Hopper NVIDIA GPUs**.

## CPU environment (data preparation, audits & unit tests)

```bash
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements-cpu.txt

# Verify unit tests, pinned checksums, links, and privacy hygiene
python -m unittest discover -s worldide -t . -p "test_*.py" -v
python scripts/release/verify_release_integrity.py
```

## GPU environment (inference, SFT training & benchmark evaluation)

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements.txt
```

Core pinned versions in [`requirements.txt`](../requirements.txt):

| Package | Version | Role |
|---|---|---|
| `torch` / `torchvision` | `2.8.0` / `0.23.0` (`+cu126`) | Core runtime (use a CUDA-compatible wheel) |
| `transformers` / `accelerate` | `4.57.3` / `1.14.0` | `Qwen3-VL-8B-Instruct` & `WorldIDE-Qwen3-VL-8B` |
| `deepspeed` | `0.19.2` | GPU-only ZeRO-3 training (no CPU/NVMe offload) |
| `flash-attn` | `2.8.3` | Attention backend (use `--attn-implementation sdpa` if unavailable for inference) |
| `qwen-vl-utils` | `0.0.14` | Qwen3-VL multimodal preprocessing |
| `pandas` / `pyarrow` / `decord` / `av` / `opencv-python-headless` | pinned | Parquet I/O & deterministic video/frame decoding |

> **Note on FlashAttention:** Building `flash-attn==2.8.3` from source requires a matching CUDA toolkit and host compiler, or a prebuilt wheel matching your Python/PyTorch/CUDA ABI. For standalone inference via `scripts/eval/infer_worldide.py`, you can pass `--attn-implementation sdpa` when FlashAttention 2 is not installed.

## Downloading released Hugging Face artifacts

### 1. Released main checkpoint (`WorldIDE-Qwen3-VL-8B`, 17.55 GB)

```bash
huggingface-cli download yihsh/WorldIDE-Qwen3-VL-8B \
  --local-dir ./checkpoints/WorldIDE-Qwen3-VL-8B
```

### 2. Annotations, self-generated synth media & diagnostic inputs (`yihsh/WorldIDE-Annotations`, 6.15 GB)

```bash
huggingface-cli download yihsh/WorldIDE-Annotations \
  --repo-type dataset \
  --local-dir ./data \
  --exclude "code/*"

# Verify exact SHA-256 of parquet annotations, weights, and third-party mapping
python scripts/release/verify_release_integrity.py --require-data
```

### 3. Official base initialization (required for SFT training from scratch)

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct \
  --local-dir ./checkpoints/Qwen3-VL-8B-Instruct
```

Exact base-model SHA-256 digests are recorded in [`configs/worldide_sft_spec.json`](../configs/worldide_sft_spec.json) and [`models/ARTIFACT_INVENTORY.json`](../models/ARTIFACT_INVENTORY.json).

### 4. Archived control & ablation checkpoints (optional)

Joint Control (`chrono_source35`), `w/o categorical`, and `w/o observer motion` are archived in public Hugging Face Storage Bucket [`HU22333/arr-spatial-dev2-archive`](https://huggingface.co/buckets/HU22333/arr-spatial-dev2-archive) and can be downloaded with automatic per-shard SHA-256 verification:

```bash
python scripts/release/download_archived_checkpoints.py \
  --arm chrono_source35 \
  --output ./checkpoints/worldide_joint_control
```

Supported `--arm` choices: `chrono_source35`, `without_categorical`, `without_observer_motion`.
