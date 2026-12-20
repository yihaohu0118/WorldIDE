# Training

Prepare the [GPU environment](installation.md) and rebased [training data](data.md) first. Run all commands from the repository root.

## Frozen SFT configuration

[`configs/worldide_sft_spec.json`](../configs/worldide_sft_spec.json) records the exact published recipe, using the bit-exact frozen trainer `scripts/train_qwen3vl_sft.py` (SHA-256 `31eefd0f...`) and DeepSpeed configuration `configs/deepspeed_zero3_sft.json` (SHA-256 `f9b478eb...`):

| Setting | Value |
|---|---|
| Base initialization | `Qwen/Qwen3-VL-8B-Instruct` |
| Training rows | `45,472` (`categorical` 30,635 / `metric` 2,545 / `trajectory` 6,381 / `observer_motion` 5,911) |
| Family loss mass (WorldIDE) | `(1/12, 1/3, 1/3, 1/4)` |
| Family loss mass (Joint Control) | `(13/60, 13/60, 13/60, 7/20)` |
| Epochs / optimizer updates | `1` epoch / `1,421` updates (`max_steps=-1` for full runs; fixed `1,421` for ablations) |
| Global batch size | `32` (auto-adjusted gradient accumulation for 1/2/4/8 GPUs) |
| Learning rate / scheduler | `2e-6`, cosine, `3%` warmup |
| Weight decay | `0.01` |
| Max sequence / visual budget | `32,768` tokens / `200,704` pixels (`256 * 28 * 28`) |
| Precision / memory | `bfloat16`, FlashAttention 2, gradient checkpointing, GPU-only ZeRO-3 (no CPU/NVMe offload) |
| Batching / loss | `--media-homogeneous-batches`, `--sample-normalized-loss` |
| Seed / trainer seed | `509` / `509` |

## Launch WorldIDE SFT

### Option 1: Generic `torchrun` launcher (`scripts/train/train_worldide.sh`)

Supports `1`, `2`, `4`, or `8` GPUs while preserving global batch size `32` via automatic gradient accumulation (`GRAD_ACCUM = 32 / (NUM_GPUS * PER_DEVICE_BS)`):

```bash
# 8 GPUs (per_device_bs=4, grad_accum=1, global_bs=32)
NUM_GPUS=8 PER_DEVICE_BS=4 \
MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct \
TRAIN_PARQUET=./local_worldide_train/train.parquet \
OUTPUT_DIR=./outputs/worldide_qwen3vl_8b \
bash scripts/train/train_worldide.sh

# 4 GPUs (per_device_bs=4, grad_accum=2, global_bs=32)
NUM_GPUS=4 PER_DEVICE_BS=4 \
MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct \
TRAIN_PARQUET=./local_worldide_train/train.parquet \
OUTPUT_DIR=./outputs/worldide_qwen3vl_8b \
bash scripts/train/train_worldide.sh
```

### Option 2: Audited launcher (`scripts/train/run_protected_native_mass_sft.py`)

Verifies the trainer SHA-256, DeepSpeed SHA-256, base-model identity, and `REPORT.json` / `EFFECTIVE_AUDIT.json` before launch, and materializes a standard HF checkpoint under `<output>/final_model`:

```bash
python scripts/train/run_protected_native_mass_sft.py \
  --data ./local_worldide_train \
  --base ./checkpoints/Qwen3-VL-8B-Instruct \
  --gpus 0,1,2,3,4,5,6,7 \
  --output ./outputs/worldide_qwen3vl_8b
```

Useful optional flags:
- `--per-device-batch-size` (default `4`; must divide `32 / num_gpus`)
- `--allow-shared-gpus` (skip strict idle-GPU preflight check)
- `--skip-base-sha-check` (initialize from a custom or mirrored base checkpoint)

## Joint Control & leave-one-family-out ablations (Table 5)

- **Joint Control:** pass `--data ./local_joint_train` (or `TRAIN_PARQUET=./local_joint_train/train.parquet`) with the exact same hyperparameters and seed `509`.
- **Leave-one-family-out ablations:** construct the split via `scripts/data/build_worldide_family_ablation.py` (see [data.md](data.md#step-4-construct-leave-one-family-out-ablation-splits-table-5)) and train under the matched 1,421-update budget:

```bash
python scripts/train/run_worldide_family_ablation_sft.py \
  --data ./local_ablation_without_trajectory \
  --base ./checkpoints/Qwen3-VL-8B-Instruct \
  --gpus 0,1,2,3,4,5,6,7 \
  --output ./outputs/ablation_without_trajectory
```

Archived checkpoints for Joint Control, `w/o categorical`, and `w/o observer motion` can also be fetched directly without retraining via `scripts/release/download_archived_checkpoints.py` (see [installation.md](installation.md#4-archived-control--ablation-checkpoints-optional)).
