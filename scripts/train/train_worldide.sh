#!/usr/bin/env bash
# Generic torchrun launcher for WorldIDE SFT (arXiv:2611.41228).
# Runs the exact frozen scripts/train_qwen3vl_sft.py with DeepSpeed ZeRO-3 (no CPU/NVMe offload).
#
# Example (8x H100/H200, global batch size 32):
#   MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct \
#   TRAIN_PARQUET=./local_worldide_train/train.parquet \
#   OUTPUT_DIR=./outputs/worldide_qwen3vl_8b \
#   bash scripts/train/train_worldide.sh
#
# Example (4 GPUs, automatically keeps global batch size 32 via grad_accum=2):
#   NUM_GPUS=4 PER_DEVICE_BS=4 MODEL_PATH=... TRAIN_PARQUET=... OUTPUT_DIR=... \
#   bash scripts/train/train_worldide.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH (local path or HF repo ID, e.g. Qwen/Qwen3-VL-8B-Instruct)}"
TRAIN_PARQUET="${TRAIN_PARQUET:?Set TRAIN_PARQUET (path to rebased train.parquet)}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR (fresh output directory)}"

NUM_GPUS="${NUM_GPUS:-8}"
PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
GLOBAL_BS="${GLOBAL_BS:-32}"
MAX_STEPS="${MAX_STEPS:--1}"
EPOCHS="${EPOCHS:-1}"
MASTER_PORT="${MASTER_PORT:-29827}"

if (( GLOBAL_BS % (NUM_GPUS * PER_DEVICE_BS) != 0 )); then
  echo "ERROR: NUM_GPUS (${NUM_GPUS}) * PER_DEVICE_BS (${PER_DEVICE_BS}) must divide GLOBAL_BS (${GLOBAL_BS})" >&2
  exit 2
fi
GRAD_ACCUM=$(( GLOBAL_BS / (NUM_GPUS * PER_DEVICE_BS) ))

export PYTHONPATH="${CODE_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "Launching WorldIDE SFT: gpus=${NUM_GPUS}, per_device_bs=${PER_DEVICE_BS}, grad_accum=${GRAD_ACCUM}, global_bs=${GLOBAL_BS}"
torchrun \
  --standalone \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT}" \
  "${CODE_ROOT}/scripts/train_qwen3vl_sft.py" \
  --model "${MODEL_PATH}" \
  --train "${TRAIN_PARQUET}" \
  --output "${OUTPUT_DIR}" \
  --deepspeed "${CODE_ROOT}/configs/deepspeed_zero3_sft.json" \
  --epochs "${EPOCHS}" \
  --max-steps "${MAX_STEPS}" \
  --max-length 32768 \
  --max-pixels 200704 \
  --per-device-batch-size "${PER_DEVICE_BS}" \
  --gradient-accumulation-steps "${GRAD_ACCUM}" \
  --lr 2e-6 \
  --lr-scheduler-type cosine \
  --warmup-ratio 0.03 \
  --weight-decay 0.01 \
  --logging-steps 5 \
  --save-strategy no \
  --dataloader-num-workers 0 \
  --no-dataloader-pin-memory \
  --media-homogeneous-batches \
  --sample-normalized-loss \
  --attn-implementation flash_attention_2 \
  --gradient-checkpointing \
  --seed 509 \
  --trainer-seed 509
