#!/usr/bin/env bash
# Documented Hugging Face release layout for WorldIDE (arXiv:2611.41228).
# All artifacts (model, annotations, code, diagnostics, self-generated synth
# media shards, and frozen receipts) are hosted directly on Hugging Face.
# This script prints the commands and does NOT execute automatically.
#
# Required environment variables:
#   HF_NAMESPACE      e.g. "yihsh"
#   HF_TOKEN          Hugging Face write token (or run `huggingface-cli login`)

set -euo pipefail

: "${HF_NAMESPACE:?Set HF_NAMESPACE (e.g. export HF_NAMESPACE=yihsh)}"

echo "=== 1. Model repository (${HF_NAMESPACE}/WorldIDE-Qwen3-VL-8B) ==="
echo "huggingface-cli repo create ${HF_NAMESPACE}/WorldIDE-Qwen3-VL-8B --type model --private --yes"
echo "# Upload checkpoint weights + models/MODEL_CARD.md (as README.md) + LICENSE + LEGAL.md + CITATION.cff + models/ARTIFACT_INVENTORY.json"

echo ""
echo "=== 2. Unified dataset + code + synth media repository (${HF_NAMESPACE}/WorldIDE-Annotations) ==="
echo "huggingface-cli repo create ${HF_NAMESPACE}/WorldIDE-Annotations --type dataset --private --yes"
echo "# Root: data/* (worldide_train_annotations.parquet, joint_loss_weights.parquet, DATA_MANIFEST.json,"
echo "#       supervision_examples.json, audits/, manifests/, diagnostics/, media_shards/synth_floorplan_000..004.tar,"
echo "#       unpack_synth_media.sh, README.md, LICENSE, LEGAL.md, CITATION.cff)"
echo "# Code: code/ (configs/, worldide/, data_pipeline/, synthesis/, scripts/, models/, receipts/, requirements*.txt, README.md)"

echo ""
echo "=== 3. Optional private full-media collaborator bundle (${HF_NAMESPACE}/WorldIDE-Media, keep PRIVATE) ==="
echo "# Contains pre-extracted third-party frames (ScanNet/ARKitScenes/OST/SIS-Motion) for authorized collaborators only."
echo "# Do NOT make ${HF_NAMESPACE}/WorldIDE-Media public; public users reconstruct third-party frames via"
echo "# code/scripts/data/reconstruct_third_party_media.py + manifests/third_party_source_mapping.jsonl.gz."
