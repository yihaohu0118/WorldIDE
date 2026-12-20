#!/usr/bin/env bash
# Extract all 5 self-generated synth_floorplan categorical media shards
# (707,977 unique images covering all 30,635 categorical rows).
set -euo pipefail
TARGET_DIR="${1:-./worldide_media}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${TARGET_DIR}"
for shard in "${SCRIPT_DIR}"/media_shards/synth_floorplan_*.tar; do
  echo "Extracting $(basename "${shard}") -> ${TARGET_DIR} ..."
  tar -xf "${shard}" -C "${TARGET_DIR}"
done
echo "Done extracting synth_floorplan categorical media shards into ${TARGET_DIR}."
