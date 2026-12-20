# WorldIDE Diagnostic Inputs (Table 6 PairAcc & Table 8 State Plane)

Sanitized, portable evaluation inputs for reproducing **Table 6** (cross-operation
distinguishability / native PairAcc on 626 fixed history pairs) and **Table 8**
(task-blind spatial-state recoverability on 14,435 queries across 514 active
endpoints / 520 validation states) in [arXiv:2611.41228](https://arxiv.org/abs/2611.41228).

> **Download Prerequisite:** Lightweight JSON reports (`REPORT.json`, `DATA_AUDIT.json`) are tracked directly in GitHub. To fetch the full diagnostic tables (`.jsonl`, `.csv`, `.parquet`, and `arkit_diagnostic_frame_mapping.json`) into `data/diagnostics/`, download [`yihsh/WorldIDE-Annotations`](https://huggingface.co/datasets/yihsh/WorldIDE-Annotations):
> ```bash
> huggingface-cli download yihsh/WorldIDE-Annotations \
>   --repo-type dataset \
>   --local-dir ./data \
>   --exclude "code/*"
> ```

## Contents

| Path | Rows | Description |
|---|---:|---|
| `pairacc/aliasing_pair_definitions.csv` | 626 | Exact pair definitions across `first_seen_turn` (137), `within_distance` (106), and `signed_sector` (383). |
| `pairacc/native_aliasing_cases.jsonl` | 1,252 | Sanitized native readout prompts using portable `media/diagnostics/arkit_taskblind_v3/<video_id>/<frame>.jpg` keys. |
| `pairacc/REPORT.json` | — | PairAcc manifest with SHA-256 checksums. |
| `state_plane/observation_states_validation.parquet` | 520 | Query-independent observation packets for the 130 held-out probe captures (4,160 unique images). |
| `state_plane/queries_train.parquet` | 61,561 | Probe-head training queries. |
| `state_plane/queries_validation.parquet` | 14,435 | Probe-head validation queries (Table 8). |
| `state_plane/relations_train.parquet` | 6,175 | Entity-level geometric relation targets for probe-head fitting. |
| `state_plane/relations_validation.parquet` | 1,445 | Entity-level geometric relation targets for distance/bearing residual evaluation. |
| `state_plane/REPORT.json`, `state_plane/DATA_AUDIT.json` | — | Metadata and audit receipts required by `extract_release_state_features.py`. |
| `arkit_diagnostic_frame_mapping.json` | 130 videos | Maps every diagnostic `source_video_id` and 0-based uniform-128 frame index to its portable `media/diagnostics/arkit_taskblind_v3/...` path and `source_frame_sha256`. |

## Reconstructing Diagnostic Frames (ARKitScenes)

Raw ARKitScenes frames are not redistributed. Obtain RGB videos from
[ARKitScenes](https://github.com/apple/ARKitScenes) and run from the repository root:

```bash
python scripts/data/reconstruct_third_party_media.py \
  --mapping data/manifests/third_party_source_mapping.jsonl.gz \
  --diagnostics-mapping data/diagnostics/arkit_diagnostic_frame_mapping.json \
  --arkit-root /path/to/ARKitScenes/3dod \
  --media-root ./worldide_media
```

## Running Table 6 (PairAcc) & Table 8 (State Plane)

Run from the repository root:

```bash
# Table 6: Native PairAcc evaluation (supports --media-root directly)
python scripts/eval/run_native_aliasing_eval.py \
  --arm worldide \
  --model /path/to/WorldIDE-Qwen3-VL-8B \
  --cases data/diagnostics/pairacc/native_aliasing_cases.jsonl \
  --media-root ./worldide_media \
  --output ./outputs/pairacc_worldide/predictions/shard0.jsonl \
  --shard 0 --shards 1

python scripts/eval/score_native_aliasing.py \
  --pairs data/diagnostics/pairacc/aliasing_pair_definitions.csv \
  --predictions ./outputs/pairacc_worldide/predictions

# Table 8: Query-independent feature extraction + matched probe training
python -m worldide.extract_release_state_features \
  --kind geometry \
  --model /path/to/WorldIDE-Qwen3-VL-8B \
  --data data/diagnostics/state_plane \
  --old-media-prefix media/diagnostics/arkit_taskblind_v3/ \
  --new-media-prefix /abs/path/to/worldide_media/media/diagnostics/arkit_taskblind_v3/ \
  --output ./outputs/state_plane_features/shard0.npz \
  --shard 0 --shards 1
```

## Exposure Disclosure

All 130 diagnostic validation captures (119 visits; all 626 PairAcc pairs) are
strictly held out from probe-head fitting, but appear among upstream encoder SFT
sources (Appendix H of the paper and [`../audits/scene_overlap_summary.md`](../audits/scene_overlap_summary.md)).
