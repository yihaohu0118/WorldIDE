# Data preparation

WorldIDE trains on **45,472** source-verifiable examples (`1,481,731` image references across `1,010,256` unique frames) spanning four complementary relation families. All annotations, self-generated synthetic media shards, third-party source/frame mappings, and diagnostic inputs are hosted on Hugging Face at [`yihsh/WorldIDE-Annotations`](https://huggingface.co/datasets/yihsh/WorldIDE-Annotations).

Lightweight manifests, supervision examples, and overlap audits are tracked directly under [`data/`](../data/README.md).

## Relation family & media matrix

| Relation Family | Rows | Unique Images | WorldIDE Mass | Joint Mass | Media Source |
|---|---:|---:|---:|---:|---|
| **Categorical** (`synth_floorplan`, 4 components) | 30,635 | 707,977 | `1/12` (8.33%) | `13/60` (21.67%) | **Directly bundled** in `data/media_shards/synth_floorplan_000..004.tar` (5.71 GB, zero third-party images). |
| **Metric — ARKitScenes** (`camera_rotation`) | 945 | 15,120 | `1/3` (33.33% combined) | `13/60` (21.67% combined) | Training RGB videos from [ARKitScenes](https://github.com/apple/ARKitScenes) (`ordered_frame_indices_0based` + `sampled_frame_sha256`). |
| **Metric — VLM-3R / ScanNet** (`camera_displacement` + `camera_obj_abs_dist`) | 1,600 | 16,726 | *(included above)* | *(included above)* | ScanNet train RGB videos from [ScanNet](http://www.scan-net.org/) (annotations: [VLM-3R-DATA](https://huggingface.co/datasets/Journey9ni/VLM-3R-DATA); `scannet_scene_name` + `uniform128_frame_indices_0based`). |
| **Trajectory — OST-Bench** (`official_ost_train_multiturn_scene`) | 6,381 | 206,433 | `1/3` (33.33%) | `13/60` (21.67%) | `img_train` from [`rbler/OST-Bench`](https://huggingface.co/datasets/rbler/OST-Bench) (supports `--symlink-ost`). |
| **Observer Motion — SIS-Motion-54K** (`sis_author_mc` + `sis_author_motion_intention`) | 5,911 | 64,000 | `1/4` (25.00%) | `7/20` (35.00%) | `AirScape_dataset/` training videos from ModelScope `choucisan/SIS-Motion-54K-Dataset` (annotations: [`choucsan/SIS-Motion-54K`](https://huggingface.co/datasets/choucsan/SIS-Motion-54K)). |
| **Total** | **45,472** | **1,010,256** | **1.0000** | **1.0000** | **100% reproducible** (`707,977` self-generated + `302,279` mapped third-party). |

## Step 1: Download the HF data bundle

```bash
huggingface-cli download yihsh/WorldIDE-Annotations \
  --repo-type dataset \
  --local-dir ./data \
  --exclude "code/*"

python scripts/release/verify_release_integrity.py --require-data
```

## Step 2: Materialize training & diagnostic media

Unpack all `707,977` self-generated categorical frames first:

```bash
bash data/unpack_synth_media.sh ./worldide_media
```

Then reconstruct all `302,279` third-party training frames (and optionally the `130` ARKitScenes diagnostic probe videos for Tables 6 & 8) from official upstream downloads:

```bash
python scripts/data/reconstruct_third_party_media.py \
  --mapping data/manifests/third_party_source_mapping.jsonl.gz \
  --diagnostics-mapping data/diagnostics/arkit_diagnostic_frame_mapping.json \
  --media-root ./worldide_media \
  --arkit-root /path/to/ARKitScenes/3dod \
  --scannet-root /path/to/ScanNet/videos/train \
  --ost-img-train /path/to/OST-Bench/img_train \
  --sis-motion-root /path/to/SIS-Motion-54K-Dataset \
  --symlink-ost
```

You can also run with `--verify-only` after reconstruction to audit coverage without rewriting files.

## Step 3: Rebase portable paths into trainer-ready bundles

`prepare_release_annotations.py rebase` rewrites portable `media/...` keys to absolute local paths and automatically emits `train.parquet`, `REPORT.json`, `EFFECTIVE_AUDIT.json`, `MEDIA_DECODE_READY.json`, and `DATA_READY`:

```bash
# WorldIDE training bundle — family loss mass (1/12, 1/3, 1/3, 1/4)
python scripts/data/prepare_release_annotations.py rebase \
  --input data/worldide_train_annotations.parquet \
  --media-root ./worldide_media \
  --output ./local_worldide_train/train.parquet \
  --weights-mode worldide \
  --verify-media

# Matched Joint Control bundle — family loss mass (13/60, 13/60, 13/60, 7/20)
python scripts/data/prepare_release_annotations.py rebase \
  --input data/worldide_train_annotations.parquet \
  --media-root ./worldide_media \
  --output ./local_joint_train/train.parquet \
  --weights-mode joint \
  --weights-table data/joint_loss_weights.parquet \
  --verify-media
```

## Step 4: Construct leave-one-family-out ablation splits (Table 5)

To build any of the four ablation datasets (`categorical`, `metric`, `trajectory`, `observer_motion`) directly from the rebased WorldIDE bundle:

```bash
python scripts/data/build_worldide_family_ablation.py \
  --input ./local_worldide_train/train.parquet \
  --parent-report ./local_worldide_train/REPORT.json \
  --ablate trajectory \
  --output ./local_ablation_without_trajectory
```

## Benchmark blindness & scene overlap disclosure

Zero OST-Bench, UCS-Bench, or SIS-Bench test questions, options, answers, predictions, or scores enter training. Full deterministic physical-space overlap counts (`211 / 1,386` OST captures, `0 / 60` mapped UCS ScanNet scans, `0 / 1,601` SIS videos, and `130 / 130` diagnostic probe captures occurring among encoder SFT sources) are documented in [`data/audits/scene_overlap_summary.md`](../data/audits/scene_overlap_summary.md).
