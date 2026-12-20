# WorldIDE Data, Annotations, Manifests & Audits

Lightweight manifests, supervision examples, and scene-overlap audits are checked directly into this GitHub directory. The full training annotations (`45,472` rows), paired Joint Control weights, self-generated `synth_floorplan` media shards (`707,977` images, 5.71 GB), complete third-party source/frame mapping (`14,837` rows / `302,279` images), and Table 6 & Table 8 diagnostic tables are hosted on Hugging Face Datasets:

- **Dataset Hub:** [`yihsh/WorldIDE-Annotations`](https://huggingface.co/datasets/yihsh/WorldIDE-Annotations)

## 1. Download Full Dataset Bundle into `./data`

From the repository root:

```bash
huggingface-cli download yihsh/WorldIDE-Annotations \
  --repo-type dataset \
  --local-dir ./data \
  --exclude "code/*"
```

After downloading, you can verify every parquet/mapping SHA-256 checksum and family loss mass invariant via:

```bash
python scripts/release/verify_release_integrity.py --require-data
```

## 2. Contents of `./data`

| Path | Hosted In | Description |
|---|---|---|
| `DATA_MANIFEST.json`, `supervision_examples.json` | GitHub & HF | Exact SHA-256 checksums, component breakdown, and representative audited supervision records. |
| `audits/` | GitHub & HF | Training coverage audit (`coverage_by_family.csv`, `training_coverage_audit.json`) and physical-space overlap census ([`audits/scene_overlap_summary.md`](audits/scene_overlap_summary.md)). |
| `manifests/synth_floorplan_shards.json`, `manifests/third_party_source_mapping_summary.json` | GitHub & HF | Summary checksums and coverage manifests for synthetic and third-party media. |
| `unpack_synth_media.sh` | GitHub & HF | Extracts `data/media_shards/synth_floorplan_000..004.tar` into `./worldide_media`. |
| `worldide_train_annotations.parquet` | HF | Frozen `45,472`-row sanitized training table with WorldIDE loss mass `(1/12, 1/3, 1/3, 1/4)` and `1,481,731` portable `media/...` image references (`1,010,256` unique images). |
| `joint_loss_weights.parquet` | HF | Paired per-`uid` weights for reproducing the matched Joint Control `(13/60, 13/60, 13/60, 7/20)`. |
| `media_shards/synth_floorplan_000..004.tar` | HF | **Self-generated synthetic floorplan media** (5.71 GB / `707,977` unique images covering 100% of the `30,635` Categorical rows; zero third-party images). |
| `manifests/third_party_source_mapping.jsonl.gz` | HF | Complete 1-to-1 plaintext source & frame mapping for all `14,837` third-party rows (`302,279` unique images). |
| `diagnostics/` | Metadata in GitHub; tables in HF | Sanitized evaluation inputs for **Table 6** (PairAcc, 626 pairs / 1,252 cases) and **Table 8** (State Plane, 520 validation states / 14,435 queries). See [`diagnostics/README.md`](diagnostics/README.md). |

## 3. Relation Family & Media Reconstruction Matrix

| Relation Family | Rows | Unique Images | WorldIDE Mass | Joint Mass | How to Obtain Media |
|---|---:|---:|---:|---:|---|
| **Categorical** (`synth_floorplan`, 4 components) | 30,635 | 707,977 | `1/12` (8.33%) | `13/60` (21.67%) | **Included directly** in `data/media_shards/synth_floorplan_000..004.tar` (`bash data/unpack_synth_media.sh ./worldide_media`). |
| **Metric — ARKitScenes** (`camera_rotation`) | 945 | 15,120 | `1/3` (33.33% combined) | `13/60` (21.67% combined) | Download Training RGB videos from [ARKitScenes](https://github.com/apple/ARKitScenes) and run `scripts/data/reconstruct_third_party_media.py`. |
| **Metric — VLM-3R / ScanNet** (`camera_displacement` + `camera_obj_abs_dist`) | 1,600 | 16,726 | *(included above)* | *(included above)* | Download ScanNet train RGB videos from [ScanNet](http://www.scan-net.org/) (annotations from [VLM-3R-DATA](https://huggingface.co/datasets/Journey9ni/VLM-3R-DATA)) and run `scripts/data/reconstruct_third_party_media.py`. |
| **Trajectory — OST-Bench** (`official_ost_train_multiturn_scene`) | 6,381 | 206,433 | `1/3` (33.33%) | `13/60` (21.67%) | Download `img_train` from [`rbler/OST-Bench`](https://huggingface.co/datasets/rbler/OST-Bench) and pass `--ost-img-train` (supports `--symlink-ost`). |
| **Observer Motion — SIS-Motion-54K** (`sis_author_mc` + `sis_author_motion_intention`) | 5,911 | 64,000 | `1/4` (25.00%) | `7/20` (35.00%) | Download `AirScape_dataset/` training videos from ModelScope `choucisan/SIS-Motion-54K-Dataset` (annotations [`choucsan/SIS-Motion-54K`](https://huggingface.co/datasets/choucsan/SIS-Motion-54K)) and pass `--sis-motion-root`. |
| **Total** | **45,472** | **1,010,256** | **1.0000** | **1.0000** | **100% reproducible** (`707,977` self-generated + `302,279` mapped third-party). |

## 4. Licensing & Data Governance

- **Self-Generated Annotations & `synth_floorplan` Media:** Licensed under **Apache-2.0** ([`LICENSE`](../LICENSE); [`LEGAL.md`](../LEGAL.md)).
- **Third-Party Upstream Datasets:** Raw RGB videos/images from ScanNet, ARKitScenes, OST-Bench (MP3D/ScanNet/ARKitScenes), VLM-3R-DATA, and SIS-Motion-54K are **not redistributed** and remain governed by their respective upstream licenses and terms of use.
- **Benchmark Answer Blindness & Overlap Disclosure:** Zero OST/UCS/SIS test questions, labels, predictions, or scores enter training. Full physical-space overlap census (`211 / 1,386` OST captures, `0 / 60` mapped UCS ScanNet scans, `0 / 1,601` SIS videos, and diagnostic probe source exposure) is documented in [`audits/scene_overlap_summary.md`](audits/scene_overlap_summary.md).
