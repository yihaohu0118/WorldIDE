<div align="center">

# WorldIDE
### Supervise Relations, Not Answers: Relational State Identification for Spatial World Models

Yihao Hu<sup>1,2,*</sup>, Pan Wang<sup>1,3,*</sup>, Yitong Lin<sup>1,*</sup>, Xianglong Zeng<sup>3</sup>, Deyuan Liu<sup>2</sup>, Mingda Wan<sup>2</sup>, Hang Wang<sup>1</sup>, Yongqi Tong<sup>1</sup>, Wei Wu<sup>1,†</sup>, Zhihao Wen<sup>1,†</sup>

<sup>1</sup>Ant International · <sup>2</sup>Westlake University · <sup>3</sup>University of Science and Technology of China  
*Equal contribution. †Corresponding authors.*

[**Project Homepage**](https://yihaohu0118.github.io/WorldIDE/) · [**Paper (arXiv:2611.41228)**](https://arxiv.org/abs/2611.41228) · [**Hugging Face Collection**](https://huggingface.co/collections/mis2/worldide-6b279b730f70562767f04de7) · [**Model (`WorldIDE-8B`)**](https://huggingface.co/mis2/WorldIDE-8B) · [**Dataset (`WorldIDE-Annotations`)**](https://huggingface.co/datasets/mis2/WorldIDE-Annotations) · [**Code**](https://github.com/yihaohu0118/WorldIDE)

[Overview](#overview) · [Quick start](#quick-start) · [Data](docs/data.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="WorldIDE: one causal episode supervised by complementary spatial relations supporting multiple readouts." width="520">
</p>

## Overview

Spatial answers do not uniquely identify the world they describe: two visual histories can agree on when a sink and a plant appeared together while differing on which way the observer turned. Training on one isolated answer at a time therefore permits *query-induced state aliasing*. **WorldIDE** casts spatial representation learning as **relational state identification** over causal visual histories.

- **Complementary relational supervision:** fine-tunes `Qwen3-VL-8B-Instruct` on **45,472** source-verifiable examples spanning **categorical**, **metric**, **trajectory**, and **observer motion** relations with normalized family loss mass `(1/12, 1/3, 1/3, 1/4)`.
- **Reusable, source-bound visual state:** materializing one visual-prefix state per video serves every question on that video without re-encoding (`-67.03%` visual-prefix encodes on SIS-Bench, `0.00` accuracy drop) and falls `-25.74 pp` under wrong-video substitution.
- **Diagnostic representation probes:** controlled history pairs (**PairAcc**, 626 pairs) localize cross-operation distinguishability gains to temporal readout, while matched **State Plane** probes (14,435 queries / 514 endpoints) expose internal geometric agreement differences hidden by aggregate QA accuracy.

This repository contains the exact frozen trainer, DeepSpeed ZeRO-3 config, data reconstruction and rebase tooling, inference and benchmark evaluators, unit tests, overlap audits, and frozen paper receipts (Tables 1–8).

## Method

<p align="center">
  <img src="assets/overall.png" alt="WorldIDE framework: complementary relational supervision, native shared-prefix state reuse, and auxiliary State Plane probe." width="100%">
</p>

WorldIDE trains a single vision-language model on operation-conditioned relational targets grounded in source geometry and released annotations, then evaluates both **native shared-prefix reuse** across queries and **task-blind geometric recoverability** via separately fitted matched probes over frozen visual states.

## Reported results

The numbers below are reported in [arXiv:2611.41228](https://arxiv.org/abs/2611.41228) and backed by versioned JSON/CSV artifacts in [`receipts/`](receipts/README.md). All matched rows evaluate complete official test populations under greedy decoding; published references follow their own reported protocols.

### Main spatial benchmarks (%)

| Model | OST-Bench (9,528 items) | UCS-Bench (8,114 Qs) | SIS-Bench (4,856 Qs) | 3-Bench Mean |
|---|---:|---:|---:|---:|
| Strongest listed ref.<sup>†</sup> | 54.2 | 50.5 | 71.6 | — |
| Official `Qwen3-VL-8B-Instruct` | 50.78 | 45.24 | 65.09 | 53.70 |
| Joint Control (`chrono_source35`) | 64.10 | 58.71 | 77.76 | 66.86 |
| **WorldIDE (ours)** | **64.55** | **58.39** | **77.90** | **66.95** |
| **Gain vs. matched base ($\Delta$)** | **+13.78** | **+13.15** | **+12.81** | **+13.25** |

<sup>†</sup> Strongest listed references in Tables 1–4: Gemini-2.0-Flash (Thinking) on OST, DirectMe on UCS, and Gemini-3-Flash on SIS.

### Leave-one-family-out ablations (fixed 1,421 updates)

| Training condition | OST | UCS | SIS | Mean |
|---|---:|---:|---:|---:|
| **WorldIDE (full)** | 64.55 | 58.39 | 77.90 | **66.95** |
| w/o categorical | 66.60 | 53.91 | 77.35 | 65.95 |
| w/o metric | 63.80 | 57.70 | 77.40 | 66.30 |
| w/o trajectory | 51.78 | 58.37 | 76.57 | 62.24 |
| w/o observer motion | 65.12 | 52.67 | 66.66 | 61.49 |

### Functional & representation diagnostics (Tables 6–8)

- **Shared-prefix reuse & source substitution (Table 7, SIS-Bench):** one encoding per video preserves exact accuracy (`77.90%`) while cutting visual-prefix encodes by **`-67.03%`** (`4,856 → 1,601`); answer-blind wrong-video state substitution drops accuracy by **`-25.74 pp`** (`77.90% → 52.16%`).
- **Cross-operation distinguishability (Table 6, 626 pairs):** native `first-seen` PairAcc rises from `13.87%` (Base) to **`37.96%`** (WorldIDE), with a `+14.71 pp` trajectory-removal interaction on `first-seen` vs. `signed-sector` (`95%` visit-bootstrap CI `[1.06, 29.77]`).
- **Task-blind geometric recoverability (Table 8, 14,435 queries / 514 endpoints):** at nearly identical benchmark means, WorldIDE lowers distance–displacement residual $e_d$ from `0.605 m` (Joint) to **`0.546 m`** (`-0.060 m`, `95%` visit-bootstrap CI `[0.031, 0.088]`).

## Codebase

| Component | Guide | Entry point |
|---|---|---|
| Environment & downloads | [Installation](docs/installation.md) | `requirements-cpu.txt`, `requirements.txt` |
| Data, media reconstruction & rebase | [Data preparation](docs/data.md) | `scripts/data/reconstruct_third_party_media.py`, `scripts/data/prepare_release_annotations.py` |
| Training & family ablations | [Training](docs/training.md) | `scripts/train/train_worldide.sh`, `scripts/train/run_protected_native_mass_sft.py` |
| Plug-and-play inference | [Model card](models/MODEL_CARD.md) | `scripts/eval/infer_worldide.py` |
| OST / UCS / SIS & Table 7 | [Evaluation & diagnostics](docs/evaluation.md) | `worldide/run_ost_hf_eval.py`, `worldide/run_ucs_hf_eval.py`, `scripts/eval/run_sis_complete.py` |
| Table 6 (PairAcc) & Table 8 (State Plane) | [Diagnostic inputs](data/diagnostics/README.md) | `scripts/eval/run_native_aliasing_eval.py`, `worldide/extract_release_state_features.py` |
| Frozen receipts & audits | [Frozen receipts](receipts/README.md) | `receipts/`, [`data/audits/scene_overlap_summary.md`](data/audits/scene_overlap_summary.md) |
| Project homepage | [Homepage guide](docs/homepage.md) | `site/`, [`.github/workflows/pages.yml`](.github/workflows/pages.yml) |
| Release checks | [Release validation](docs/validation.md) | `scripts/release/verify_release_integrity.py` |

Core library modules live in `worldide/`, `data_pipeline/`, and `synthesis/`; the exact frozen SFT trainer is pinned at `scripts/train_qwen3vl_sft.py` (SHA-256 `31eefd0f...`) with `configs/deepspeed_zero3_sft.json` (`f9b478eb...`).

## Quick start

Clone the repository and run all commands from its root.

```bash
git clone https://github.com/yihaohu0118/WorldIDE.git
cd WorldIDE
```

### Verify CPU tooling & release integrity

```bash
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements-cpu.txt

python -m unittest discover -s worldide -t . -p "test_*.py" -v
python scripts/release/verify_release_integrity.py
```

### Run minimal plug-and-play inference (GPU)

```bash
python scripts/eval/infer_worldide.py \
  --model mis2/WorldIDE-8B \
  --images frame_00.jpg frame_01.jpg frame_02.jpg \
  --question "After the camera turned right, which side is the sofa on?"
```

For full dataset materialization, SFT training, and benchmark/diagnostic reproduction, follow [installation](docs/installation.md), [data preparation](docs/data.md), [training](docs/training.md), and [evaluation](docs/evaluation.md).

## Resources

| Resource | Access |
|---|---|
| Hugging Face collection | [`mis2/WorldIDE`](https://huggingface.co/collections/mis2/worldide-6b279b730f70562767f04de7) (unified hub for paper, 8B model, and dataset) |
| Main fine-tuned checkpoint | [`mis2/WorldIDE-8B`](https://huggingface.co/mis2/WorldIDE-8B) (4-shard BF16, 17.55 GB; [Model Card](models/MODEL_CARD.md)) |
| Annotations, synth media & diagnostics | [`mis2/WorldIDE-Annotations`](https://huggingface.co/datasets/mis2/WorldIDE-Annotations) (45,472 rows, 707,977 self-generated images, 14,837 third-party mappings, Table 6/8 inputs; [Data Card](data/README.md)) |
| Archived control & ablation checkpoints | [`HU22333/arr-spatial-dev2-archive`](https://huggingface.co/buckets/HU22333/arr-spatial-dev2-archive) (`chrono_source35`, `w/o categorical`, `w/o observer motion`; SHA-256 inventory in [`models/ARTIFACT_INVENTORY.json`](models/ARTIFACT_INVENTORY.json)) |
| Official base initialization | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| Upstream training sources | [ARKitScenes](https://github.com/apple/ARKitScenes), [ScanNet](http://www.scan-net.org/), [VLM-3R-DATA](https://huggingface.co/datasets/Journey9ni/VLM-3R-DATA), [`rbler/OST-Bench`](https://huggingface.co/datasets/rbler/OST-Bench), [`choucsan/SIS-Motion-54K`](https://huggingface.co/datasets/choucsan/SIS-Motion-54K) |
| Evaluation benchmarks | [OST-Bench](https://github.com/InternRobotics/OST-Bench), [UCS-Bench](https://github.com/cocowy1/UCS-Bench), [SIS-Bench / Self-in-Space](https://github.com/IntelliSensing/Self-in-Space) |
| Physical-space overlap census | [`data/audits/scene_overlap_summary.md`](data/audits/scene_overlap_summary.md) |

## Tests

```bash
python -m unittest discover -s worldide -t . -p "test_*.py" -v
python scripts/release/verify_release_integrity.py
```

When full Hugging Face data artifacts have been downloaded into `./data`, run `python scripts/release/verify_release_integrity.py --require-data` to additionally verify all Parquet and third-party mapping SHA-256 checksums and family loss-mass invariants. See [release validation](docs/validation.md) for the complete verification log.

## Licensing and acknowledgements

- WorldIDE source code, configurations, and self-generated annotations/media are licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). See [`LEGAL.md`](LEGAL.md) for the governing comment-language disclaimer.
- Third-party pretrained weights, raw upstream media, and benchmark evaluators retain their original licenses and are not redistributed; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
- Full physical-space overlap disclosure between upstream training sources and evaluation benchmarks is documented in [`data/audits/scene_overlap_summary.md`](data/audits/scene_overlap_summary.md).

## Citation

```bibtex
@article{hu2026worldide,
  title={Supervise Relations, Not Answers: Relational State Identification for Spatial World Models},
  author={Hu, Yihao and Wang, Pan and Lin, Yitong and Zeng, Xianglong and Liu, Deyuan and Wan, Mingda and Wang, Hang and Tong, Yongqi and Wu, Wei and Wen, Zhihao},
  journal={arXiv preprint arXiv:2611.41228},
  year={2026}
}
```
