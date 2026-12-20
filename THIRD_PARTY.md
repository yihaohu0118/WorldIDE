# Third-party material

WorldIDE source code, configurations, and self-generated synthetic annotations/media are licensed under **Apache-2.0** ([`LICENSE`](LICENSE); see [`LEGAL.md`](LEGAL.md) for the governing comment-language disclaimer).

Third-party pretrained weights, raw source datasets, and upstream benchmark evaluation tools are **not redistributed** in this repository. Obtain each upstream resource from its original distributor and comply with its license and terms of use.

## Base model

- **Qwen3-VL-8B-Instruct** — [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) / [QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) (pinned base initialization for SFT; config SHA-256 `5cd45286...`, weight index `520b2e05...`, tokenizer `a5d85b6d...`).

## Upstream training media sources

WorldIDE's `14,837` third-party training rows (`302,279` unique images) are mapped 1-to-1 by plaintext scene/video ID and frame index in `manifests/third_party_source_mapping.jsonl.gz` on [`yihsh/WorldIDE-Annotations`](https://huggingface.co/datasets/yihsh/WorldIDE-Annotations) and reconstructed locally via `scripts/data/reconstruct_third_party_media.py`:

- **ARKitScenes** — [apple/ARKitScenes](https://github.com/apple/ARKitScenes) (`945` camera-rotation rows + `130` diagnostic probe captures).
- **ScanNet** — [scan-net.org](http://www.scan-net.org/) & **VLM-3R-DATA** — [Journey9ni/VLM-3R-DATA](https://huggingface.co/datasets/Journey9ni/VLM-3R-DATA) (`1,600` camera-displacement and absolute-distance rows).
- **OST-Bench** — [InternRobotics/OST-Bench](https://github.com/InternRobotics/OST-Bench) / [rbler/OST-Bench](https://huggingface.co/datasets/rbler/OST-Bench) (`6,381` training trajectory rows; `img_train`).
- **SIS-Motion-54K** — [choucsan/SIS-Motion-54K](https://huggingface.co/datasets/choucsan/SIS-Motion-54K) and ModelScope `choucisan/SIS-Motion-54K-Dataset` (`5,911` observer-motion rows).

## Upstream evaluation benchmarks & scorers

- **OST-Bench** — [InternRobotics/OST-Bench](https://github.com/InternRobotics/OST-Bench) & [rbler/OST-Bench](https://huggingface.co/datasets/rbler/OST-Bench). Official OST scoring is performed using the upstream OST-Bench evaluator.
- **UCS-Bench** — [cocowy1/UCS-Bench](https://github.com/cocowy1/UCS-Bench) & [cocowy1/UCS-Bench (HF)](https://huggingface.co/datasets/cocowy1/UCS-Bench).
- **SIS-Bench** — [IntelliSensing/Self-in-Space](https://github.com/IntelliSensing/Self-in-Space) & [choucsan/SIS-Bench](https://huggingface.co/datasets/choucsan/SIS-Bench). Official SIS frame preparation and scoring invoke a user-supplied local checkout of `Self-in-Space`.

## Documentation structure & typography

- The modular documentation layout (`docs/installation.md`, `docs/data.md`, `docs/training.md`, `docs/evaluation.md`, `docs/validation.md`, `docs/homepage.md`) and static project page architecture follow [ChronoReplay](https://github.com/yihaohu0118/ChronoReplay) and [OneStreamer](https://github.com/MCG-NJU/OneStreamer).
- Self-hosted web fonts in `site/assets/fonts/` (`Manrope` and `Space Grotesk`) are distributed under the SIL Open Font License 1.1 (see [`manrope-OFL.txt`](site/assets/fonts/manrope-OFL.txt) and [`space-grotesk-OFL.txt`](site/assets/fonts/space-grotesk-OFL.txt)).
