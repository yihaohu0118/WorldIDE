# Evaluation & Diagnostics

All evaluators accept standard Hugging Face checkpoint directories directly (e.g., `./checkpoints/WorldIDE-Qwen3-VL-8B` or `yihsh/WorldIDE-Qwen3-VL-8B`; no internal marker file is required). All benchmark runs use **greedy decoding** and complete official test populations.

Frozen JSON/CSV receipts backing Tables 1–8 of `arXiv:2611.41228` are provided in [`receipts/README.md`](../receipts/README.md).

## Minimal plug-and-play inference

```bash
python scripts/eval/infer_worldide.py \
  --model yihsh/WorldIDE-Qwen3-VL-8B \
  --images frame_00.jpg frame_01.jpg frame_02.jpg \
  --question "After the camera turned right, which side is the sofa on?"
```

Pass `--image-dir /path/to/frames` for a directory of chronologically ordered frames, or `--attn-implementation sdpa` if FlashAttention 2 is unavailable. See [`models/MODEL_CARD.md`](../models/MODEL_CARD.md) for the standalone Python `transformers` snippet (`fix_mistral_regex=False`, `max_pixels=200704`).

## Main spatial benchmarks (Tables 1–4)

### OST-Bench (1,386 scenes / 9,528 scored items)

- Official code: [`InternRobotics/OST-Bench`](https://github.com/InternRobotics/OST-Bench)
- Official dataset: [`rbler/OST-Bench`](https://huggingface.co/datasets/rbler/OST-Bench)
- Protocol: greedy decoding, `max_new_tokens=96`, `max_length=32768`.

```bash
python -m worldide.run_ost_hf_eval \
  --model ./checkpoints/WorldIDE-Qwen3-VL-8B \
  --annotation /path/to/OST-Bench/OST_bench.json \
  --image-root /path/to/OST-Bench \
  --output ./outputs/ost_worldide/predictions \
  --shard-index 0 --shard-count 1
```

Score the emitted per-scan JSON predictions using the official `InternRobotics/OST-Bench` evaluator.

### UCS-Bench (532 videos / 8,114 questions)

- Official code & dataset: [`cocowy1/UCS-Bench`](https://github.com/cocowy1/UCS-Bench) / [`cocowy1/UCS-Bench (HF)`](https://huggingface.co/datasets/cocowy1/UCS-Bench)
- Protocol: 128 frames, greedy decoding, `max_new_tokens=8`, `max_length=65536`.

```bash
python -m worldide.materialize_ucs_questions \
  --qa-dir /path/to/UCS-Bench/qa \
  --output ./ucs_work/questions.jsonl

python -m worldide.cache_ucs_frames \
  --questions ./ucs_work/questions.jsonl \
  --video-root /path/to/UCS-Bench/videos \
  --cache-dir ./ucs_work/cache

python -m worldide.run_ucs_hf_eval \
  --model ./checkpoints/WorldIDE-Qwen3-VL-8B \
  --questions ./ucs_work/questions.jsonl \
  --cache-dir ./ucs_work/cache \
  --output ./outputs/ucs_worldide/preds \
  --shard-index 0 --shard-count 1

python -m worldide.score_ucs_bench \
  --questions ./ucs_work/questions.jsonl \
  --predictions ./outputs/ucs_worldide/preds \
  --output ./outputs/ucs_worldide/score.json
```

### SIS-Bench & Table 7 (1,601 videos / 4,856 questions)

- Official code: [`IntelliSensing/Self-in-Space`](https://github.com/IntelliSensing/Self-in-Space)
- Official dataset: [`choucsan/SIS-Bench`](https://huggingface.co/datasets/choucsan/SIS-Bench)
- Protocol: 32 frames/video (`min_pixels=200704`, `max_pixels=401408`), greedy decoding, `max_new_tokens=128`.

```bash
# 1. Prepare frozen 32-frame cache once using official Self-in-Space code
python scripts/eval/sis_bench.py prepare \
  --code /path/to/Self-in-Space \
  --model ./checkpoints/Qwen3-VL-8B-Instruct \
  --annotation /path/to/SIS-Bench/sis_bench.jsonl \
  --media /path/to/SIS-Bench/frames \
  --cache ./sis_cache

# 2. Direct evaluation + official scoring
python scripts/eval/run_sis_complete.py \
  --model ./checkpoints/WorldIDE-Qwen3-VL-8B \
  --cache ./sis_cache \
  --code /path/to/Self-in-Space \
  --evaluator scripts/eval/sis_bench.py \
  --python $(which python) \
  --gpus 0 \
  --output ./outputs/sis_direct

# 3. Table 7a: Shared-prefix state reuse (1,601 encodes vs. 4,856; -67.03%, 0.00 accuracy drop)
python scripts/eval/evaluate_sis_shared_prefix.py \
  --model ./checkpoints/WorldIDE-Qwen3-VL-8B \
  --cache ./sis_cache \
  --output ./outputs/sis_shared/s0 \
  --shard-index 0 --shard-count 1

# 4. Table 7b: Wrong-video source substitution (answer-blind cyclic derangement; -25.74 pp)
python scripts/eval/evaluate_sis_deranged_prefix.py \
  --model ./checkpoints/WorldIDE-Qwen3-VL-8B \
  --cache ./sis_cache \
  --output ./outputs/sis_deranged/s0 \
  --shard-index 0 --shard-count 1
```

## Representation diagnostics (Tables 6 & 8)

Download the sanitized diagnostic inputs into `data/diagnostics/` from `yihsh/WorldIDE-Annotations` and reconstruct the `130` ARKitScenes diagnostic captures following [`data/diagnostics/README.md`](../data/diagnostics/README.md).

### Table 6: Cross-operation distinguishability (Native PairAcc, 626 pairs)

```bash
python scripts/eval/run_native_aliasing_eval.py \
  --arm worldide \
  --model ./checkpoints/WorldIDE-Qwen3-VL-8B \
  --cases data/diagnostics/pairacc/native_aliasing_cases.jsonl \
  --media-root ./worldide_media \
  --output ./outputs/pairacc_worldide/predictions/shard0.jsonl \
  --shard 0 --shards 1

python scripts/eval/score_native_aliasing.py \
  --pairs data/diagnostics/pairacc/aliasing_pair_definitions.csv \
  --predictions ./outputs/pairacc_worldide/predictions
```

### Table 8: Task-blind geometric recoverability (State Plane, 14,435 queries / 514 endpoints)

```bash
python -m worldide.extract_release_state_features \
  --kind geometry \
  --model ./checkpoints/WorldIDE-Qwen3-VL-8B \
  --data data/diagnostics/state_plane \
  --old-media-prefix media/diagnostics/arkit_taskblind_v3/ \
  --new-media-prefix /abs/path/to/worldide_media/media/diagnostics/arkit_taskblind_v3/ \
  --output ./outputs/state_plane_features/shard0.npz \
  --shard 0 --shards 1
```

Matched probe-head fitting and visit-bootstrap residual analysis scripts live in `worldide/train_state_plane_head.py`, `scripts/eval/analyze_final_state_plane_predictions.py`, and `scripts/eval/analyze_worldide_final_evidence.py`.
