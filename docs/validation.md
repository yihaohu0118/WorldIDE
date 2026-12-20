# Release validation

This document records software and artifact checks performed on the public release package (distinct from GPU benchmark training/evaluation runs, whose frozen JSON/CSV receipts are stored under [`receipts/`](../receipts/README.md)).

## Automated checks (`scripts/release/verify_release_integrity.py`)

Run from the repository root:

```bash
python scripts/release/verify_release_integrity.py
```

When full Hugging Face dataset files (`worldide_train_annotations.parquet`, `joint_loss_weights.parquet`, `manifests/third_party_source_mapping.jsonl.gz`) have been downloaded into `./data`, pass `--require-data` to additionally verify all binary SHA-256 digests and family loss-mass invariants:

```bash
python scripts/release/verify_release_integrity.py --require-data
```

### Verified release checks

- **Governance files:** `LICENSE` (Apache-2.0), `LEGAL.md`, `CITATION.cff`, and `THIRD_PARTY.md` present at repository root.
- **Bit-exact frozen trainer & DeepSpeed config:**
  - `scripts/train_qwen3vl_sft.py`: SHA-256 `31eefd0fb9567ac806c054ba81b3d6137a1e71f4514504f7949e2c4705d1c9ef`
  - `configs/deepspeed_zero3_sft.json`: SHA-256 `f9b478eb9416d04d507f6444ad91b9d8a955c3efbb0e9ff6a3abb7fb4b42dac6`
- **Python syntax:** `py_compile` passes across all `70` Python files in the release tree.
- **Unit test suite (`worldide/test_*.py`):** `38 / 38` unit tests pass, covering the typed spatial DSL, OST adapter contracts, policy/runtime/workspace invariants, supervision contracts, task-blind state data utilities, checkpoint identity without custom markers, and end-to-end `rebase` metadata emission (`train.parquet`, `REPORT.json`, `EFFECTIVE_AUDIT.json`, `MEDIA_DECODE_READY.json`, `DATA_READY`).
- **Dataset & diagnostic manifests:** verified `45,472` training rows (`categorical` 30,635 / `metric` 2,545 / `trajectory` 6,381 / `observer_motion` 5,911), `707,977` self-generated synthetic images (`0` missing, `0` third-party), `14,837` third-party mapped rows (`302,279` unique images), `626` PairAcc pairs (`1,252` cases), and `520` State Plane validation states (`14,435` queries).
- **Headline receipt alignment:** `receipts/main_benchmarks/worldide_primary_20261008.json` verified against `arXiv:2611.41228` (`OST 64.55`, `UCS 58.39`, `SIS 77.90`, `Mean 66.95`).
- **Documentation links:** `0` broken relative Markdown links across all repository documents.
- **Privacy & credential hygiene:** `0` private filesystem paths, tokens, or internal host references across all scanned text files.
- **Continuous integration & Pages:** [`.github/workflows/cpu-tests.yml`](../.github/workflows/cpu-tests.yml) executes `unittest` and `verify_release_integrity.py` on every push and pull request under Python 3.11; [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) publishes the static project homepage in [`site/`](homepage.md) to GitHub Pages.

## Scope note on GPU runtime acceptance

CPU release validation verifies software integrity, unit tests, rebase contracts, checksums, and frozen receipts; it does not re-execute 8B GPU training or the full OST/UCS/SIS benchmark suites on GitHub Actions runners. On a target Linux CUDA host, install [`requirements.txt`](../requirements.txt) and follow [`docs/training.md`](training.md) and [`docs/evaluation.md`](evaluation.md).
