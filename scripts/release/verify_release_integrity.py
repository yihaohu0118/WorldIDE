#!/usr/bin/env python3
"""Verify integrity, unit tests, checksums, links, and privacy hygiene of the WorldIDE release."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = (
    (ROOT / "data")
    if (ROOT / "data" / "DATA_MANIFEST.json").is_file()
    else (ROOT.parent if (ROOT.parent / "DATA_MANIFEST.json").is_file() else (ROOT / "data"))
)

EXPECTED_SHA256 = {
    "scripts/train_qwen3vl_sft.py": "31eefd0fb9567ac806c054ba81b3d6137a1e71f4514504f7949e2c4705d1c9ef",
    "configs/deepspeed_zero3_sft.json": "f9b478eb9416d04d507f6444ad91b9d8a955c3efbb0e9ff6a3abb7fb4b42dac6",
}

PRIVACY_REGEX = re.compile(
    r"(?:/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+|/dev/shm/[a-zA-Z0-9_.-]+|"
    r"gs://[a-zA-Z0-9_./-]+|\bhf_[A-Za-z0-9]{20,}\b|\bolp_[A-Za-z0-9]{20,}\b|"
    r"yihao_hyh|huyihao|/home/apen)"
)

TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".jsonl", ".csv", ".txt", ".yml", ".yaml", ".toml", ".cff"}
IGNORED_DIRS = {".git", "__pycache__", ".venv", "venv", ".pytest_cache"}


def is_ignored(path: Path) -> bool:
    return any(part in IGNORED_DIRS for part in path.parts)


def iter_release_files(base: Path) -> list[Path]:
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("*") if p.is_file() and not is_ignored(p))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_governance_files() -> None:
    for fname in ("LICENSE", "LEGAL.md", "CITATION.cff"):
        assert (ROOT / fname).is_file(), f"Missing required release file: {fname}"
    print("[PASS] Governance files present (LICENSE, LEGAL.md, CITATION.cff)")


def check_pinned_checksums() -> None:
    for rel, expected in EXPECTED_SHA256.items():
        actual = sha256_file(ROOT / rel)
        if actual != expected:
            raise AssertionError(f"Checksum mismatch for {rel}: {actual} != {expected}")
    print(f"[PASS] Pinned trainer & DeepSpeed checksums verified ({len(EXPECTED_SHA256)} files)")


def check_syntax() -> None:
    py_files = [p for p in iter_release_files(ROOT) if p.suffix == ".py"]
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
    print(f"[PASS] Python syntax check passed ({len(py_files)} files)")


def check_unit_tests() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "worldide", "-t", ".", "-p", "test_*.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise AssertionError("Unit tests failed")
    summary_line = [ln for ln in proc.stderr.splitlines() if ln.startswith("Ran ")][-1]
    print(f"[PASS] Unit tests passed ({summary_line})")


def check_data_manifest(require_data: bool = False) -> None:
    manifest_path = DATA_ROOT / "DATA_MANIFEST.json"
    if not manifest_path.is_file():
        if require_data:
            raise FileNotFoundError(f"Missing {manifest_path}")
        print("[SKIP] DATA_MANIFEST.json not present in isolated checkout")
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["rows"] == 45472
    assert manifest["family_counts"] == {
        "categorical": 30635,
        "metric": 2545,
        "trajectory": 6381,
        "observer_motion": 5911,
    }
    assert manifest["privacy_audit"]["benchmark_test_labels_included"] is False
    assert manifest["privacy_audit"]["private_paths_remaining"] == 0

    tp_summary = json.loads((DATA_ROOT / "manifests/third_party_source_mapping_summary.json").read_text(encoding="utf-8"))
    assert tp_summary["total_mapped_rows"] == 14837
    assert tp_summary["total_unique_images"] == 302279

    pa_report = json.loads((DATA_ROOT / "diagnostics/pairacc/REPORT.json").read_text(encoding="utf-8"))
    sp_report = json.loads((DATA_ROOT / "diagnostics/state_plane/REPORT.json").read_text(encoding="utf-8"))
    assert pa_report["pairs"] == 626 and pa_report["cases"] == 1252
    assert sp_report["validation_states"] == 520 and sp_report["validation_queries"] == 14435

    synth_manifest_path = DATA_ROOT / "manifests/synth_floorplan_shards.json"
    if synth_manifest_path.is_file():
        sm = json.loads(synth_manifest_path.read_text(encoding="utf-8"))
        assert sm["total_unique_files"] == 707977 and sm["missing_files"] == 0
        assert sm["third_party_media_included"] is False

    pq_path = DATA_ROOT / manifest["portable_worldide_annotations"]["file"]
    w_path = DATA_ROOT / manifest["paired_loss_weights"]["file"]
    tp_gz_path = DATA_ROOT / tp_summary["mapping_file"]
    missing_hf_files = [p for p in (pq_path, w_path, tp_gz_path) if not p.is_file()]
    if missing_hf_files:
        if require_data:
            raise FileNotFoundError(
                "Missing Hugging Face dataset artifacts: " + ", ".join(str(p) for p in missing_hf_files)
            )
        print(
            "[PASS] Lightweight data manifests & diagnostic reports verified "
            "(download yihsh/WorldIDE-Annotations into ./data to also verify parquet/mapping SHA-256)"
        )
        return

    import pandas as pd

    assert sha256_file(pq_path) == manifest["portable_worldide_annotations"]["sha256"]
    assert sha256_file(w_path) == manifest["paired_loss_weights"]["sha256"]
    assert sha256_file(tp_gz_path) == tp_summary["mapping_sha256"]

    df = pd.read_parquet(pq_path, columns=["uid", "relation_family", "sample_loss_weight"])
    assert len(df) == 45472 and df["uid"].nunique() == 45472
    counts = df["relation_family"].value_counts().to_dict()
    assert counts == {"categorical": 30635, "metric": 2545, "trajectory": 6381, "observer_motion": 5911}
    for fam, target in [("categorical", 1 / 12), ("metric", 1 / 3), ("trajectory", 1 / 3), ("observer_motion", 1 / 4)]:
        got = float(df.loc[df["relation_family"] == fam, "sample_loss_weight"].sum()) / len(df)
        assert abs(got - target) < 1e-10, (fam, got, target)

    print("[PASS] Full annotations (45,472), third-party mapping (14,837), and diagnostics (Table 6 & 8) verified")


def check_receipt_numbers() -> None:
    rec = json.loads((ROOT / "receipts/main_benchmarks/worldide_primary_20261008.json").read_text(encoding="utf-8"))
    assert round(rec["complete_benchmarks"]["ost"]["overall_percent"], 2) == 64.55
    assert round(rec["complete_benchmarks"]["ucs"]["overall_percent"], 2) == 58.39
    assert round(rec["complete_benchmarks"]["sis"]["overall_percent"], 2) == 77.90
    assert round(rec["three_benchmark_mean_percent"], 2) == 66.95
    print("[PASS] Headline benchmark numbers match arXiv:2611.41228 (OST 64.55 / UCS 58.39 / SIS 77.90 / Mean 66.95)")


def check_markdown_links() -> None:
    broken = []
    scan_roots = [ROOT] if DATA_ROOT == ROOT / "data" else [ROOT, DATA_ROOT]
    md_files = sorted({p for base in scan_roots for p in iter_release_files(base) if p.suffix == ".md"})
    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="replace")
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel_target = target.split("#", 1)[0]
            if not rel_target:
                continue
            resolved = (md.parent / rel_target).resolve()
            if not resolved.exists():
                broken.append((str(md), target))
    if broken:
        for md, target in broken:
            print(f"[FAIL] Broken relative link in {md}: {target}")
        raise AssertionError(f"Found {len(broken)} broken markdown link(s)")
    print(f"[PASS] Markdown relative link check passed ({len(md_files)} files, 0 broken)")


def check_privacy_hygiene() -> None:
    hits = []
    scan_roots = [ROOT] if DATA_ROOT == ROOT / "data" else [ROOT, DATA_ROOT]
    scan_paths = sorted({p for base in scan_roots for p in iter_release_files(base) if p.suffix in TEXT_SUFFIXES})
    for path in scan_paths:
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if path.name == "prepare_release_annotations.py" and (
                "PRIVATE_PATH_PATTERN" in line or "(?:/home/" in line
            ):
                continue
            m = PRIVACY_REGEX.findall(line)
            if m:
                hits.append((str(path), lineno, sorted(set(m)), line.strip()[:100]))
    if hits:
        for rel, ln, matches, snippet in hits[:25]:
            print(f"[FAIL] Privacy hit {rel}:{ln} {matches} -> {snippet}")
        raise AssertionError(f"Found {len(hits)} privacy hits in release tree")
    print("[PASS] Privacy hygiene scan passed (0 private paths, tokens, or internal hosts)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-data",
        action="store_true",
        help="Fail if large Hugging Face parquet/mapping files have not yet been downloaded into DATA_ROOT.",
    )
    args = parser.parse_args()

    check_governance_files()
    check_pinned_checksums()
    check_syntax()
    check_unit_tests()
    check_data_manifest(require_data=args.require_data)
    check_receipt_numbers()
    check_markdown_links()
    check_privacy_hygiene()
    print("\nALL RELEASE INTEGRITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
