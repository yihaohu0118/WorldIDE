"""Unit tests for WorldIDE release tooling, checkpoint identity, rebase contract,
and third-party/diagnostic manifest integrity.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from .checkpoint_identity import assert_model_dir_readable, resolve_checkpoint_identity


RELEASE_ROOT = Path(__file__).resolve().parents[1]


class ReleaseToolingTests(unittest.TestCase):
    def test_checkpoint_identity_accepts_standard_hf_dir_without_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text('{"model_type": "qwen3_vl"}\n')
            (model_dir / "model.safetensors.index.json").write_text('{"weight_map": {}}\n')
            assert_model_dir_readable(model_dir)
            id_no_marker = resolve_checkpoint_identity(model_dir)
            self.assertEqual(len(id_no_marker), 64)

            (model_dir / "MATERIALIZATION_COMPLETE.json").write_text('{"format": "test"}\n')
            id_with_marker = resolve_checkpoint_identity(model_dir)
            self.assertEqual(len(id_with_marker), 64)
            self.assertNotEqual(id_no_marker, id_with_marker)

    def test_checkpoint_identity_rejects_missing_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_identity(Path(tmp))

    def test_rebase_emits_full_training_metadata_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media_root = root / "media_store"
            img_rel = "media/categorical/uniform_causal/sample.jpg"
            img_path = media_root / img_rel
            img_path.parent.mkdir(parents=True)
            img_path.write_bytes(b"\xff\xd8\xff\xe0dummyjpeg")

            in_pq = root / "mini_annotations.parquet"
            df = pd.DataFrame(
                [
                    {
                        "uid": "u1",
                        "relation_family": "categorical",
                        "workfirst_family": "P",
                        "worldide_family": "chronoreplay_native",
                        "component": "source_gt_uniform_causal_direct_answer",
                        "sample_loss_weight": 1.0,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": img_rel, "text": None},
                                    {"type": "text", "image": None, "text": "Which object?"},
                                ],
                            },
                            {
                                "role": "assistant",
                                "content": [{"type": "text", "image": None, "text": "A"}],
                            },
                        ],
                    }
                ]
            )
            df.to_parquet(in_pq, index=False)

            out_dir = root / "rebased_bundle"
            out_pq = out_dir / "train.parquet"
            script = RELEASE_ROOT / "scripts" / "data" / "prepare_release_annotations.py"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "rebase",
                    "--input",
                    str(in_pq),
                    "--media-root",
                    str(media_root),
                    "--output",
                    str(out_pq),
                    "--weights-mode",
                    "worldide",
                    "--verify-media",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["verified_on_disk"])
            self.assertEqual(payload["unique_images"], 1)

            for fname in ("train.parquet", "REPORT.json", "EFFECTIVE_AUDIT.json", "MEDIA_DECODE_READY.json", "DATA_READY"):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")

            report = json.loads((out_dir / "REPORT.json").read_text())
            audit = json.loads((out_dir / "EFFECTIVE_AUDIT.json").read_text())
            media = json.loads((out_dir / "MEDIA_DECODE_READY.json").read_text())
            self.assertEqual(report["format"], "arr_spatial.protected_native_mass.v1")
            self.assertEqual(report["status"], "DATA_READY")
            self.assertEqual(audit["status"], "PASS")
            self.assertEqual(audit["files"]["train.parquet"]["sha256"], report["train_sha256"])
            self.assertEqual(media["bad_count"], 0)

    def test_third_party_mapping_and_diagnostics_present_and_complete(self) -> None:
        data_dir = RELEASE_ROOT / "data"
        summary_path = data_dir / "manifests" / "third_party_source_mapping_summary.json"
        if not summary_path.is_file():
            self.skipTest("data/manifests not mounted in isolated code checkout")
        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["total_mapped_rows"], 14837)
        self.assertEqual(summary["total_unique_images"], 302279)
        self.assertEqual(summary["privacy_audit"]["private_strings"], 0)

        gz_path = data_dir / "manifests" / "third_party_source_mapping.jsonl.gz"
        if gz_path.is_file():
            with gzip.open(gz_path, "rt", encoding="utf-8") as handle:
                first = json.loads(handle.readline())
            self.assertIn("relative_media_paths", first)
            self.assertTrue(all(p.startswith("media/") for p in first["relative_media_paths"]))

        pa_report = json.loads((data_dir / "diagnostics" / "pairacc" / "REPORT.json").read_text())
        sp_report = json.loads((data_dir / "diagnostics" / "state_plane" / "REPORT.json").read_text())
        self.assertEqual(pa_report["pairs"], 626)
        self.assertEqual(pa_report["cases"], 1252)
        self.assertEqual(sp_report["validation_queries"], 14435)
        self.assertEqual(sp_report["validation_states"], 520)


if __name__ == "__main__":
    unittest.main()
