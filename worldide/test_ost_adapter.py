import unittest
import json
from pathlib import Path
import tempfile

from worldide.ost_adapter import (
    build_scene_disjoint_manifest, plan_visible_turn, prepare_annotation, prompt_for_plan,
    render_ost_response, render_prediction_directory,
)


class OstAdapterTests(unittest.TestCase):
    def test_visible_contract_routing_covers_generic_numeric_families(self):
        cases = [
            ("How far is the cup now (in meters)?", "number", "number", "meters"),
            ("By how many degrees did I rotate?", "number", "number", "degrees"),
            ("Remember, how many plants have you seen?", "number", "count", "objects"),
            ("In which turn were you closest to the desk?", "timestamp", "time", "turns"),
            ("When did you first discover the sink? (index of the turn)", "timestamp", "time", "turns"),
        ]
        for question, output_type, kind, unit in cases:
            with self.subTest(question=question):
                plan = plan_visible_turn(question, [])
                self.assertEqual((plan.mode, plan.output_type), ("typed", output_type))
                self.assertEqual((plan.expected_kind, plan.expected_unit), (kind, unit))

    def test_options_force_native_answering(self):
        plan = plan_visible_turn("How many are on the left?", ["one", "two"])
        self.assertEqual((plan.mode, plan.output_type), ("native", "choice"))
        self.assertEqual(prompt_for_plan("question", plan), "question")

    def test_typed_value_is_rendered_for_official_scorer(self):
        plan = plan_visible_turn("How far in meters?", [])
        rendered, trace = render_ost_response(
            '{"status":"known","kind":"number","value":2.4,"unit":"meters"}',
            plan,
        )
        self.assertIn('"answer":"2.4"', rendered)
        self.assertEqual(trace["status"], "rendered")

    def test_wrong_unit_is_rejected_without_repair(self):
        raw = '{"status":"known","kind":"number","value":2.4,"unit":"feet"}'
        rendered, trace = render_ost_response(
            raw, plan_visible_turn("How far in meters?", []),
        )
        self.assertEqual(rendered, raw)
        self.assertEqual(trace["status"], "rejected")

    def test_two_stage_files_preserve_raw_history_and_render_score_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / "annotation.json"
            prepared = root / "prepared.json"
            annotation.write_text(json.dumps([{
                "scan_id": "scene", "turn_id": 1,
                "origin_question": "How far is the cup (in meters)?",
                "user_message": "wrapped question", "option": [],
                "type": "hidden-type-must-not-route", "answer": "99",
            }]), encoding="utf-8")
            receipt = prepare_annotation(annotation, prepared)
            row = json.loads(prepared.read_text(encoding="utf-8"))[0]
            self.assertEqual(receipt["route_counts"], {"typed:number": 1})
            self.assertIn("exactly the keys status", row["user_message"])

            raw_dir, rendered_dir = root / "raw", root / "rendered"
            raw_dir.mkdir()
            raw = '{"status":"known","kind":"number","value":1.75,"unit":"meters"}'
            (raw_dir / "scene.json").write_text(json.dumps({
                "scan_id": "scene",
                "user_message": [{
                    "turn_id": 1, "origin_question": row["origin_question"],
                    "prompt": row["user_message"], "option": [], "response": raw,
                    "type": "different-hidden-type", "answer": "0",
                }],
            }), encoding="utf-8")
            render_receipt = render_prediction_directory(raw_dir, rendered_dir)
            turn = json.loads((rendered_dir / "scene.json").read_text(encoding="utf-8"))["user_message"][0]
            self.assertEqual(turn["worldide_typed_response"], raw)
            self.assertIn('"answer":"1.75"', turn["response"])
            self.assertEqual(render_receipt["status_counts"], {"typed:rendered": 1})

    def test_holdout_manifest_is_source_group_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            training = root / "training.json"
            manifest = root / "manifest.json"
            rows = [
                {"scan_id": f"scene{index:04d}_00"}
                for index in range(10)
            ]
            source.write_text(json.dumps(rows), encoding="utf-8")
            training.write_text(json.dumps([
                {"scan_id": "scene0001_02"}, {"scan_id": "different_source"},
            ]), encoding="utf-8")
            receipt = build_scene_disjoint_manifest(source, training, manifest)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(payload["format"], "iclr_spatial.scene_disjoint_eval_manifest.v1")
            self.assertEqual(receipt["evaluation_scenes"], 9)
            self.assertEqual(payload["excluded_overlapping_scene_ids"], ["scene0001_00"])
            self.assertEqual(receipt["source_group_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
