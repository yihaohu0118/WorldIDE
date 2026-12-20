import unittest

from worldide.dsl import parse_program
from worldide.policy import policy_signature, policy_template
from worldide.policy_library import PolicyLibrary, PolicyLibraryError


class PolicyTests(unittest.TestCase):
    def test_instance_values_collapse_into_one_policy(self):
        first = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "distance", "subject": "cup", "reference": "sink",
                        "time": {"turn": 3}, "frame": "world"},
        })
        second = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "distance", "subject": "chair", "reference": "table",
                        "time": {"turn": 8}, "frame": "world"},
        })
        self.assertEqual(policy_signature(first), policy_signature(second))

    def test_temporal_mode_and_frame_remain_policy_conditions(self):
        current = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "distance", "subject": "cup", "reference": "sink",
                        "time": "current", "frame": "ego"},
        })
        historical = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "distance", "subject": "cup", "reference": "sink",
                        "time": {"turn": 2}, "frame": "world"},
        })
        self.assertNotEqual(policy_signature(current), policy_signature(historical))

    def test_repeated_entity_binding_is_preserved(self):
        program = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "distance", "subject": "cup", "reference": "cup",
                        "time": "current"},
        })
        template = policy_template(program)["program"]
        self.assertEqual(template["subject"], template["reference"])

    def test_verified_policy_snapshot_round_trip(self):
        program = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "count", "entity": "cup", "scope": "history"},
        })
        library = PolicyLibrary()
        library.register_verified(program, instance_id="case-1")
        library.record_attempt(program)
        restored = PolicyLibrary.from_snapshot(library.snapshot())
        self.assertIsNotNone(restored.lookup(program))
        self.assertEqual(restored.lookup(program).attempted_executions, 1)
        broken = library.snapshot()
        broken["records"][0]["template"]["output_type"] = "text"
        with self.assertRaises(PolicyLibraryError):
            PolicyLibrary.from_snapshot(broken)


if __name__ == "__main__":
    unittest.main()
