import unittest

from worldide.dsl import parse_program
from worldide.policy_library import PolicyLibrary
from worldide.renderer import AnswerContract
from worldide.runtime import WorldIDERuntime
from worldide.workspace import TypedValue, WorkspaceError


class RuntimeTests(unittest.TestCase):
    def test_policy_and_state_reuse_are_reported_separately(self):
        first = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "distance", "subject": "cup", "reference": "sink",
                        "time": {"turn": 2}, "frame": "world"},
        })
        second = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "distance", "subject": "chair", "reference": "table",
                        "time": {"turn": 4}, "frame": "world"},
        })
        calls = []

        def resolver(node, boundary):
            calls.append(node)
            value = 1.25 if node["subject"] == "cup" else 2.5
            return TypedValue("number", value, "meters"), (f"frame-{boundary}",)

        policies = PolicyLibrary()
        policies.register_verified(first, instance_id="verified-1")
        runtime = WorldIDERuntime(source_id="episode-1", resolver=resolver, policy_library=policies)
        one = runtime.run(
            first, source_id="episode-1", boundary=5, contract=AnswerContract("number"),
        )
        repeated = runtime.run(
            first, source_id="episode-1", boundary=7, contract=AnswerContract("number"),
        )
        other = runtime.run(
            second, source_id="episode-1", boundary=7, contract=AnswerContract("number"),
        )
        self.assertTrue(one.policy_reused)
        self.assertEqual(repeated.trace[0]["cache"], "hit")
        self.assertTrue(other.policy_reused)
        self.assertEqual(other.trace[0]["cache"], "miss")
        self.assertEqual((one.answer, other.answer), ("1.25", "2.5"))
        self.assertEqual(len(calls), 2)

    def test_cross_source_use_is_rejected(self):
        program = parse_program({
            "version": 2, "output_type": "number",
            "program": {"op": "count", "entity": "cup", "scope": "history"},
        })
        runtime = WorldIDERuntime(
            source_id="episode-1",
            resolver=lambda node, boundary: (TypedValue("count", 2), ()),
        )
        with self.assertRaises(WorkspaceError):
            runtime.run(
                program, source_id="episode-2", boundary=3,
                contract=AnswerContract("number"),
            )


if __name__ == "__main__":
    unittest.main()
