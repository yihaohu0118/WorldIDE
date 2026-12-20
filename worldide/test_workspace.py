import unittest

from worldide.dsl import parse_program
from worldide.workspace import TypedValue, TypedWorkspace, WorkspaceError


class WorkspaceTests(unittest.TestCase):
    def test_exact_leaf_is_reused_across_programs(self):
        program = parse_program({
            "version": 2,
            "program": {"op": "locate", "entity": "cup", "time": {"turn": 2}},
            "output_type": "text",
        })
        calls = []

        def resolver(node, boundary):
            calls.append((node, boundary))
            return TypedValue("location", [1.0, 2.0], "meters"), ("frame-2",)

        workspace = TypedWorkspace("video")
        first = workspace.execute(program, boundary=3, resolver=resolver)
        second = workspace.execute(program, boundary=5, resolver=resolver)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first.trace[0]["cache"], "miss")
        self.assertEqual(second.trace[0]["cache"], "hit")

    def test_current_time_is_boundary_specific(self):
        program = parse_program({
            "version": 2,
            "program": {"op": "locate", "entity": "cup", "time": "current"},
            "output_type": "text",
        })
        calls = []

        def resolver(node, boundary):
            calls.append(boundary)
            return TypedValue("location", [boundary, 0.0], "meters"), (f"frame-{boundary}",)

        workspace = TypedWorkspace("video")
        workspace.execute(program, boundary=3, resolver=resolver)
        workspace.execute(program, boundary=5, resolver=resolver)
        self.assertEqual(calls, [3, 5])

    def test_difference_is_deterministic(self):
        program = parse_program({
            "version": 2,
            "program": {
                "op": "difference",
                "left": {"op": "count", "entity": "cup", "scope": "history"},
                "right": {"op": "count", "entity": "plate", "scope": "history"},
            },
            "output_type": "number",
        })

        def resolver(node, boundary):
            return TypedValue("count", 4 if node["entity"] == "cup" else 1), ()

        result = TypedWorkspace("video").execute(program, boundary=8, resolver=resolver)
        self.assertEqual(result.value, TypedValue("number", 3.0))
        self.assertEqual([item["cache"] for item in result.trace], ["miss", "miss", "miss"])

    def test_append_only_conflict_is_rejected(self):
        program = parse_program({
            "version": 2,
            "program": {"op": "count", "entity": "cup", "scope": {"turn": 1}},
            "output_type": "number",
        })
        workspace = TypedWorkspace("video")
        workspace.execute(program, boundary=2, resolver=lambda n, b: (TypedValue("count", 1), ()))
        with self.assertRaises(WorkspaceError):
            workspace._write(program.expression, 2, TypedValue("count", 2), ())

    def test_snapshot_round_trip_reuses_value_and_rejects_source_change(self):
        program = parse_program({
            "version": 2,
            "program": {"op": "count", "entity": "cup", "scope": {"turn": 1}},
            "output_type": "number",
        })
        workspace = TypedWorkspace("video")
        workspace.execute(
            program, boundary=2,
            resolver=lambda n, b: (TypedValue("count", 3), ("frame-1",)),
        )
        restored = TypedWorkspace.from_snapshot(workspace.snapshot())
        calls = []
        result = restored.execute(
            program, boundary=4,
            resolver=lambda n, b: calls.append(1) or (TypedValue("count", 9), ()),
        )
        self.assertEqual(result.value, TypedValue("count", 3))
        self.assertEqual(calls, [])
        broken = workspace.snapshot()
        broken["entries"][0]["source_id"] = "other-video"
        with self.assertRaises(WorkspaceError):
            TypedWorkspace.from_snapshot(broken)


if __name__ == "__main__":
    unittest.main()
