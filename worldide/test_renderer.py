import unittest

from worldide.dsl import parse_program
from worldide.renderer import AnswerContract, RenderError, render_native
from worldide.workspace import TypedValue


class RendererTests(unittest.TestCase):
    def test_metric_and_timestamp_render_without_extra_text(self):
        self.assertEqual(
            render_native(TypedValue("number", 1.5, "meters"), AnswerContract("number")),
            "1.5",
        )
        self.assertEqual(
            render_native(TypedValue("time", 3), AnswerContract("timestamp")),
            "3",
        )

    def test_choice_can_render_visible_text_or_label(self):
        options = {"A": "left", "B": "right"}
        self.assertEqual(
            render_native(
                TypedValue("direction", "right"),
                AnswerContract.from_mapping("choice", options),
            ),
            "right",
        )
        self.assertEqual(
            render_native(
                TypedValue("index", 0),
                AnswerContract.from_mapping("choice", options, choice_style="label"),
            ),
            "A",
        )

    def test_ambiguous_or_incompatible_values_fail_closed(self):
        with self.assertRaises(RenderError):
            render_native(
                TypedValue("direction", "front"),
                AnswerContract.from_mapping("choice", {"A": "left", "B": "right"}),
            )
        with self.assertRaises(RenderError):
            render_native(TypedValue("text", "two"), AnswerContract("number"))

    def test_program_contract_mismatch_is_rejected(self):
        program = parse_program({
            "version": 2, "program": {"op": "count", "entity": "cup", "scope": "history"},
            "output_type": "number",
        })
        with self.assertRaises(RenderError):
            render_native(
                TypedValue("count", 2),
                AnswerContract.from_mapping("choice", {"A": "one", "B": "two"}),
                program=program,
            )


if __name__ == "__main__":
    unittest.main()
