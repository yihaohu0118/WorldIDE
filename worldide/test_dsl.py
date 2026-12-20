import unittest

from worldide.dsl import ProgramError, normalize_json_text, parse_program


class DSLTests(unittest.TestCase):
    def test_relative_direction_program(self):
        program = parse_program({
            "version": 2,
            "program": {
                "op": "direction", "subject": "cup", "reference": "observer",
                "time": "current", "frame": {"turn": 2},
            },
            "output_type": "choice",
        }, required_output_type="choice")
        self.assertEqual(program.operators, ("direction",))
        self.assertFalse(program.direct_visual_fallback)

    def test_nested_difference(self):
        value = {
            "version": 2,
            "program": {
                "op": "difference",
                "left": {"op": "distance", "subject": "a", "reference": "b", "time": "current"},
                "right": {"op": "distance", "subject": "a", "reference": "b", "time": "start"},
            },
            "output_type": "number",
        }
        program = parse_program(value, required_output_type="number")
        self.assertEqual(program.node_count, 3)

    def test_future_or_negative_time_is_rejected(self):
        with self.assertRaises(ProgramError):
            parse_program({
                "version": 2,
                "program": {"op": "locate", "entity": "cup", "time": {"seconds": -1}},
                "output_type": "text",
            })

    def test_output_type_is_bound(self):
        with self.assertRaises(ProgramError):
            parse_program({
                "version": 2,
                "program": {"op": "direct_visual", "scope": "history"},
                "output_type": "choice",
            }, required_output_type="number")

    def test_candidate_set_supports_large_choice_questions(self):
        candidate = {"op": "locate", "entity": "room", "time": "current"}
        program = parse_program({
            "version": 2,
            "program": {
                "op": "nearest", "reference": candidate,
                "candidates": [
                    {"op": "locate", "entity": f"room {index}", "time": "current"}
                    for index in range(12)
                ],
            },
            "output_type": "choice",
        })
        self.assertEqual(program.node_count, 14)

    def test_week_long_pattern_and_day_time(self):
        program = parse_program({
            "version": 2,
            "program": {
                "op": "state_change", "entity": "cups on the table",
                "first": {"day": 1, "seconds": 3600}, "second": "current",
            },
            "output_type": "choice",
        })
        self.assertEqual(program.operators, ("state_change",))

        pattern = parse_program({
            "version": 2,
            "program": {
                "op": "pattern", "subject": "having lunch",
                "relation": "usual_location", "scope": "history",
            },
            "output_type": "choice",
        })
        self.assertEqual(pattern.operators, ("pattern",))

    def test_distance_accepts_redundant_reference_frame(self):
        program = parse_program({
            "version": 2,
            "program": {
                "op": "distance", "subject": "observer", "reference": "observer",
                "time": {"turn": 2}, "frame": "ego",
            },
            "output_type": "number",
        })
        self.assertEqual(program.expression["frame"], "ego")

    def test_known_output_wrapper_slip_is_normalized(self):
        broken = (
            '{"version":2,"program":{"op":"locate","entity":"cup",'
            '"time":"current"},{"output_type":"choice"}}'
        )
        with self.assertRaises(ProgramError):
            parse_program(broken, normalize_syntax=False)
        fixed, repairs = normalize_json_text(broken)
        self.assertEqual(repairs, ("flatten_wrapped_output_type",))
        self.assertEqual(parse_program(fixed).output_type, "choice")

    def test_symbolic_last_seen_time_and_nearest_frame(self):
        program = parse_program({
            "version": 2,
            "program": {
                "op": "nearest",
                "reference": {"op": "locate", "entity": "observer", "time": "last_seen"},
                "candidates": [{"op": "locate", "entity": "cup", "time": "current"}],
                "frame": "ego",
            },
            "output_type": "choice",
        })
        self.assertEqual(program.expression["frame"], "ego")


if __name__ == "__main__":
    unittest.main()
