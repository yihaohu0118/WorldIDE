import unittest

from .build_temporal_motion_operator_sft import temporal_row, motion_row
from .supervision_contract import validate_supervision, supervision_mass


class SupervisionContractTest(unittest.TestCase):
    def test_operator_builders_supervise_the_existing_answer(self):
        state = {"state_uid": "unit:1", "source_video_id": "unit", "physical_scene_key": "unit",
                 "split": "train", "messages": [{"role": "user", "content": [
                     {"type": "image", "image": f"frame-{index}.jpg"} for index in range(32)]}]}
        for row in [temporal_row(state), motion_row(state, "right", [1.0, 0.0])]:
            self.assertEqual(validate_supervision(row), 1)
            self.assertEqual(row["supervised_assistant_ordinals"], [0])
            row["supervised_assistant_ordinals"] = [1]
            with self.assertRaisesRegex(ValueError, "ordinals"):
                validate_supervision(row)

    def test_nonuniform_turn_mass_and_masked_turns(self):
        row={"messages":[{"role":"assistant","content":[{"type":"text","text":"x"}]} for _ in range(3)],
             "supervised_assistant_ordinals":[0,2],"assistant_turn_loss_weights":[.5,.25,.25]}
        self.assertEqual(supervision_mass(row),.75)
        row['assistant_turn_loss_weights']=[.5,.25]
        with self.assertRaisesRegex(ValueError,'every assistant'):supervision_mass(row)


if __name__ == "__main__":
    unittest.main()
