import unittest

import numpy as np

from worldide.compile_taskblind_state_data import (
    FRAME_INDICES, TURN_ENDPOINTS, axis_angle_matrix, camera_coordinates,
)


class TaskBlindStateDataTest(unittest.TestCase):
    def test_fixed_schedule_has_eight_new_frames_per_turn(self):
        self.assertEqual(len(FRAME_INDICES), 32)
        self.assertEqual(TURN_ENDPOINTS, (31, 63, 95, 127))
        for turn, endpoint in enumerate(TURN_ENDPOINTS, 1):
            self.assertEqual(FRAME_INDICES[turn * 8 - 1], endpoint)
            self.assertEqual(len(FRAME_INDICES[(turn - 1) * 8:turn * 8]), 8)

    def test_axis_angle_and_camera_coordinates(self):
        rotation = axis_angle_matrix(np.asarray([0.0, np.pi / 2.0, 0.0]))
        self.assertTrue(np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-8))
        pose = np.eye(4)
        pose[:3, :3] = rotation.T
        point = np.asarray([1.0, 0.0, 0.0])
        self.assertTrue(np.allclose(camera_coordinates(pose, point), rotation @ point))


if __name__ == "__main__":
    unittest.main()
