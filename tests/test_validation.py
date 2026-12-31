import unittest
from collections import deque
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(
    find_spec("cv2") and find_spec("scipy"), "requires calibration extras"
)
class ValidationTests(unittest.TestCase):
    def setUp(self):
        from so101_act.calibration.solve import layout
        from so101_act.validation import Validation, transform

        v = Validation.__new__(Validation)
        v.K = np.array([[1700.0, 0, 1024], [0, 1700.0, 768], [0, 0, 1.0]])
        v.D = np.zeros(5)
        v.table = layout(np.array([300.0, 0, 0.2, 280, 250, 0, 0, 250, 0.1])) / 1000
        self.v = v
        self.pose = transform([0.4, -0.1, 0.3], [-0.15, -0.12, 0.72])
        self.obs = {i: v.project(self.pose, p) for i, p in enumerate(v.table)}

    def test_marker_integrity(self):
        self.assertIsNone(self.v.solve({i: self.obs[i] for i in range(2)}, True))
        self.obs[2] += 20
        self.assertIsNone(self.v.solve(self.obs, True))

    def test_startup_lock(self):
        from so101_act.validation import align

        b = deque(maxlen=10)
        self.obs.pop(2)
        for _ in range(9):
            self.assertIsNone(align(self.v, b, self.obs))
        np.testing.assert_allclose(align(self.v, b, self.obs)[0], self.pose, atol=1e-6)
        self.assertIsNone(align(self.v, b, {}))
        self.assertFalse(b)

    def test_motion_prevents_lock(self):
        from so101_act.validation import align

        b = deque(maxlen=10)
        for j in range(12):
            pose = self.pose.copy()
            pose[0, 3] += j * 0.002
            self.assertIsNone(
                align(
                    self.v,
                    b,
                    {i: self.v.project(pose, p) for i, p in enumerate(self.v.table)},
                )
            )

    def test_units_and_missing(self):
        from so101_act.validation import difference, summary, transform

        r = difference(transform([0, 0, np.pi / 2], [0.003, 0.004, 0]), np.eye(4))
        self.assertAlmostEqual(r["mm"], 5)
        self.assertAlmostEqual(r["deg"], 90)
        self.assertEqual(summary([{}, r])["valid_fraction"], 0.5)
        self.assertIsNone(summary([])["valid_fraction"])

    def test_roi_and_display(self):
        from so101_act.validation import panel

        self.assertEqual(self.v.roi(np.eye(4)), None)
        x, y = self.v.roi(self.pose)
        self.assertEqual((x % 2, y % 2), (0, 0))
        im = panel(
            np.zeros((1536, 2048), np.uint8),
            self.obs,
            0,
            None,
            {"status": "Aligning"},
            None,
            None,
            {"valid": 0, "frames": 0},
            "Test",
            False,
        )
        self.assertEqual(im.shape, (748, 1248, 3))
