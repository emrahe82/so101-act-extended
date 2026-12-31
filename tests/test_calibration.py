import sys
import unittest
from importlib.util import find_spec
from unittest.mock import MagicMock, patch

import numpy as np


@unittest.skipUnless(
    find_spec("cv2") and find_spec("scipy"), "requires calibration extras"
)
class CalibrationTests(unittest.TestCase):
    def test_color_and_gamma(self):
        from so101_act.cameras import grayscale, scene_rgb

        raw = np.full((1536, 2048), 100, np.uint8)
        gray, cuco = grayscale(raw)
        self.assertEqual(gray[100, 100], 100)
        self.assertEqual(cuco[100, 100], round((100 / 255 * 0.9) ** (1 / 2.4) * 255))
        raw[::2, ::2] = 20
        raw[1::2, 1::2] = 210
        rgb = scene_rgb(raw, gamma=1, brightness=1)
        self.assertEqual(rgb.shape, (480, 640, 3))
        self.assertEqual(rgb[0, 0].tolist(), [210, 100, 20])

    def test_device_clock(self):
        from so101_act.cameras import device_rate

        d = device_rate([(10, 0), (12, 50000), (13, 75000)])
        self.assertEqual(d["device_fps"], 40)
        self.assertEqual(d["id_gaps"], 1)
        with self.assertRaises(ValueError):
            device_rate([(1, 4), (1, 5)])

    def test_raw_lifetime_and_cleanup(self):
        from so101_act.cameras import capture

        x = MagicMock()
        cam = x.xiapi.Camera.return_value
        for k, v in zip(("width", "height", "offsetX", "offsetY"), (2048, 1536, 8, 4)):
            getattr(cam, "get_" + k).return_value = v
        im = x.xiapi.Image.return_value
        im.nframe, im.tsSec, im.tsUSec = 10, 2, 30
        raw = np.zeros((1536, 2048), np.uint8)
        im.get_image_data_numpy.return_value = raw
        with patch.dict(sys.modules, {"ximea": x}):
            stream = capture()
            i, t, _, frame = next(stream)
            raw.fill(50)
            self.assertEqual((i, t, frame.max()), (10, 2000030, 0))
            cam.get_image.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                next(stream)
        cam.stop_acquisition.assert_called_once()
        cam.close_device.assert_called_once()

    def test_aruco(self):
        from so101_act.calibration.markers import detect, marker

        image = np.full((1536, 2048), 255, np.uint8)
        for i in range(4):
            image[200:320, 200 + 300 * i : 320 + 300 * i] = marker(i)
        self.assertEqual(set(detect(image)), set(range(4)))

    def test_fresh(self):
        from so101_act.calibration.studio import self_test

        self_test()

    def test_table(self):
        from so101_act.calibration.solve import layout, project, solve

        p = layout(np.array([300, 0, 0.4, 300, 250, 0.1, 0, 250, -0.1]))
        u = np.array(
            [
                project(p, np.array([-150.0, -120.0, 800 + i, 0.1, 0.2, 0.01]))
                for i in range(4)
            ]
        )
        u[1, 2] = np.nan
        found, _ = solve(u)
        np.testing.assert_allclose(found, p, atol=0.02)

    def test_capture_decision(self):
        from so101_act.calibration.engine import decode
        from so101_act.calibration.studio import decision

        row = dict(
            t_camera_m=[0, 0, 0.6],
            rvec_camera=[0, 0, 0],
            corners_px={1: [], 2: []},
            nominal_px=0.5,
        )
        self.assertEqual(decision(True, True, row, []), "READY")
        self.assertIn("similar", decision(True, True, row, [row]))
        self.assertEqual(decode(np.zeros((384, 384), np.uint8))[2], {})
