import unittest
from contextlib import ExitStack, nullcontext
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from so101_act import shadow as s
from so101_act.shadow_policy import project


class TestShadow(unittest.TestCase):
    def test_invalid_predictions(self):
        for actions in (np.zeros((99, 6)), np.full((100, 6), np.nan)):
            with self.assertRaises(ValueError):
                project(None, actions)

    def test_driver_continues_without_observer(self):
        from so101_act.shadow_driver import drive
        from so101_act.shadow_link import JOINTS

        obs = dict.fromkeys(JOINTS, 1)

        class Fake:
            config = SimpleNamespace(use_degrees=True)

            def get_observation(self):
                return obs

        original = Fake.get_observation
        sock = Mock()
        sock.sendto.side_effect = [
            56,
            BlockingIOError(),
            ConnectionResetError(),
            RuntimeError(),
            56,
        ]

        def main():
            for _ in range(5):
                self.assertIs(Fake().get_observation(), obs)

        drive(Fake, main, sock)
        self.assertIs(Fake.get_observation, original)
        self.assertEqual(sock.sendto.call_count, 5)

    def test_viewer(self):
        rgb = np.ones((480, 640, 3), np.uint8)
        x = SimpleNamespace(error=None, latest=(0, 0, 1, rgb))
        wrist = SimpleNamespace(error=None, latest=(1, rgb))
        args = SimpleNamespace(
            settings=None, backend="mock", inbox=Mock(), results=Queue()
        )
        feed = Mock()
        feed.latest.return_value = (1, [1] * 6, 0)
        stages = []

        def key(_):
            if len(stages) == 1:
                wrist.latest = (0.4, rgb)
                args.results.put(("path", 1, None, None, 0))
            elif len(stages) == 2:
                wrist.latest = (1, rgb)
                x.error = RuntimeError("camera lost")
            elif len(stages) == 3:
                x.error = None
                x.latest = (4, 0, 1, rgb)
            else:
                return 113
            return -1

        def draw(images, pose, result, mode, *unused):
            self.assertIsNotNone(pose)
            self.assertEqual(bool(images[0].any()), "XIMEA LOST" not in mode)
            self.assertEqual(bool(images[1].any()), "WRIST LOST" not in mode)
            stages.append(mode)
            self.assertIsNone(result)
            return np.zeros((830, 1480, 3), np.uint8)

        with ExitStack() as stack:

            def replace(name, value):
                stack.enter_context(patch("so101_act." + name, value))

            replace("shadow_camera.streams", lambda _: nullcontext((x, wrist)))
            replace("collect.white_balance", lambda _: np.ones(3))
            replace("cameras.scene_rgb", lambda *a, **kw: rgb)
            replace("shadow.clock", lambda: 1)
            replace("shadow.RobotFK", Mock())
            replace(
                "shadow.View",
                lambda: SimpleNamespace(mouse=None, draw=draw, hist=[], key=Mock()),
            )
            replace("shadow.arm", lambda _: np.zeros((6, 3)))
            replace("shadow.geometry", lambda *_: np.zeros((2, 3)))
            for name in (
                "namedWindow",
                "resizeWindow",
                "setMouseCallback",
                "imshow",
                "destroyAllWindows",
                "getWindowProperty",
            ):
                replace("shadow.cv." + name, Mock(return_value=1))
            replace("shadow.cv.waitKey", key)
            s.viewer(args, feed)
        self.assertEqual(args.inbox.put_nowait.call_count, 2)
        self.assertIn("WRIST LOST", stages[1])
        self.assertIn("XIMEA LOST", stages[2])
        self.assertEqual(stages[0], stages[3])


def _lost_viewer(args, command):
    import os

    command.value = s.START
    args.wait(8)
    os._exit(7)


class TestCombined(unittest.TestCase):
    def test_controls(self):
        cmd = SimpleNamespace(value=s.WAIT)
        c = s.Controls(cmd)
        c.key(13, False)
        self.assertEqual(cmd.value, s.WAIT)
        c.key(13, True)
        for key in b"yqnyq":
            self.assertFalse(c.key(key, False))
            self.assertEqual(cmd.value, s.START)
        self.assertTrue(c.key(ord("y"), False))
        self.assertEqual(cmd.value, s.STOP)

    def test_confirmed_exit(self):
        cmd = SimpleNamespace(value=s.START)

        class Robot:
            def get_observation(self):
                return {}

        def native():
            Robot().get_observation()
            cmd.value = s.STOP
            with self.assertRaises(KeyboardInterrupt):
                Robot().get_observation()

        s.drive(Robot, native, Mock(), cmd)

    def test_process_loss(self):
        go = s.mp.get_context("spawn").Event()
        calls = []

        class Robot:
            def get_observation(self):
                calls.append(1)
                return {}

        def native():
            child = next(
                p for p in s.mp.active_children() if p.name.startswith("SpawnProcess")
            )
            robot = Robot()
            robot.get_observation()
            go.set()
            child.join(5)
            self.assertEqual(child.exitcode, 7)
            for _ in range(100):
                robot.get_observation()

        with patch.object(s, "display", _lost_viewer):
            s.combined(go, Robot, native)
        self.assertEqual(len(calls), 101)


def _stalled(index, buf, stamp, lock, quit_flag):
    import time

    with lock:
        buf[0] = 77
        stamp.value = time.perf_counter()
    time.sleep(30)


class TestRecovery(unittest.TestCase):
    def test_blocked_reader(self):
        import time

        from so101_act.shadow_camera import RecoveringWrist

        w = RecoveringWrist(0, _stalled)
        w.start()
        try:
            end = time.perf_counter() + 16
            while time.perf_counter() < end:
                if w.attempt > 1 and w.latest and not w.error:
                    self.assertEqual(w.latest[1][0, 0, 0], 77)
                    return
                time.sleep(0.05)
            self.fail("No replacement frame")
        finally:
            w.stop.set()
            w.join(5)
            self.assertFalse(w.is_alive())


class TestPerspective(unittest.TestCase):
    def test_project_and_reset(self):
        from so101_act.shadow_projection import Perspective

        cam = Perspective.__new__(Perspective)
        cam.base = np.eye(3)
        cam.offset = np.zeros(3)
        cam.K = np.array([[1024.0, 0, 1024], [0, 1024, 768], [0, 0, 1]])
        cam.dist = np.zeros(5)
        cam.set_pose([0, 0, 0], [0, 0, 1000], "test")
        np.testing.assert_array_equal(cam.project([0, 0, 0], 1), [1058, 418])
        np.testing.assert_array_equal(cam.project([500, 0, 0], 1), [1255, 418])
        view = s.View()
        view.camera = cam
        view.orbit = True
        view.key(ord("r"))
        self.assertFalse(view.orbit)
        self.assertIs(view.camera, cam)


class TestGhost(unittest.TestCase):
    def test_fade_repeat_and_movement(self):
        from so101_act.shadow_ghost import Loop

        loop = Loop()
        q = np.zeros(6)
        self.assertFalse(loop.update(q, 0))
        self.assertTrue(loop.update(q, 0.3))
        loop.track = np.repeat(np.arange(101)[:, None], 6, axis=1)
        loop.start = 0
        self.assertGreater(loop.frame(0)[1], loop.frame(3.3)[1])
        np.testing.assert_allclose(loop.frame(1)[0], 30)
        np.testing.assert_allclose(loop.frame(3.64)[0], 0.2)
        self.assertTrue(loop.update(q + 0.1, 4))
        self.assertIsNotNone(loop.track)
        self.assertFalse(loop.update(q + 2, 4.1))
        self.assertIsNone(loop.track)
        self.assertTrue(loop.update(q + 2, 4.4))
        self.assertFalse(loop.update(q + [2, 2, 2, 2, 2, 6], 5))
