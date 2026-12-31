import json
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@unittest.skipUnless(find_spec("cv2"), "requires OpenCV")
class CollectionTests(unittest.TestCase):
    def setUp(self):
        from so101_act import collect as c

        self.c = c
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "demo"
        self.raw = np.full((1536, 2048), 90, np.uint8)
        self.x = SimpleNamespace(error=None, rate={"device_fps": 44.7})
        self.w = SimpleNamespace(
            index=0,
            check=lambda: (time.perf_counter(), np.zeros((480, 640, 3), np.uint8)),
        )
        cfg = {"mapping": {k: {"feature": k + ".pos"} for k in c.MOTORS}}
        self.s = c.Session(
            self.x,
            self.w,
            self.root,
            {
                "calibration.json": json.dumps(cfg).encode(),
                "skeleton.xml": b"<mujoco/>",
            },
            [1.0, 1.0, 1.0],
            1,
        )
        self.q = {k: float(i) for i, k in enumerate(c.FEATURES)}

    def observe(self, age=0):
        now = time.perf_counter()
        self.x.latest = (12, 400000, now - age, self.raw)
        self.s.observe(self.q, now)

    def test_feed(self):
        c = self.c

        class Fake:
            cameras = {}
            config = SimpleNamespace(use_degrees=True)
            bus = SimpleNamespace(
                sync_read=lambda key: {n: float(i) for i, n in enumerate(c.MOTORS)}
            )

            def get_observation(self):
                self.bus.sync_read("Present_Position")
                return [f.read_latest() for f in self.cameras.values()]

        self.observe()
        robot = c.attach(Fake(), self.s)
        self.assertEqual(
            [im.shape for im in robot.get_observation()], [(480, 640, 3)] * 2
        )
        with self.assertRaises(RuntimeError):
            self.observe(0.2)

    def test_awb(self):
        a = np.full((480, 640, 3), [50, 100, 200], np.uint8)
        np.testing.assert_allclose(self.c.white_balance(a), [2, 1, 0.5])
        self.assertIsNone(self.c.white_balance(a * 0))

    def test_retry(self):
        self.observe()
        self.s.add(
            {"action": np.arange(6), "observation.state": np.arange(6)}, lambda f: None
        )
        self.s.discard()
        self.assertEqual(self.s.frames, [])
        self.assertEqual(self.s.ep, 0)
        self.observe()
        with self.assertRaises(ValueError):
            self.s.add(
                {"action": np.arange(6), "observation.state": np.zeros(6)},
                lambda f: None,
            )

    def test_export(self):
        c = self.c
        root = self.root
        rows = []
        for i in range(4):
            self.observe()
            f = {
                "episode_index": 0,
                "frame_index": i,
                "action": (np.arange(6) + i).tolist(),
                "observation.state": list(self.q.values()),
            }
            self.s.add(f, rows.append)
        self.s.save(self.s.discard)
        self.assertEqual(self.s.ep, 1)
        (root / "meta").mkdir()
        (root / "data").mkdir()
        features = {k: {} for k in c.KEYS}
        features["observation.state"] = {"names": list(c.FEATURES)}
        (root / "meta/info.json").write_text(
            json.dumps(
                dict(fps=30, total_frames=4, total_episodes=1, features=features)
            )
        )
        pq.write_table(pa.Table.from_pylist(rows), root / "data/test.parquet")
        for key in c.KEYS:
            folder = root / "videos" / key
            folder.mkdir(parents=True)
            writer = c.cv.VideoWriter(
                str(folder / "test.mp4"),
                c.cv.VideoWriter_fourcc(*"mp4v"),
                30,
                (640, 480),
            )
            self.assertTrue(writer.isOpened())
            for i in range(4):
                writer.write(np.full((480, 640, 3), i, np.uint8))
            writer.release()
        out = c.pack(root)
        self.assertEqual(c.inspect_dataset(out)["frames"], 4)
        out.unlink()
        (root / "d50/ep_000000.jsonl").write_text("")
        with self.assertRaises(ValueError):
            c.pack(root)
        self.assertFalse(out.exists())

    def test_keys(self):
        from so101_act.controls import dispatch

        e = {}
        dispatch("r", e)
        self.assertTrue(e["rerecord_episode"])
        e = {}
        dispatch("right", e)
        self.assertEqual(e, {"exit_early": True})
        dispatch("q", e)
        self.assertTrue(e["stop_recording"])

    def test_optional_validation(self):
        import os
        from unittest.mock import patch

        args = SimpleNamespace(
            settings=Path("settings"), leader="COM9", follower="COM7", serial=None
        )
        args.settings = Path(self.tmp.name) / "settings"
        args.settings.mkdir()
        for name, data in self.s.settings.items():
            (args.settings / name).write_bytes(data)
        answers = iter(["skip", "repeat", "accept"])

        def simulate(cmd, check):
            folder = Path("local/validation") / cmd[cmd.index("--session-id") + 1]
            folder.mkdir(parents=True)
            (folder / "decision.json").write_text(
                json.dumps(dict(decision=next(answers)))
            )
            (folder / "report.json").write_text('{"marked":{"valid":1}}')
            (folder / "alignment.json").write_text("{}")

        previous = os.getcwd()
        try:
            os.chdir(self.tmp.name)
            with patch.object(self.c.subprocess, "run", side_effect=simulate) as run:
                self.assertFalse(self.c.validate_first(args, self.s.settings))
                self.assertTrue(self.c.validate_first(args, self.s.settings))
                self.assertEqual(run.call_count, 3)
                self.assertIn("validation_report.json", self.s.settings)
        finally:
            os.chdir(previous)
