"""Display tests only, no hardware or model weights needed."""

import unittest
import numpy as np
from so101_act.shadow_attention import Panel
from so101_act import shadow as s
from types import SimpleNamespace


class TestAttention(unittest.TestCase):
    def test_switch(self):
        p = Panel()
        self.assertIsNone(p.selection)
        p.key(ord("a"))
        self.assertEqual(p.selection, (-1, -1))
        p.key(ord("h"))
        p.key(ord("]"))
        self.assertEqual(p.selection, (0, 0))
        p.key(ord("t"))
        self.assertEqual(p.selection, (0, 15))
        p.key(ord("0"))
        self.assertEqual(p.selection, (-1, -1))
        p.key(ord("a"))
        self.assertFalse(p.active)

    def test_matching(self):
        p = Panel(True)
        x = np.zeros((480, 640, 3), dtype=np.uint8)
        imgs = (x, x)
        stats = dict(
            selection=(-1, -1),
            maps=np.ones((2, 15, 20)),
            shares=[47, 48, 1, 3, 1],
            total=623,
        )
        p.update(imgs, stats, 1.0)
        x[:] = 255
        canvas = p.draw(imgs, "mode", "note", "footer", "FK C", "cpu")
        self.assertEqual(canvas[200, 200, 0], 255)
        self.assertTrue((canvas[500, 100, :] < 150).all())
        p.key(ord("H"))
        p.update(imgs, stats, 2.0)
        self.assertIsNone(p.cached)
        p.clear()
        self.assertIsNone(p.stats)

    def test_no_control_keys(self):
        panel = Panel(True)
        controls = s.Controls(SimpleNamespace(value=s.START))
        for k in "AHT[]L0a":
            self.assertFalse(controls.key(ord(k), True))
            panel.key(ord(k))
            self.assertEqual(controls.command.value, s.START)
