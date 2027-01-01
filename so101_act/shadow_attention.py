"""Matched-frame decoder heatmaps. No robot or PyTorch imports."""

from collections import deque
from time import perf_counter
import cv2 as cv
import numpy as np

mint = (176, 227, 93)
gold = (65, 180, 255)
muted = (190, 171, 144)
white = (244, 239, 226)


class Panel:
    def __init__(self, active=False):
        self.active = active
        self.live = True
        self.head = self.query = -1
        self.clear()

    def clear(self):
        self.cached = None
        self.times = deque(maxlen=10)
        self.stats = None

    @property
    def selection(self):
        return (self.head, self.query) if self.active else None

    def key(self, k):
        if self.active and k in (76, 108):
            self.live = not self.live
        elif k in (65, 97):
            self.active = not self.active
        elif self.active and k in (72, 104):
            self.head = (self.head + 2) % 9 - 1
        elif self.active and k in (91, 93):
            self.query = (self.query + 1 + (1 if k == 93 else -1)) % 101 - 1
        elif self.active and k in (84, 116):
            self.query = next(i for i in [0, 15, 30, 60, 99, 100] if i > self.query)
            if self.query == 100:
                self.query = -1
        elif self.active and k == 48:
            self.head = self.query = -1
        elif self.active and k in (71, 103):
            self.active = False
        else:
            return False
        self.clear()
        return True

    def update(self, images, stats, now):
        if stats.get("selection") != self.selection or not self.active:
            return
        start = perf_counter()
        tiles = []
        for rgb, weights in zip(images, stats["maps"], strict=True):
            tile = cv.cvtColor(
                cv.resize(rgb, (424, 318), interpolation=cv.INTER_AREA),
                cv.COLOR_RGB2BGR,
            )
            mask = cv.resize(weights, (424, 318), interpolation=cv.INTER_LINEAR)
            heat = cv.applyColorMap(
                np.clip(mask * 127.5, 0, 255).astype("uint8"), cv.COLORMAP_INFERNO
            )
            tiles.append((tile, cv.addWeighted(tile, 0.55, heat, 0.45, 0)))
        self.cached = tiles
        self.times.append(now)
        self.stats = stats
        self.draw_ms = (perf_counter() - start) * 1000

    def draw(self, images, mode, note, footer, label, device):
        im = np.full((830, 1480, 3), (29, 21, 12), np.uint8)
        im[69:740, 901:1460] = (42, 31, 19)

        def put(txt, x, y, color=white, sz=0.55):
            cv.putText(
                im, txt, (x, y), cv.FONT_HERSHEY_SIMPLEX, sz, color, 1, cv.LINE_AA
            )

        put("04   /   ATTENTION", 20, 36, mint, 0.76)
        put(mode, 330, 36, gold, 0.58)
        put(
            f"{label}   /   {device.upper()}    A: return" if device else label,
            1010,
            36,
        )
        for j, name in enumerate(["XIMEA", "C270   /   WRIST"]):
            x = 20 + 440 * j
            put(name + ("   /   LIVE" if self.live else "   /   INPUT"), x, 66, muted)
            if self.cached:
                im[421:739, x : x + 424] = self.cached[j][1]
            if self.cached and not self.live:
                im[77:395, x : x + 424] = self.cached[j][0]
            else:
                im[77:395, x : x + 424] = cv.cvtColor(
                    cv.resize(images[j], (424, 318)), cv.COLOR_RGB2BGR
                )
            put("DECODER   /   MATCHED FRAME", x, 414, mint, 0.44)
        x = 924
        h = "ALL" if self.head < 0 else str(self.head)
        q = "ALL" if self.query < 0 else f"{self.query}  (+{self.query / 30:.2f}s)"
        put(f"HEAD   {h}      ACTION   {q}", x, 109, mint, 0.66)
        put("H: head    T: time    [ ]: step    0: all", x, 141, muted)
        put("TOKEN GROUP", x, 197, muted, 0.48)
        put("SHARE", 1159, 197, muted, 0.48)
        put("vs uniform", 1310, 197, muted, 0.48)
        if self.cached:
            s = self.stats
            for j, (name, n, pct) in enumerate(
                zip(
                    ["XIMEA", "WRIST", "MOTOR STATE", "PHYSICAL FK", "LATENT"],
                    [300, 300, 1, s["total"] - 602, 1],
                    s["shares"],
                )
            ):
                y = 235 + 46 * j
                col = gold if j == 2 else mint if j == 3 else white
                put(name, x, y, col)
                put(f"{pct:.3f}%", 1159, y, col)
                put(f"{pct * s['total'] / (100 * n):.2f}x" if n else "--", 1310, y, col)
            put("L: live / input     |     Map uses input", x, 722, muted, 0.49)
        if self.cached and "infer" in self.stats:
            hz = (len(self.times) - 1) / max(0.001, self.times[-1] - self.times[0])
            mem = f"{s['mb']:.0f} MiB" if s["mb"] is not None else "CPU"
            rate = f"{hz:.1f} Hz" if len(self.times) > 1 else "single"
            put(f"ACT + capture   {s['infer']:.1f} ms     /    {rate}", x, 559, mint)
            put(
                f"Map reduction   {s['reduce']:.2f} ms     /    Blend   {self.draw_ms:.1f} ms",
                x,
                596,
            )
            put("Torch allocated   " + mem, x, 633)
        elif not self.cached:
            put("Waiting for fresh inputs", x, 308, gold)
        ramp = np.tile(np.linspace(0, 255, 496, dtype="uint8"), (11, 1))
        im[458:469, x : x + 496] = cv.applyColorMap(ramp, cv.COLORMAP_INFERNO)
        put("0", x, 494, muted)
        put("1x uniform", 1120, 494, muted)
        put("2x+", 1378, 494, muted)
        put("Attention weights only   /   No ACT control", x, 687, muted, 0.51)
        put(note, 716, 765, muted, 0.47)
        put(footer, 20, 805)
        return im
