"""Display-only preview. Retain a single action chunk until the follower moves."""

import cv2 as cv
import numpy as np

from .replay_dynamics import reduced, replay


class Loop:
    def __init__(self):
        self.clear()

    def clear(self):
        self.anchor = None
        self.track = None
        self.error = None
        self.since = 0

    def update(self, q, now):
        if self.anchor is None or np.any(abs(self.anchor - q) > [1, 1, 1, 1, 1, 2]):
            self.clear()
            self.anchor = np.array(q, copy=True)
            self.since = now
        return now - self.since >= 0.25

    def begin(self, visual, chunk, now):
        if not hasattr(self, "model"):
            self.model = visual.m if visual.m.nu else reduced(visual.settings)
        poses, self.flags, _ = replay(
            self.model, np.arange(101) / 30, chunk[:1], chunk[1:]
        )
        self.track = poses
        self.start = now

    def frame(self, now):
        progress = (max(0, now - self.start) % (100 / 30 + 0.30)) * 30
        k = min(99, int(progress))
        u = min(1.0, progress - k)
        fraction = min(progress / 100, 1.0)
        return (
            (1 - u) * self.track[k] + u * self.track[k + 1],
            0.82 - 0.69 * fraction,
            fraction,
        )


def paint(im, view, rgb, pose, now, note):
    loop = view.loop
    vis = view.visual
    cam = view.camera

    def put(s, x, y, c=(202, 222, 231), size=0.57):
        cv.putText(im, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, c, 1, cv.LINE_AA)

    mint = (174, 229, 118)
    put("XIMEA    /    MuJoCo motion preview", 660, 99, mint)
    put(cam.label if cam else "No pose", 1250, 99)
    frame = cv.resize(cv.cvtColor(rgb, cv.COLOR_RGB2BGR), (788, 591))
    im[122:713, 664:1452] = frame
    put("FOLLOWER    /    encoder FK", 22, 385, mint, 0.62)
    if pose is not None:
        put("   ".join(f"{n:+.1f}" for n in pose[0][view.point]) + "   mm", 22, 423)
    put("ACT    /    MuJoCo rollout", 22, 490, (238, 189, 148), 0.62)
    status = "Hold arm still" if pose is not None else "Waiting for encoder"
    if loop.error:
        status = "Simulation unavailable - G for 3D"
    elif not cam or cam.R is None:
        status = "No alignment - G for 3D"
    elif loop.track is not None and pose is not None:
        q, alpha, f = loop.frame(now)
        layer = np.zeros_like(im)
        vis.paint(layer, view, cam, q)
        fg = layer[122:713, 664:1452]
        mixed = cv.addWeighted(frame, 1 - alpha, fg, alpha, 0)
        cv.copyTo(mixed, cv.cvtColor(fg, cv.COLOR_BGR2GRAY), im[122:713, 664:1452])
        put(f"{f * 100 / 30:.2f} / 3.33 s      Opacity {alpha:.0%}", 22, 534)
        cv.line(im, (22, 567), (580, 567), (82, 69, 55), 4)
        cv.line(im, (22, 567), (22 + int(f * 558), 567), mint, 4)
        put(f"{vis.label}    /    {sum(loop.flags)} references outside limits", 22, 615)
        status = "Simulated motion only    /    replaying"
    put(status, 22, 663, mint)
    put(note, 22, 735)
    put("G   3D view       Space   New prediction       D   FK point", 664, 748)
    put(getattr(view, "footer", "Offline preview"), 20, 805)
    return im
