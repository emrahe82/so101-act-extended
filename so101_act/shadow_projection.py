"""View-only XIMEA perspective. All 3D inputs are in base-frame mm."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .calibration.markers import det, detect


class Perspective:
    def __init__(self, settings):
        settings = Path(settings)
        c = json.loads((settings / "calibration.json").read_text(encoding="utf8"))
        lens = c.get("intrinsics", c)
        self.K = np.array(lens["K"], float)
        self.dist = np.array(lens.get("D", lens.get("dist")), float)
        self.table = np.asarray(c.get("table", c.get("table_corners_mm")), float)
        fit = c["fit"]
        self.base = cv.Rodrigues(np.array(fit["base_to_table_rvec"], float))[0]
        self.offset = (
            np.array(fit["base_to_table_translation_m"], float).reshape(3) * 1000
        )
        self.label = "Orbit"
        self.R = None
        self.pending = []
        old = settings / "validation.json"
        if old.exists():
            try:
                x = json.loads(old.read_text(encoding="utf8"))[0]["x"]
                self.set_pose(
                    x["rvec_table_to_camera"], x["translation_mm"], "XIMEA ref"
                )
            except (KeyError, ValueError, IndexError, cv.error):
                pass

    def set_pose(self, r, t, label):
        R = cv.Rodrigues(np.array(r, float).reshape(3))[0]
        self.R = R @ self.base
        self.t = R @ self.offset + np.array(t).reshape(3)
        self.label = label

    def acquire(self, image, offline=False):
        if offline:
            corners, ids, _ = det.detectMarkers(cv.cvtColor(image, cv.COLOR_RGB2GRAY))
            if ids is None:
                return
            obs = {
                int(i): (q.reshape(4, 2).astype(float) + 0.5) * 3.2 - 0.5
                for i, q in zip(ids.ravel(), corners, strict=True)
                if 0 <= i < 4
            }
        else:
            obs = detect(cv.cvtColor(image, cv.COLOR_BayerBGGR2GRAY))
        if len(obs) < 3:
            self.pending.clear()
            return
        self.pending.append(obs)
        self.pending = self.pending[-5:]
        if not offline and len(self.pending) < 5:
            return
        ids = sorted(set.intersection(*(set(row) for row in self.pending)))
        if len(ids) < 3:
            return
        uv = np.array([np.vstack([row[i] for i in ids]) for row in self.pending])
        median = np.median(uv, axis=0)
        if np.linalg.norm(uv - median, axis=-1).max() > 4:
            return
        xyz = self.table[ids].reshape(-1, 3)
        ok, r, t = cv.solvePnP(xyz, median, self.K, self.dist)
        if not ok or t[2, 0] <= 0:
            return
        err = cv.projectPoints(xyz, r, t, self.K, self.dist)[0].reshape(-1, 2) - median
        if np.sqrt(np.mean(np.sum(err**2, axis=1))) < (7 if offline else 3):
            self.set_pose(r, t, "XIMEA replay" if offline else "XIMEA live")

    def project(self, v, zoom):
        v = np.asarray(v, float)
        p = v.reshape(-1, 3) @ self.R.T + self.t
        p[:, 2] = np.maximum(p[:, 2], 50)
        uv = cv.projectPoints(p, np.zeros(3), np.zeros(3), self.K, self.dist)[
            0
        ].reshape(v.shape[:-1] + (2,))
        screen = [1058, 418] + (uv - [1024, 768]) * (788 / 2048) * zoom
        return np.clip(np.rint(screen), -20000, 20000).astype(np.int32)
