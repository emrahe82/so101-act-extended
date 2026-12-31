MIN_OBS = 3
"""Offline optical calibration of D50 Cuco, no motor/camera access.
Requires numpy, scipy; optional robot fit requires existing MuJoCo model.
Coordinates in mm internally. Each observed face has a regularized rigid
correction about its own centre. Marker size is held fixed; face 4 (or
most observed face) fixes the object frame. No robot data used by BA.
"""
from collections import Counter

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot


def rms(e):
    return float(np.sqrt(np.mean(np.sum(np.asarray(e) ** 2, axis=-1))))


class Optics:
    def __init__(self, s, rows):
        self.s = s
        self.rows = rows
        self.ids = sorted(int(i) for i in s["geometry"])
        self.points = (
            np.array([s["geometry"][str(i)]["corners"] for i in self.ids]) * 1000
        )
        self.centres = self.points.mean(axis=1)
        self.K = np.array(s["intrinsics"]["K"])
        self.dist = np.array(s["intrinsics"]["dist"]).ravel()
        if len(self.dist) != 5:
            raise ValueError("Expected five calibrated distortion coefficients")
        self.obs = [
            (j, self.ids.index(int(i)), np.array(v))
            for j, r in enumerate(rows)
            for i, v in r["corners_px"].items()
        ]
        self.p0 = np.array(
            [
                np.r_[
                    r["rvec_camera"] * np.array([25.0, 25.0, 25.0]),
                    np.array(r["t_camera_m"]) * 1000,
                ]
                for r in rows
            ]
        )

    def project(self, P, r, t):
        xyz = Rot.from_rotvec(r / 25).apply(P) + t
        x, y = (xyz[:, :2] / xyz[:, 2, None]).T
        k1, k2, p1, p2, k3 = self.dist
        rr = x * x + y * y
        d = 1 + k1 * rr + k2 * rr**2 + k3 * rr**3
        return np.c_[
            self.K[0, 0] * (x * d + 2 * p1 * x * y + p2 * (rr + 2 * x * x))
            + self.K[0, 2],
            self.K[1, 1] * (y * d + p1 * (rr + 2 * y * y) + 2 * p2 * x * y)
            + self.K[1, 2],
        ]

    def geometry(self, D):
        return (
            np.einsum(
                "fij,fkj->fki",
                Rot.from_rotvec(D[:, 3:] / 25).as_matrix(),
                self.points - self.centres[:, None],
            )
            + self.centres[:, None]
            + D[:, None, :3]
        )

    def batch_errors(self, P, ps, jj, ff, uv):
        xyz = (
            np.einsum(
                "nij,nkj->nki", Rot.from_rotvec(ps[jj, :3] / 25).as_matrix(), P[ff]
            )
            + ps[jj, 3:][:, None]
        )
        x = xyz[:, :, 0] / xyz[:, :, 2]
        y = xyz[:, :, 1] / xyz[:, :, 2]
        k1, k2, p1, p2, k3 = self.dist
        rr = x * x + y * y
        d = 1 + k1 * rr + k2 * rr**2 + k3 * rr**3
        return (
            np.stack(
                (
                    self.K[0, 0] * (x * d + 2 * p1 * x * y + p2 * (rr + 2 * x * x))
                    + self.K[0, 2],
                    self.K[1, 1] * (y * d + p1 * (rr + 2 * y * y) + 2 * p2 * x * y)
                    + self.K[1, 2],
                ),
                axis=-1,
            )
            - uv
        )

    def fit(self, indices, anchor=None):
        ix = np.asarray(indices)
        lookup = {j: k for k, j in enumerate(ix)}
        ob = [(lookup[j], f, uv) for j, f, uv in self.obs if j in lookup]
        jj, ff, uv = (
            np.array([z[0] for z in ob]),
            np.array([z[1] for z in ob]),
            np.array([z[2] for z in ob]),
        )
        counts = Counter(ff)
        anchor = max(sorted(counts), key=counts.get) if anchor is None else anchor
        free = [f for f in counts if f != anchor and counts[f] >= MIN_OBS]
        n = len(ix)
        m = len(free)
        flookup = {f: k for k, f in enumerate(free)}
        # weakly observed faces have stronger shrinkage, and unobserved/rare faces stay nominal.
        prior = (
            np.array([max(1, np.sqrt(12 / counts[f])) for f in free])[:, None]
            if free
            else np.empty((0, 1))
        )
        sigma = np.array([1.5] * 3 + [25 * np.deg2rad(5)] * 3)

        def unpack(x):
            D = np.zeros((len(self.ids), 6))
            D[free] = x[6 * n :].reshape(-1, 6)
            return x[: 6 * n].reshape(n, 6), D

        def residual(x):
            p, D = unpack(x)
            e = self.batch_errors(self.geometry(D), p, jj, ff, uv)
            return np.r_[e.ravel(), (D[free] / sigma * prior * 1.5).ravel()]

        S = lil_matrix((len(ob) * 10 + 6 * m, 6 * (n + m)), dtype=int)
        for a, (j, f) in enumerate(zip(jj, ff)):
            S[a * 10 : (a + 1) * 10, j * 6 : (j + 1) * 6] = 1
            if f in flookup:
                k = 6 * (n + flookup[f])
                S[a * 10 : (a + 1) * 10, k : k + 6] = 1
        for k in range(m):
            S[
                len(ob) * 10 + 6 * k : len(ob) * 10 + 6 * k + 6,
                6 * (n + k) : 6 * (n + k + 1),
            ] = 1
        x0 = np.r_[self.p0[ix].ravel(), np.zeros(m * 6)]
        b = np.r_[
            np.full(n * 6, np.inf), np.tile([4] * 3 + [25 * np.deg2rad(15)] * 3, m)
        ]
        lo = -b
        hi = b
        # Prevent nonphysical negative depth for initialized object centre.
        lo[5 : 6 * n : 6] = 100.0
        sol = least_squares(
            residual,
            x0,
            jac_sparsity=S.tocsr(),
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=2.5,
            x_scale="jac",
            max_nfev=500,
            ftol=1e-8,
        )
        p, D = unpack(sol.x)
        return (
            p,
            D,
            {
                "success": bool(sol.success),
                "nfev": sol.nfev,
                "anchor_id": self.ids[anchor],
                "free_ids": [self.ids[f] for f in free],
                "train_px": rms(self.batch_errors(self.geometry(D), p, jj, ff, uv)),
            },
        )
