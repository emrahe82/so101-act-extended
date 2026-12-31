"""Fit a table layout and robot profile from a completed Fresh session."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

from .fit17 import MOTORS, robot_run
from .markers import K, dist, obj

sq = obj


def layout(z):
    out = [sq]
    for x, y, a in z.reshape(3, 3):
        out.append(Rot.from_rotvec([0.0, 0.0, a]).apply(sq) + [x, y, 0])
    return np.array(out)


def project(p, x):
    return cv.projectPoints(p.reshape(-1, 3), x[3:], x[:3], K, dist)[0].reshape(
        -1, 4, 2
    )


def pose(p, u):
    ok, r, t = cv.solvePnP(
        p.reshape(-1, 3), u.reshape(-1, 2), K, dist, flags=cv.SOLVEPNP_IPPE
    )
    if not ok:
        raise ValueError("IPPE")
    r, t = cv.solvePnPRefineLM(p.reshape(-1, 3), u.reshape(-1, 2), K, dist, r, t)
    x = np.r_[t.ravel(), r.ravel()]
    if (p @ Rot.from_rotvec(x[3:]).as_matrix().T + x[:3])[..., 2].min() <= 0:
        raise ValueError("Negative depth")
    return x


def center(x):
    return -Rot.from_rotvec(x[3:]).inv().apply(x[:3])


def rms(err):
    return float(np.mean(np.sum(err**2, axis=-1)) ** 0.5)


def fit(views):
    init = [pose(sq, u) for u in views[0]]
    t = init[0][:3]
    R = Rot.from_rotvec(init[0][3:]).as_matrix()
    z = []
    for x in init[1:]:
        m = R.T @ Rot.from_rotvec(x[3:]).as_matrix()
        z.extend([*(R.T @ (x[:3] - t))[:2], np.arctan2(m[1, 0], m[0, 0])])

    def refine(start, obs):
        def residual(y):
            p = layout(y[:9])
            return np.stack(
                [project(p, x) - u for x, u in zip(y[9:].reshape(-1, 6), obs)]
            ).ravel()

        sol = least_squares(
            residual, start, x_scale="jac", loss="soft_l1", f_scale=0.8, max_nfev=400
        )
        if not sol.success:
            raise ValueError("Table fit failed")
        return sol.x

    y = refine(np.r_[z, init[0]], views[:1])
    if len(views) > 1:
        p = layout(y[:9])
        y = refine(np.r_[y, np.concatenate([pose(p, u) for u in views[1:]])], views)
    return layout(y[:9])


def solve(U):
    ix = list(range(len(U)))
    I = [np.where(np.isfinite(u[:, 0, 0]))[0] for u in U]
    p = fit([np.nanmedian(U[ix], axis=0)])
    d = p[1:, 1] - p[1:, 0]
    init = np.c_[p[1:].mean(1)[:, :2], np.arctan2(d[:, 1], d[:, 0])].ravel()
    X = [pose(p[I[i]], U[i, I[i]]) for i in ix]
    S = lil_matrix((sum(len(I[i]) * 8 for i in ix), 9 + 6 * len(ix)), dtype=int)
    n = 0
    for j, i in enumerate(ix):
        l = 8 * len(I[i])
        S[n : n + l, :9] = 1
        S[n : n + l, 9 + j * 6 : 15 + j * 6] = 1
        n += l

    def residual(y):
        P = layout(y[:9])
        return np.concatenate(
            [
                (project(P[I[i]], x) - U[i, I[i]]).ravel()
                for i, x in zip(ix, y[9:].reshape(-1, 6))
            ]
        )

    sol = least_squares(
        residual,
        np.r_[init, np.ravel(X)],
        jac_sparsity=S.tocsr(),
        loss="soft_l1",
        f_scale=0.6,
        x_scale="jac",
        ftol=1e-7,
        max_nfev=150,
    )
    print(len(ix), sol.success, sol.nfev, sol.cost, flush=True)
    if not sol.success:
        raise ValueError("Table optimization failed")
    return layout(sol.x[:9]), sol.x[9:].reshape(-1, 6)


def build(archive, model, out):
    with zipfile.ZipFile(archive) as z:

        def read(name):
            return json.loads(z.read(name))

        cal = read("settings.json")["intrinsics"]
        if not np.allclose(K, cal["K"]) or not np.allclose(dist, cal["dist"]):
            raise ValueError("Camera intrinsics mismatch")
        candidate = read("candidate.json")
        rows = [
            read(n)
            for n in sorted(z.namelist())
            if n.startswith("shot") and n.endswith(".json")
        ]
    pairs = []
    observations = []
    for i, (s, row) in enumerate(zip(candidate["poses"], rows, strict=True)):
        if i != s["shot"] or not s["fid"] == row["fid"] == row["aruco"]["frame_id"]:
            raise ValueError("Mismatched frame IDs")
        points = row["aruco"]["corners_px"]
        if (
            len(points) < 3
            or not row.get("encoder")
            or abs(row["host_s"] - row["encoder"]["t"]) > 0.12
        ):
            continue
        observations.append(
            [points.get(str(j), np.full((4, 2), np.nan)) for j in range(4)]
        )
        pairs.append((s, row))
    U = np.asarray(observations)
    if len(U) < 12 or not np.isfinite(U).any(axis=0).all():
        raise ValueError(
            "Need 12 paired poses with 3+ markers and all IDs 0-3 represented across the session"
        )
    P, X = solve(U)
    samples = []
    for (s, row), u, x in zip(pairs, U, X):
        ids = np.isfinite(u[:, 0, 0])
        e = project(P[ids], x) - u[ids]
        if rms(e) >= 1.5 or np.linalg.norm(e, axis=2).max() >= 4:
            continue
        R = Rot.from_rotvec(x[3:]).inv()
        samples.append(
            dict(
                shot=s["shot"],
                encoder_values=row["encoder"]["values"],
                encoder_age_s=row["host_s"] - row["encoder"]["t"],
                IDs=list(row["corners_px"]),
                t_camera_m=(R.apply(s["t_camera_mm"] - x[:3]) / 1000).tolist(),
                rvec_camera=(R * Rot.from_rotvec(s["rvec_camera"]))
                .as_rotvec()
                .tolist(),
            )
        )
    print("Paired for FK:", len(samples), "of", len(rows))
    if len(samples) < 12:
        raise ValueError("Too few consistent table observations for FK")
    mapping = {
        k: dict(
            joint=k,
            feature=k + ".pos",
            scale_rad_per_unit=np.deg2rad(1.1 if k == "gripper" else 1.0),
            offset_rad=np.deg2rad(-10 if k == "gripper" else 0),
        )
        for k in MOTORS
    }
    out.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(model, out / "skeleton.xml")
    (out / "session.json").write_text(
        json.dumps(dict(joint_map=dict(robot_root="base", joints=mapping)))
    )
    (out / "samples.jsonl").write_text("\n".join(map(json.dumps, samples)))
    robot_run(out, out / "skeleton.xml")
    metrics = json.loads((out / "D50_jaw_results.json").read_text(encoding="utf8"))[
        "models"
    ]["17"]
    if not metrics["full"]["success"] or not all(
        f["success"] for f in metrics["cv_folds"]
    ):
        raise ValueError("FK fit failed to converge")
    profile = dict(
        mapping=mapping,
        fit=metrics["full"],
        intrinsics=cal,
        table_corners_mm=P.tolist(),
        corners_m=candidate["corners_m"],
        face_status=candidate["face_status"],
        cv_all=metrics["cv_all"],
    )
    (out / "calibration.json").write_text(
        json.dumps(profile, indent=2, allow_nan=False)
    )
    print("Review candidate profile in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "skeleton", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    build(a.archive, a.skeleton, a.output)
