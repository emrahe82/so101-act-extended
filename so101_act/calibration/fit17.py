import json
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

MOTORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def load_chain(model_path, joint_map):
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(model_path))
    jids = [
        mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joint_map["joints"][k]["joint"])
        for k in MOTORS
    ]
    if min(jids) < 0 or len(set(jids)) != 6:
        raise ValueError("Invalid joint map")
    if any(m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE for j in jids):
        raise ValueError("Expected hinge joints")
    root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, joint_map["robot_root"])
    tip = int(m.jnt_bodyid[jids[-1]])
    if mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, tip) != "moving_jaw_so101_v1":
        raise ValueError("Wrong jaw")
    if root <= 0:
        raise ValueError("Missing base")
    bodies = []
    b = tip
    while b > 0:
        bodies.append(b)
        b = int(m.body_parentid[b])
    if root not in bodies or any(int(m.jnt_bodyid[j]) not in bodies for j in jids):
        raise ValueError("Moving jaw does not include all 6 mapped joints")
    chain = []
    for b in reversed(bodies):
        js = [(k, j) for k, j in enumerate(jids) if int(m.jnt_bodyid[j]) == b]
        if len(js) != int(m.body_jntnum[b]):
            raise ValueError("Unmapped joint in chain")
        chain.append(
            dict(
                body=mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b),
                p=m.body_pos[b].copy(),
                R=Rot.from_quat(m.body_quat[b][[1, 2, 3, 0]]).as_matrix(),
                joints=[
                    (
                        k,
                        float(m.qpos0[m.jnt_qposadr[j]]),
                        m.jnt_axis[j].copy(),
                        m.jnt_pos[j].copy(),
                    )
                    for k, j in js
                ],
            )
        )
    ranges = np.array(
        [m.jnt_range[j] if m.jnt_limited[j] else [-np.inf, np.inf] for j in jids]
    )
    return mj, m, tip, jids, chain, ranges


def fk(q, chain):
    n = len(q)
    p = np.zeros((n, 3))
    R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    for b in chain:
        p += R @ b["p"] * 1000
        R = R @ b["R"]
        for k, q0, axis, anchor in b["joints"]:
            A = Rot.from_rotvec((q[:, k] - q0)[:, None] * axis).as_matrix()
            a = anchor * 1000
            p += (R @ (a - A @ a)[:, :, None])[:, :, 0]
            R = R @ A
    return p, R


def robot_run(folder, model_path):
    s = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    data = [
        json.loads(x)
        for x in (folder / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    if any(
        not r.get("encoder_values")
        or len(r["IDs"]) < 2
        or r.get("encoder_age_s") is None
        or abs(r["encoder_age_s"]) > 0.12
        for r in data
    ):
        raise ValueError("Invalid sample pairing; no silent filtering")
    if len(data) < 12:
        raise ValueError("Need at least 12 valid paired samples")
    maps = [s["joint_map"]["joints"][k] for k in MOTORS]
    raw = np.array([[r["encoder_values"][m["feature"]] for m in maps] for r in data])
    q = raw * np.array([m["scale_rad_per_unit"] for m in maps]) + np.array(
        [m["offset_rad"] for m in maps]
    )
    c = np.array([r["t_camera_m"] for r in data]) * 1000
    Q = Rot.from_rotvec([r["rvec_camera"] for r in data]).as_matrix()
    c_full = c.copy()
    Q_full = Q.copy()
    mj, m, tip, jids, chain, ranges = load_chain(model_path, s["joint_map"])
    p, R = fk(q, chain)
    d = mj.MjData(m)
    for i in np.linspace(0, len(q) - 1, min(5, len(q)), dtype=int):
        d.qpos[:] = m.qpos0
        for k, j in enumerate(jids):
            d.qpos[m.jnt_qposadr[j]] = q[i, k]
        mj.mj_forward(m, d)
        if not np.allclose(p[i], d.xpos[tip] * 1000, atol=1e-6) or not np.allclose(
            R[i], d.xmat[tip].reshape(3, 3), atol=1e-8
        ):
            raise RuntimeError("Analytical FK differs from MuJoCo")
    good = np.all((q >= ranges[:, 0] - 1e-6) & (q <= ranges[:, 1] + 1e-6), axis=1)
    print("Reference:", chain[-1]["body"], "| FK cross-check OK")
    print(
        "Samples:",
        len(q),
        "in-range:",
        int(good.sum()),
        "out-of-range:",
        np.where(~good)[0].tolist(),
    )
    print("Mapped ranges deg:", np.rad2deg(np.ptp(q, axis=0)))
    # Fixed reference is independent of the observed data and changes only the mount gauge.
    q_grip_reference = float(maps[5]["offset_rad"])

    def init(ii):
        i, j = np.array(list(combinations(ii, 2))).T
        vb = Rot.from_matrix(R[i].transpose(0, 2, 1) @ R[j]).as_rotvec()
        va = Rot.from_matrix(Q[i].transpose(0, 2, 1) @ Q[j]).as_rotvec()
        mask = (
            (np.linalg.norm(vb, axis=1) < 2.9)
            & (np.linalg.norm(va, axis=1) < 2.9)
            & (np.linalg.norm(vb, axis=1) > 0.03)
        )
        if mask.sum() < 3:
            raise ValueError("Not enough relative rotations")
        Y = Rot.align_vectors(vb[mask], va[mask])[0].as_matrix()
        X = Rot.from_matrix(Q[ii] @ Y.T @ R[ii].transpose(0, 2, 1)).mean().as_matrix()
        M = np.concatenate(
            [np.broadcast_to(np.eye(3), (len(ii), 3, 3)), X @ R[ii]], axis=2
        ).reshape(-1, 6)
        tx, ty = np.linalg.lstsq(M, (c[ii] - p[ii] @ X.T).ravel(), rcond=None)[
            0
        ].reshape(2, 3)
        return np.r_[
            tx, Rot.from_matrix(X).as_rotvec(), ty, Rot.from_matrix(Y).as_rotvec()
        ]

    def predict(x, ii):
        X = Rot.from_rotvec(x[3:6]).as_matrix()
        Y = Rot.from_rotvec(x[9:12]).as_matrix()
        delta = np.zeros(6)
        delta[1:5] = x[12:16] if len(x) > 12 else 0
        qq = q[ii] + delta
        if len(x) == 17:
            qq[:, 5] = q[ii, 5] + (x[16] - 1) * (q[ii, 5] - q_grip_reference)
        pp, RR = fk(qq, chain)
        return (pp + RR @ x[6:9]) @ X.T + x[:3], X @ RR @ Y

    def errors(x, ii):
        pp, RR = predict(x, ii)
        return pp - c[ii], Rot.from_matrix(RR.transpose(0, 2, 1) @ Q[ii]).as_rotvec()

    def residual(x, ii):
        ep, er = errors(x, ii)
        return np.c_[ep, 75 * er].ravel()

    def fit(ii, n):
        x0 = init(ii)
        lo = np.full(12, -np.inf)
        hi = -lo
        if n >= 16:
            x0 = np.r_[x0, np.zeros(4)]
            lo = np.r_[lo, np.deg2rad(np.full(4, -25))]
            hi = np.r_[hi, -lo[-4:]]
        if n == 17:
            x0 = np.r_[x0, 1.0]
            lo = np.r_[lo, 0.5]
            hi = np.r_[hi, 1.5]
        return least_squares(
            residual,
            x0,
            args=(ii,),
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=5,
            x_scale="jac",
            max_nfev=500,
        )

    def stats(ep, er):
        if not len(ep):
            return None
        return dict(
            n=len(ep),
            position_rms_mm=float(np.sqrt(np.mean(np.sum(ep**2, axis=1)))),
            rotation_rms_deg=float(np.rad2deg(np.sqrt(np.mean(np.sum(er**2, axis=1))))),
        )

    def metrics(x, ii):
        return stats(*errors(x, ii))

    def pack(sol):
        x = sol.x
        X = Rot.from_rotvec(x[3:6]).as_matrix()
        delta = np.zeros(6)
        delta[1:5] = x[12:16] if len(x) > 12 else 0
        # Numerical observability, using 75 mm-equivalent scaling for angle params.
        scale = np.ones(len(x))
        scale[3:6] = scale[9:12] = 1 / 75
        scale[12:16] = 1 / 75
        if len(x) == 17:
            scale[16] = 1 / 75
        sing = np.linalg.svd(sol.jac * scale, compute_uv=False)
        return dict(
            gripper_gain=float(x[16]) if len(x) == 17 else 1.0,
            gripper_deg_per_unit=float(
                np.rad2deg(maps[5]["scale_rad_per_unit"])
                * (x[16] if len(x) == 17 else 1.0)
            ),
            success=bool(sol.success),
            base_to_table_rvec=x[3:6].tolist(),
            base_to_table_translation_m=(x[:3] / 1000).tolist(),
            table_origin_in_base_m=(-X.T @ x[:3] / 1000).tolist(),
            mount_translation_m=(x[6:9] / 1000).tolist(),
            mount_rvec=x[9:12].tolist(),
            offset_deg=dict(zip(MOTORS, np.rad2deg(delta).tolist())),
            scaled_jacobian_singular_values=sing.tolist(),
            condition=float(sing[0] / max(sing[-1], 1e-15)),
        )

    allidx = np.arange(len(q))
    results = dict(
        reference_body=chain[-1]["body"],
        model=str(model_path),
        sample_count=len(q),
        range_ok=good.tolist(),
        mapped_joint_span_deg=dict(zip(MOTORS, np.rad2deg(np.ptp(q, axis=0)).tolist())),
        note="D50 geometry and table held fixed across folds. Only FK is cross-validated. Camera fields in samples carry table-frame measurements; not independent metric ground truth. q1 and q6 zero offsets gauge-fixed; no link length changes; 17p gripper gain is exploratory and independently fitted per CV fold; extrapolated model range observations are exploratory; no independent physical ground truth",
        models={},
    )
    for n in (17,):
        sol = fit(allidx, n)
        x = sol.x
        res = dict(
            full=pack(sol),
            train_all=metrics(x, allidx),
            train_in_range=metrics(x, allidx[good]),
            train_out_of_range=metrics(x, allidx[~good]),
            cv_folds=[],
        )
        ep = np.full((len(q), 3), np.nan)
        er = ep.copy()
        for fold, hold in enumerate(np.array_split(allidx, 4)):
            tr = np.setdiff1d(allidx, hold)
            f = fit(tr, n)
            ep[hold], er[hold] = errors(f.x, hold)
            res["cv_folds"].append(
                dict(
                    hold=hold.tolist(),
                    metrics=stats(ep[hold], er[hold]),
                    offset_deg=pack(f)["offset_deg"],
                    gripper_gain=pack(f)["gripper_gain"],
                    success=bool(f.success),
                )
            )
        c = c_full
        Q = Q_full
        res["per_sample"] = [
            dict(
                index=int(i),
                train_mm=float(np.linalg.norm(e1)),
                train_deg=float(np.rad2deg(np.linalg.norm(e2))),
                cv_mm=float(np.linalg.norm(ep[i])),
                cv_deg=float(np.rad2deg(np.linalg.norm(er[i]))),
                gripper_native=float(raw[i, 5]),
            )
            for i, (e1, e2) in enumerate(zip(*errors(x, allidx)))
        ]
        res["cv_all"] = stats(ep, er)
        res["cv_in_range"] = stats(ep[good], er[good])
        res["cv_out_of_range"] = stats(ep[~good], er[~good])
        if good.sum() >= 12:
            fi = fit(allidx[good], n)
            res["in_range_only"] = dict(
                fit=pack(fi),
                train=metrics(fi.x, allidx[good]),
                extrapolation=metrics(fi.x, allidx[~good]),
            )
        results["models"][str(n)] = res
        print(
            f"\n{n} parameters",
            json.dumps(
                {
                    k: res[k]
                    for k in ("train_all", "train_in_range", "cv_all", "cv_in_range")
                },
                indent=2,
            ),
            flush=True,
        )
        print(
            "Offsets deg",
            res["full"]["offset_deg"],
            "condition",
            res["full"]["condition"],
            flush=True,
        )
        print(
            "Gripper deg/unit",
            res["full"]["gripper_deg_per_unit"],
            "CV gains",
            [round(f["gripper_gain"], 4) for f in res["cv_folds"]],
            flush=True,
        )
    dest = folder / "D50_jaw_results.json"
    dest.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print("Results:", dest)
