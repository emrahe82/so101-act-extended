"""Optional SO-101 FK check. All transforms map local metres into parent metres."""

import argparse
import json
import queue
import threading
from collections import deque
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .calibration.engine import decode, paired_state, run_combined, save
from .calibration.markers import detect
from .cameras import capture
from .kinematics import RobotFK


def transform(r, t):
    a = np.eye(4)
    a[:3, :3] = (
        Rotation.from_rotvec(np.asarray(r)).as_matrix() if np.shape(r) == (3,) else r
    )
    a[:3, 3] = t
    return a


def difference(predicted, observed):
    delta = (predicted[:3, 3] - observed[:3, 3]) * 1000
    deg = np.degrees(
        Rotation.from_matrix(predicted[:3, :3].T @ observed[:3, :3]).magnitude()
    )
    return dict(
        delta_camera_mm=delta.tolist(), mm=float(np.linalg.norm(delta)), deg=float(deg)
    )


class Validation:
    def __init__(self, path):
        self.fk = RobotFK(path)
        c = json.loads((Path(path) / "calibration.json").read_text(encoding="utf8"))
        if "K" in c:
            K, D, table, faces = c["K"], c["D"], c["table"], c["corners"]
        else:
            K, D, table, faces = (
                c["intrinsics"]["K"],
                c["intrinsics"]["dist"],
                c["table_corners_mm"],
                c["corners_m"],
            )
        self.K = np.asarray(K, float)
        self.D = np.asarray(D, float)
        self.table = np.asarray(table, float) / 1000
        self.faces = {int(i): np.asarray(p, float) for i, p in faces.items()}
        f = c["fit"]
        self.base = transform(f["base_to_table_rvec"], f["base_to_table_translation_m"])
        self.mount = transform(f["mount_rvec"], f["mount_translation_m"])

    def predict(self, state, camera):
        t, r = self.fk.poses(state)["moving_jaw_so101_v1"]
        return camera @ self.base @ transform(r, t) @ self.mount

    def project(self, pose, points):
        return cv.projectPoints(
            np.asarray(points, float).reshape(-1, 3),
            cv.Rodrigues(pose[:3, :3])[0],
            pose[:3, 3],
            self.K,
            self.D,
        )[0][:, 0]

    def solve(self, obs, table=False):
        ids = sorted(set(obs) & (set(range(4)) if table else set(self.faces)))
        if len(ids) < (3 if table else 2):
            return None
        groups = np.array([self.table[i] if table else self.faces[i] for i in ids])
        obj = groups.reshape(-1, 3)
        uv = np.array([obs[i] for i in ids], float)
        target = uv.reshape(-1, 2)
        if not np.isfinite(target).all():
            return None
        try:
            ok, r, t = cv.solvePnP(
                obj,
                target,
                self.K,
                self.D,
                flags=cv.SOLVEPNP_IPPE if table else cv.SOLVEPNP_SQPNP,
            )
            if not ok:
                return None
            if table:
                r, t = cv.solvePnPRefineLM(obj, target, self.K, self.D, r, t)
            else:
                edges = np.linalg.norm(uv - np.roll(uv, 1, axis=1), axis=2).min(axis=1)
                if edges.min() < 8:
                    return None
                weights = np.repeat(edges / edges.max(), 5)[:, None]

                def residual(z):
                    px = cv.projectPoints(obj, z[:3], z[3:], self.K, self.D)[0][:, 0]
                    return ((px - target) * weights).ravel()

                result = least_squares(
                    residual, np.r_[r.ravel(), t.ravel()], method="lm", max_nfev=100
                )
                if not result.success:
                    return None
                r, t = result.x[:3], result.x[3:]
            pose = transform(r.ravel(), t.ravel())
            xyz = groups @ pose[:3, :3].T + pose[:3, 3]
            if not np.isfinite(xyz).all() or xyz[:, :, 2].min() <= 0:
                return None
            if not table:
                normals = -np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 1])
                if np.any((normals * xyz.mean(1)).sum(1) >= 0):
                    return None
            err = np.linalg.norm(self.project(pose, obj) - target, axis=1)
            rms = float(np.sqrt(np.mean(err**2)))
            if (
                not np.isfinite(rms)
                or (table and (rms >= 1.5 or err.max() >= 4))
                or (not table and rms > 5)
            ):
                return None
            return pose, rms
        except (ValueError, cv.error):
            return None

    def roi(self, pred):
        if pred[2, 3] <= 0:
            return None
        x, y = self.project(pred, np.zeros((1, 3)))[0]
        if not (0 <= x < 2048 and 0 <= y < 1536):
            return None
        return tuple(
            int(a) for a in np.clip((np.array([x, y]) - 192) // 2 * 2, 0, [1664, 1152])
        )


def summary(rows):
    data = [r for r in rows if "mm" in r]
    result = dict(
        frames=len(rows),
        valid=len(data),
        valid_fraction=len(data) / len(rows) if rows else None,
    )
    if data:
        for unit in ["mm", "deg"]:
            a = np.array([r[unit] for r in data])
            result[unit] = dict(
                rms=float(np.mean(a**2) ** 0.5),
                median=float(np.median(a)),
                p95=float(np.percentile(a, 95)),
                maximum=float(a.max()),
            )
    return result


def replay(path):
    v = Validation(path)
    rows = []
    complete = 0
    for item in json.loads((path / "validation.json").read_text()):
        x = item["x"]
        cam = transform(x["rvec_table_to_camera"], np.array(x["translation_mm"]) / 1000)
        pred = v.predict(x["encoder"]["values"], cam)
        origin = v.roi(pred)
        obs = {int(k): q for k, q in item["q"].items()}
        if origin is not None:
            uv = np.vstack(list(obs.values())) - origin
            complete += int(np.all((uv >= 0) & (uv <= 383)))
        result = v.solve(obs)
        rows.append(difference(pred, result[0]) if result else {})
    with np.load(path / "check_roi.npz") as sample:
        faces = decode(sample["patch"], sample["xy"])[2]
        if not v.solve(faces):
            raise ValueError("RAW8 ROI decode failed")
    print("Complete ROI", complete, "/", len(rows), "RAW8 IDs", sorted(faces))
    print(json.dumps(summary(rows), indent=2))
    if not rows or not all(rows):
        raise ValueError("Incomplete optical replay")


CYAN = (255, 220, 40)
GOLD = (50, 210, 255)
MINT = (161, 227, 93)
WHITE = (237, 235, 223)
WIN = "SO-101  /  02  FK Validation"


def align(v, buffer, obs):
    if v.solve(obs, True) is None:
        buffer.clear()
        return None
    buffer.append(obs)
    if len(buffer) < 10:
        return None
    common = set.intersection(*(set(o) for o in buffer))
    if len(common) < 3:
        return None
    med = {k: np.median([o[k] for o in buffer], axis=0) for k in common}
    if (
        max(np.linalg.norm(o[k] - med[k], axis=1).max() for o in buffer for k in common)
        > 3
    ):
        return None
    return v.solve(med, True)


def measure(v, cam, history, t, raw):
    state, still, age = paired_state(history, t, 0.35, 0.6)
    row = dict(status="Waiting for encoder", age_s=age, still=still)
    if not state or age > 0.12:
        return row, None, None, None
    pred = v.predict(state["values"], cam)
    origin = v.roi(pred)
    if origin is None:
        row.update(status="Outside image")
        return row, None, None, None
    x, y = origin
    _, patch, obs = decode(raw[y : y + 384, x : x + 384], origin)
    crop = cv.cvtColor(patch, cv.COLOR_GRAY2BGR)
    result = v.solve(obs)
    row.update(ids=sorted(obs), status="No reliable Cuco pose", encoder=state["values"])
    for i, q in obs.items():
        cv.polylines(
            crop,
            [np.rint(np.array(q) - origin).astype("int32")],
            True,
            CYAN,
            2,
            cv.LINE_AA,
        )
        projected = v.project(pred, v.faces[i]) - origin
        cv.polylines(
            crop, [np.rint(projected).astype("int32")], True, GOLD, 2, cv.LINE_AA
        )
    if result:
        pose, rms = result
        row.update(
            status="Still" if still else "Moving", rms_px=rms, **difference(pred, pose)
        )
        for a, color in [(pose, CYAN), (pred, GOLD)]:
            center = v.project(a, np.zeros((1, 3)))[0] - origin
            cv.drawMarker(
                crop, tuple(np.rint(center).astype(int)), color, cv.MARKER_CROSS, 19, 2
            )
    return row, crop, origin, obs


def panel(raw, markers, progress, locked, row, crop, origin, stats, note, teleop):
    canvas = np.full((748, 1248, 3), (31, 24, 15), np.uint8)

    def text(x, y, s, color=WHITE, size=0.59):
        cv.putText(
            canvas, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA
        )

    text(20, 36, "02   /   FK VALIDATION", CYAN, 0.78)
    text(414, 35, "TELEOP" if teleop else "CAMERA ONLY", GOLD)
    text(837, 35, "D50    /    384 x 384 RAW8", MINT)
    gray = cv.cvtColor(raw, cv.COLOR_BayerBGGR2GRAY)
    canvas[56:656, :800] = cv.cvtColor(cv.resize(gray, (800, 600)), cv.COLOR_GRAY2BGR)
    for k, q in markers.items():
        pts = np.rint(q * 800 / 2048 + [0, 56]).astype("int32")
        cv.polylines(canvas, [pts], True, CYAN, 2)
        text(*pts[0], str(k), CYAN)
    if origin is not None:
        x, y = np.rint(np.array(origin) * 800 / 2048 + [0, 56]).astype(int)
        cv.rectangle(canvas, (x, y), (x + 150, y + 150), MINT, 2)
        canvas[56:440, 836:1220] = crop
    else:
        text(836, 125, "TABLE ALIGNMENT", CYAN, 0.75)
        text(836, 173, "Keep 3 or 4 markers visible")
        text(836, 210, "Hold camera still")
        text(836, 264, f"Stable views   {progress} / 10", MINT)
        if locked:
            text(836, 315, f"Locked   {locked[1]:.3f} px RMS", MINT)
    text(836, 477, "Cuco", CYAN)
    text(952, 477, "MuJoCo FK", GOLD)
    text(836, 514, row["status"])
    if "mm" in row:
        text(836, 556, f"{row['mm']:.1f} mm    {row['deg']:.2f} deg", MINT, 0.81)
        text(
            836,
            594,
            "XYZ mm  " + "  ".join(f"{a:+.1f}" for a in row["delta_camera_mm"]),
        )
        text(836, 630, f"IDs {row['ids']}    {row['rms_px']:.2f} px")
    text(20, 690, note, GOLD)
    text(835, 690, f"Valid {stats['valid']} / {stats['frames']}")
    text(
        20,
        727,
        (
            "S   Mark still pose       Q   End teleoperation and review"
            if teleop
            else "Q   Close camera check"
        ),
        CYAN,
    )
    return canvas


def viewer(args, stop, ready, telemetry):
    v = Validation(args.settings)
    history = deque(maxlen=240)
    buffer = deque(maxlen=10)
    locked = None
    rows = []
    samples = []
    note = "Acquiring ArUco reference"
    out = args.output
    valid = 0
    try:
        cv.namedWindow(WIN, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        cv.resizeWindow(WIN, 1248, 748)
        with closing(capture(args.serial)) as stream:
            for fid, us, t, raw in stream:
                if stop.is_set():
                    break
                markers = {}
                crop = origin = None
                row = dict(status="Aligning")
                if locked is None or not args.teleop:
                    markers = detect(cv.cvtColor(raw, cv.COLOR_BayerBGGR2GRAY))
                if locked is None:
                    locked = align(v, buffer, markers)
                    note = f"ArUco {len(markers)}/4   |   Need 3 consistent IDs in 10 consecutive frames"
                    if locked:
                        save(
                            out / "alignment.json",
                            dict(
                                table_to_camera_m=locked[0].tolist(),
                                rms_px=locked[1],
                                fid=fid,
                            ),
                        )
                        note = f"Camera locked   {locked[1]:.3f} px RMS   |   This session only"

                if locked:
                    row["status"] = "Alignment complete"
                    if args.teleop:
                        while True:
                            try:
                                q = telemetry.get_nowait()
                            except queue.Empty:
                                break
                            if q["kind"] == "follower":
                                history.append(q)
                        row, crop, origin, _ = measure(v, locked[0], history, t, raw)
                        if history:
                            row.update(fid=fid, device_us=us, host_s=t)
                            rows.append(row)
                            valid += int("mm" in row)
                canvas = panel(
                    raw,
                    markers,
                    len(buffer),
                    locked,
                    row,
                    crop,
                    origin,
                    dict(valid=valid, frames=len(rows)),
                    note,
                    args.teleop,
                )
                cv.imshow(WIN, canvas)
                k = cv.waitKey(1) & 255
                if (
                    k in (27, 81, 113)
                    or cv.getWindowProperty(WIN, cv.WND_PROP_VISIBLE) < 1
                ):
                    break
                if args.teleop and locked and not ready.is_set():
                    ready.set()
                if args.teleop and k in (83, 115):
                    if "mm" in row and row["still"]:
                        samples.append(row)
                        note = f"Marked {len(samples)}   |   {row['mm']:.1f} mm   {row['deg']:.2f} deg"
                    else:
                        note = "Not saved   |   Hold still with at least two readable Cuco faces"
    finally:
        stop.set()
        cv.destroyAllWindows()
        if rows:
            save(
                out / "report.json",
                dict(
                    all_frames=summary(rows),
                    still_frames=summary([r for r in rows if r["still"]]),
                    marked=summary(samples),
                    poses=samples,
                ),
            )
            with (out / "frames.jsonl").open("w", encoding="utf8") as log:
                for r in rows:
                    log.write(json.dumps(r, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ["replay", "align", "teleop"]:
        modes.add_argument("--" + name, action="store_true")
    parser.add_argument("--settings", type=Path, default=Path("local/d50_one"))
    parser.add_argument("--leader", default="COM9")
    parser.add_argument("--follower", default="COM7")
    parser.add_argument("--serial")
    from uuid import UUID

    parser.add_argument("--session-id", type=UUID, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.replay:
        return replay(args.settings)
    args.output = Path("local/validation") / (
        args.session_id.hex
        if args.session_id
        else datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    args.output.mkdir(parents=True)
    print("Session:", args.output, flush=True)
    if args.align:
        viewer(args, threading.Event(), threading.Event(), queue.Queue())
        if not (args.output / "alignment.json").exists():
            print("Closed without alignment")
        return
    if args.leader == args.follower:
        parser.error("Leader and follower ports must differ")
    opts = [
        "--robot.type=so101_follower",
        "--robot.port=" + args.follower,
        "--robot.id=follower_arm_gray",
        "--robot.use_degrees=true",
        "--teleop.type=so101_leader",
        "--teleop.port=" + args.leader,
        "--teleop.id=leader_arm_red",
        "--teleop.use_degrees=true",
        "--display_data=false",
        "--fps=60",
    ]
    print("Physical teleoperation starts once alignment locks.", flush=True)
    run_combined(args, opts, viewer)
    report = args.output / "report.json"
    if not report.exists():
        raise RuntimeError("No validation report produced")
    data = json.loads(report.read_text())
    print(json.dumps({k: v for k, v in data.items() if k != "poses"}, indent=2))
    if data["marked"]["valid"]:
        choice = (
            input(
                "Review marked poses: [A]ccept / [R]epeat / [C]heck calibration / Enter to skip: "
            )
            .strip()
            .lower()
        )
        save(
            args.output / "decision.json",
            dict(
                decision={"a": "accept", "r": "repeat", "c": "check calibration"}.get(
                    choice, "skip"
                )
            ),
        )
    else:
        print("No still poses marked. No decision recorded.")


if __name__ == "__main__":
    main()
