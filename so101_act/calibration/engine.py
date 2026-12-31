import _thread
import json
import multiprocessing as mp
import queue
import sys
import threading
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from ..cameras import grayscale
from . import cuco, fast
from . import markers as m
from .optics import Optics

FEATURES = cuco.FEATURES
BASE = Path.cwd() / "local"
intrinsics = dict(K=m.K.tolist(), dist=m.dist.tolist())


def observe(fid, gray):
    try:
        pts = m.detect(gray)
        return dict(
            frame_id=int(fid), corners_px={str(i): q.tolist() for i, q in pts.items()}
        )
    except (cv.error, ValueError) as exc:
        return dict(frame_id=int(fid), corners_px={}, error=str(exc))


geo = {}
for i, p in sorted(cuco.D50_PENT.items()):
    if i == 7:
        continue
    p = np.array(p)
    c = p.mean(0)
    geo[i] = c / np.linalg.norm(c) * 0.019466 + (p - c) * 0.0144 / np.linalg.norm(
        p[1] - p[0]
    )


def decode(raw, offset=(0, 0)):
    gray, image = grayscale(raw)
    cache = {}

    def cached(im, q):
        key = q.tobytes()
        if key not in cache:
            cache[key] = fast.fast(im, q)
        return cache[key]

    f = cuco.detect(cached, image, geo)
    return (
        gray,
        image,
        {
            i: (np.array(v["corners_px"]) + offset).tolist()
            for i, v in f.items()
            if v["min_edge_px"] >= 10
        },
    )


def estimate(f):
    if len(f) < 2:
        return None
    P = np.vstack([geo[i] for i in f])
    u = np.vstack(list(f.values())).astype(float)
    ok, r, t = cv.solvePnP(P, u, m.K, m.dist, flags=cv.SOLVEPNP_SQPNP)
    if not ok or t[2, 0] < 0.12:
        return None
    err = m.rms(cv.projectPoints(P, r, t, m.K, m.dist)[0][:, 0] - u)
    return dict(
        corners_px=f,
        rvec_camera=r.ravel().tolist(),
        t_camera_m=t.ravel().tolist(),
        nominal_px=err,
    )


def paired_state(history, stamp, window, max_span):
    past = [r for r in history if r["t"] <= stamp]
    if not past:
        return None, False, None
    last = past[-1]
    age = stamp - last["t"]
    # Include one point at/before window boundary; require actual coverage.
    start = last["t"] - window
    earlier = [i for i, r in enumerate(past) if r["t"] <= start]
    if not earlier:
        return last, False, age
    recent = past[earlier[-1] :]
    ts = np.array([r["t"] for r in recent])
    q = np.array([[r["values"][k] for k in FEATURES] for r in recent])
    good = (
        age <= 0.12
        and len(ts) >= 8
        and np.max(np.diff(ts)) <= 0.15
        and np.max(np.ptp(q, axis=0)) <= max_span
    )
    return last, bool(good), age


def wait_until_ready(proc, ready, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ready.wait(0.1):
            if proc.is_alive():
                return
            break
        if not proc.is_alive():
            break
    raise RuntimeError(
        "Camera/viewer did not become ready; teleoperation was NOT started"
    )


def run_combined(args, remaining, viewer):
    # Original control loop; wrap reads only to copy existing encoder values.
    from lerobot.robots.so_follower import SOFollower
    from lerobot.scripts.lerobot_teleoperate import main as original_main

    try:
        from lerobot.teleoperators.so_leader import SOLeader
    except ImportError:
        from lerobot.teleoperators.so_leader.so_leader import SOLeader
    obs_fn = SOFollower.get_observation
    act_fn = SOLeader.get_action
    ctx = mp.get_context("spawn")
    telemetry = ctx.Queue(maxsize=1024)
    stop = ctx.Event()
    ready = ctx.Event()
    proc = ctx.Process(
        target=viewer, args=(args, stop, ready, telemetry), name="CucoROIViewer"
    )
    monitor_done = threading.Event()
    monitor = None
    old_argv = sys.argv[:]
    proc.start()
    try:
        wait_until_ready(proc, ready)
        if stop.is_set():
            raise RuntimeError("Viewer closed before teleoperation started")

        def monitor_viewer():
            while not monitor_done.wait(0.1):
                if stop.is_set() or not proc.is_alive():
                    if not monitor_done.is_set():
                        print(
                            "\nViewer closed/stopped. Requesting normal LeRobot shutdown.",
                            flush=True,
                        )
                        _thread.interrupt_main()
                    return

        sys.argv = [old_argv[0], *remaining]
        monitor = threading.Thread(target=monitor_viewer, daemon=True)
        print("ROI viewer ready. Starting original LeRobot teleoperation.", flush=True)
        print("Q / close viewer or Ctrl+C: stop the combined session.", flush=True)
        monitor.start()

        def record(kind, obj, values, before, after):
            try:
                if (
                    stop.is_set()
                    or not getattr(obj.config, "use_degrees", False)
                    or after - before > 0.1
                ):
                    return
                v = {k: float(values[k]) for k in FEATURES}
                if all(np.isfinite(x) for x in v.values()):
                    telemetry.put_nowait(
                        {"kind": kind, "t": (before + after) / 2, "values": v}
                    )
            except (
                queue.Full,
                KeyError,
                ValueError,
                TypeError,
                AttributeError,
                OverflowError,
            ):
                pass

        def observe(self, *a, **kw):
            before = time.perf_counter()
            v = obs_fn(self, *a, **kw)
            after = time.perf_counter()
            record("follower", self, v, before, after)
            return v

        def action(self, *a, **kw):
            before = time.perf_counter()
            v = act_fn(self, *a, **kw)
            after = time.perf_counter()
            record("leader", self, v, before, after)
            return v

        SOFollower.get_observation = observe
        SOLeader.get_action = action
        original_main()
    except KeyboardInterrupt:
        print("\nCombined session stopping.", flush=True)
    finally:
        SOFollower.get_observation = obs_fn
        SOLeader.get_action = act_fn
        monitor_done.set()
        if monitor is not None:
            monitor.join(timeout=1)
        sys.argv = old_argv
        stop.set()
        proc.join(timeout=100 if args.teleop else 6)
        if proc.is_alive():
            print(
                "Viewer did not close in time; terminating camera process.", flush=True
            )
            proc.terminate()
            proc.join(timeout=2)
        telemetry.cancel_join_thread()
        telemetry.close()
        print("Viewer closed. LeRobot session ended.", flush=True)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(path)


def fit(rows):
    settings = dict(
        geometry={str(i): dict(corners=p.tolist()) for i, p in geo.items()},
        intrinsics=intrinsics,
    )
    op = Optics(settings, rows)
    poses, D, report = op.fit(range(len(rows)))
    result = []
    for index, (row, x) in enumerate(zip(rows, poses)):
        result.append(
            dict(
                shot=index,
                fid=row["fid"],
                rvec_camera=(x[:3] / 25).tolist(),
                t_camera_mm=x[3:].tolist(),
            )
        )

    return dict(
        report=report,
        poses=result,
        corners_m={str(i): (p / 1000).tolist() for i, p in zip(op.ids, op.geometry(D))},
    )
