import argparse
import multiprocessing as mp
import queue
import sys
import threading
import time
import webbrowser
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from ..cameras import capture
from .engine import (
    BASE,
    decode,
    estimate,
    geo,
    m,
    observe,
    paired_state,
    run_combined,
    save,
)
from .session import MIN_OBS, counts, export, load, missing, warning

GREEN = (175, 231, 92)
RED = (103, 100, 255)
AMBER = (76, 193, 255)
WHITE = (248, 245, 231)
GREY = (188, 164, 145)
CYAN = (245, 208, 71)


def panel(im, f, a, c, n, status, notice="", bad=False):
    canvas = np.full((700, 1160, 3), (34, 24, 16), np.uint8)
    canvas[50:650, :800] = cv.cvtColor(cv.resize(im, (800, 600)), cv.COLOR_GRAY2BGR)

    def label(x, y, s, color=WHITE, size=0.55, weight=1):
        cv.putText(
            canvas,
            str(s),
            (x, y),
            cv.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            weight,
            cv.LINE_AA,
        )

    for group, col in [(a["corners_px"], CYAN), (f, GREEN)]:
        for i, v in group.items():
            pts = (np.array(v) * 800 / 2048).astype("int32") + [0, 50]
            cv.polylines(canvas, [pts.astype("int32")], True, col, 2)
            label(*pts[0], str(i), col, 0.48, 2)
    label(16, 32, "D50   /   RAW8", CYAN, 0.64, 2)
    label(220, 32, status, GREEN if status == "READY" else AMBER, 0.61, 2)
    label(604, 32, f"ArUco {len(a['corners_px'])}/4  log", GREY)
    label(820, 34, f"{n} SAVED", WHITE, 0.85, 2)
    label(820, 71, "FACE      OBS.       FIT PLAN", GREY)
    anchor = max(geo, key=lambda i: c[i])
    for j, i in enumerate(geo):
        y = 84 + j * 39
        col, desc = (
            (RED, f"NEED +{MIN_OBS-c[i]}")
            if c[i] < MIN_OBS
            else (AMBER, "FIT  /  LOW") if c[i] < 10 else (GREEN, "FIT")
        )
        if i == anchor and c[i] >= MIN_OBS:
            desc = "REFERENCE"
        cv.rectangle(
            canvas,
            (815, y),
            (1143, y + 34),
            (61, 47, 33) if i in f else (45, 34, 24),
            -1,
        )
        if i in f:
            cv.rectangle(canvas, (815, y), (1143, y + 34), CYAN, 1)
        label(826, y + 24, "%02d" % i, col, 0.6, 2)
        label(894, y + 24, f"{c[i]}/3" if c[i] < MIN_OBS else c[i], col, 0.58)
        label(967, y + 24, desc, col, 0.51, 2)
    gaps = missing(c)
    if gaps:
        cv.rectangle(canvas, (813, 519), (1145, 602), (49, 35, 82), -1)
        label(824, 542, f"WARNING   {len(gaps)} / 11 BELOW 3", RED, 0.55, 2)
        ids = list(gaps)
        for k in range(2):
            if ids[6 * k : 6 * k + 6]:
                label(
                    824,
                    568 + k * 24,
                    "ID  " + "   ".join(f"{i:02}" for i in ids[6 * k : 6 * k + 6]),
                    WHITE,
                    0.52,
                )
    else:
        label(820, 550, "11 / 11   MINIMUM MET", GREEN, 0.65, 2)
        label(820, 582, "3-9 = limited observations", AMBER)
    label(820, 631, "Outline = visible now", CYAN)
    label(14, 682, notice or "Hold still, then press S", RED if bad else GREEN, 0.58, 2)
    label(815, 681, "S  Save       Q  Finish", WHITE, 0.63, 2)
    return canvas


def decision(teleop, still, row, rows):
    if not teleop:
        return "PREVIEW  /  camera only"
    if not still:
        return "WAIT  /  hold still or check encoder"
    if not row:
        return "WAIT  /  need 2+ Cuco faces"
    if row["nominal_px"] > 5:
        return "WAIT  /  poor Cuco fit"
    for q in rows:
        if (
            np.linalg.norm(np.subtract(row["t_camera_m"], q["t_camera_m"])) < 0.012
            and (
                Rot.from_rotvec(row["rvec_camera"])
                * Rot.from_rotvec(q["rvec_camera"]).inv()
            ).magnitude()
            < 0.10
        ):
            if set(map(int, row["corners_px"])) <= set(map(int, q["corners_px"])):
                return "WAIT  /  similar pose"
    return "READY"


def viewer(args, stop, ready, telemetry):
    stream = capture(args.serial)
    history = deque(maxlen=240)
    rows = []
    c = Counter()
    win = "D50 Studio | " + ("Teleoperation" if args.teleop else "Camera preview")
    notice = ""
    bad = False
    until = 0
    try:
        cv.namedWindow(win, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        cv.resizeWindow(win, 1160, 700)
        for fid, device_us, stamp, raw in stream:
            if stop.is_set():
                break
            while True:
                try:
                    v = telemetry.get_nowait()
                except queue.Empty:
                    break
                if v["kind"] == "follower":
                    history.append(v)
            state, still, age = paired_state(history, stamp, 0.35, 0.6)
            gray, im, f = decode(raw)
            a = observe(fid, gray)
            row = estimate(f)
            status = decision(args.teleop, still, row, rows)
            if stamp > until:
                notice = ""
                bad = False
            if not args.teleop:
                notice = "Preview only   /   Q to close"
            cv.imshow(win, panel(im, f, a, c, len(rows), status, notice, bad))
            k = cv.waitKey(10) & 255
            if k in (27, 81, 113) or cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                break
            ready.set()
            if k not in (83, 115) or not args.teleop:
                continue
            until = time.perf_counter() + 3
            bad = status != "READY"
            if bad:
                notice = "Not saved   /   " + status
                continue
            row.update(
                fid=fid,
                device_us=device_us,
                aruco=a,
                encoder=state,
                age_s=age,
                host_s=stamp,
                source_session=args.folder.name,
                source_shot=len(rows),
            )
            base = args.folder / f"shot{len(rows):04}"
            try:
                np.save(base.with_suffix(".npy"), raw)
                save(base.with_suffix(".json"), row)
            except OSError as exc:
                bad = True
                notice = "Write failed - check disk"
                print(exc)
                continue
            rows.append(row)
            c.update(f.keys())
            notice = f"Saved #{len(rows)}   /   faces {sorted(f)}"
    finally:
        stop.set()
        stream.close()
        cv.destroyAllWindows()


def new_folder(root):
    folder = root / datetime.now().strftime("DODE_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def finish(folder):
    import concurrent.futures

    c = counts(load(folder))
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        task = pool.submit(export, folder, False)
        while not task.done():
            screen = np.full((150, 760, 3), (34, 24, 16), np.uint8)
            cv.putText(
                screen,
                f"Processing {int(time.monotonic()-start)} s",
                (20, 43),
                0,
                0.8,
                WHITE,
                2,
            )
            if missing(c):
                cv.putText(
                    screen,
                    "Below 3 observations - ID " + ", ".join(map(str, missing(c))),
                    (20, 100),
                    0,
                    0.57,
                    RED,
                    2,
                )
            cv.imshow("D50 Results", screen)
            cv.waitKey(100)
        cv.destroyAllWindows()
        result = task.result()
    if sys.platform == "win32" and (missing(c) or result is None):
        import ctypes

        message = "Eksik yüzler\n" + warning(c) if missing(c) else ""
        message += "\n\n" + (
            "Eksik yüzler nominal kaldı. Diğer yüzler işlendi."
            if result
            else "Kalibrasyon sonucu üretilmedi. Raporu kontrol et."
        )
        ctypes.windll.user32.MessageBoxW(0, message, "D50 | Oturum tamamlandı", 0x30)
    print(folder / "rapor.html")
    webbrowser.open((folder / "rapor.html").as_uri())


def self_test():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        first = new_folder(Path(tmp))
        rows = []
        for j in range(3):
            rv = np.array([0.2, 0.15 * j, 0.1])
            ids = [1, 8, 12] if j < 2 else [1, 8]
            f = {
                i: cv.projectPoints(
                    geo[i], rv, np.array([0.01, 0.02, 0.55]), m.K, m.dist
                )[0][:, 0].tolist()
                for i in ids
            }
            row = estimate(f)
            row.update(fid=j, aruco=dict(frame_id=j, corners_px={}))
            save(first / f"shot{j:04}.json", row)
            rows.append(row)
        c = counts(rows)
        assert missing(c)[12] == 1 and 8 not in missing(c)
        out = export(first, False)
        assert (
            out["face_status"]["8"] == "optimized"
            and out["face_status"]["12"] == "nominal"
        )
        second = new_folder(Path(tmp))
        assert not load(second) and len(missing(counts(load(second)))) == 11
        assert len(load(first)) == 3
        assert panel(
            np.zeros((1536, 2048), np.uint8), {}, row["aruco"], Counter(), 0, "WAIT"
        ).shape == (700, 1160, 3)
        assert "ID 12 (2/3)" in (first / "rapor.html").read_text(encoding="utf8")
        print(
            "PASS: fresh session, 0/11, warning at 2, fit at 3, optional ArUco, report"
        )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("self-test", "preview", "teleop"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--serial")
    parser.add_argument("--leader", default="COM9")
    parser.add_argument("--follower", default="COM7")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.preview:
        return viewer(args, threading.Event(), threading.Event(), queue.Queue())
    args.folder = new_folder(BASE / "sessions")
    print("New session, 0 shots:", args.folder, flush=True)
    options = [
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
    run_combined(args, options, viewer)
    finish(args.folder)


if __name__ == "__main__":
    mp.freeze_support()
    main()
