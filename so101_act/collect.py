"""Local SO-101 demonstrations. Optional --validate starts physical teleoperation before the recording preview."""

import argparse
import inspect
import json
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter as clock
from uuid import uuid4

import cv2 as cv
import numpy as np

from . import cameras
from .controls import listener
from .dataset import inspect_dataset

TASK = "Pick up the object and place it in the target area."
KEYS = ["observation.images.wrist", "observation.images.environment"]
MOTORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
FEATURES = tuple(n + ".pos" for n in MOTORS)


class Scene(threading.Thread):
    def __init__(self, serial):
        super().__init__(daemon=True)
        self.serial = serial
        self.stop = threading.Event()
        self.latest = self.error = None
        self.rate = None

    def run(self):
        try:
            with closing(cameras.capture(self.serial)) as stream:
                stamps = []
                for fid, us, t, raw in stream:
                    if self.stop.is_set():
                        break
                    if self.rate is None:
                        stamps.append((fid, us))
                        if len(stamps) < 32:
                            continue
                        self.rate = cameras.device_rate(stamps)
                        if not 40 <= self.rate["device_fps"] <= 50:
                            raise RuntimeError("Scene FPS outside 40-50 after tuning")
                        print("Scene after tuning:", self.rate, flush=True)
                    self.latest = fid, us, t, raw
        except Exception as exc:
            self.error = exc


@contextmanager
def streams(args):
    x = Scene(args.serial)
    w = cameras.Wrist(args.wrist)
    w.start()
    try:
        end = clock() + 10
        while w.latest is None and not w.error and clock() < end:
            time.sleep(0.02)
        w.check()
        x.start()
        end = clock() + 40
        while x.latest is None:
            if x.error:
                raise x.error
            w.check()
            if clock() > end:
                raise TimeoutError("XIMEA startup")
            time.sleep(0.02)
        yield x, w
    finally:
        x.stop.set()
        w.stop.set()
        if x.ident is not None:
            x.join(8)
        w.join(3)
        if x.is_alive() or w.is_alive():
            print("Camera driver shutdown timeout", flush=True)


def white_balance(rgb):
    a = rgb[::5, ::5].reshape(-1, 3).astype(float)
    a = a[(a.min(1) > 5) & (a.max(1) < 248) & (a[:, 1] > 30)]
    if len(a) < 200:
        return None
    return np.clip(np.median(a[:, 1, None] / a, axis=0), 0.35, 9.0)


def panel(env, wrist, lines):
    pic = cv.cvtColor(np.hstack([env, wrist]), cv.COLOR_RGB2BGR)
    view = cv.copyMakeBorder(pic, 0, 106, 0, 0, cv.BORDER_CONSTANT, value=(30, 23, 15))
    for y, (line, color) in enumerate(
        zip(lines, [(245, 210, 85), (228, 233, 235), (162, 237, 119)])
    ):
        cv.putText(
            view,
            line,
            (17, 509 + 31 * y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            1,
            cv.LINE_AA,
        )
    return view


def startup(x, w, args):
    win = "03 / Camera check - motors off"
    samples = deque(maxlen=12)
    last = None
    start = clock()
    initial = w.count
    try:
        while True:
            if x.error:
                raise x.error
            fid, _, t, raw = x.latest
            wh, hand = w.check()
            if clock() - t > 0.5:
                raise RuntimeError("Scene stream stalled")
            if fid == last:
                time.sleep(0.001)
                continue
            last = fid
            linear = cameras.scene_rgb(raw, gamma=1, brightness=1)
            sample = white_balance(linear)
            samples.append(sample)
            valid = [g for g in samples if g is not None]
            gains = (
                np.median(valid, axis=0) if valid and not args.no_awb else np.ones(3)
            )
            env = cv.LUT(linear, cameras.color_lut(tuple(gains), 1.55, 0.9))
            elapsed = clock() - start
            hz = (w.count - initial) / max(0.001, elapsed)
            ready = (
                elapsed >= 1
                and hz >= 25
                and (args.no_awb or len(valid) >= 8)
                and clock() - wh < 0.15
                and clock() - t < 0.1
            )
            msg = "Q  Close camera check"
            if args.record:
                msg = f"ENTER  Start physical teleoperation {args.leader} -> {args.follower} and record    /    Q  Cancel"
            if not ready:
                msg = "WAIT   Check camera rates and lighting    /    Q  Close"
            view = panel(
                env,
                cv.cvtColor(hand, cv.COLOR_BGR2RGB),
                [
                    f"03   /   ENVIRONMENT   {x.rate['device_fps']:.2f} FPS                                             WRIST  {hz:.1f} FPS",
                    f"Motors off    /    RGB gains {gains.round(2)}    /    640 x 480    /    {'READY' if ready else 'WAIT'}",
                    msg,
                ],
            )
            cv.imshow(win, view)
            k = cv.waitKey(20) & 255
            if k in (27, 81, 113) or cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                return None
            if k in (10, 13) and ready and args.record:
                return gains.tolist()
    finally:
        cv.destroyAllWindows()
        cv.waitKey(1)


def profile(folder):
    files = {
        name: (folder / name).read_bytes()
        for name in ("calibration.json", "skeleton.xml")
    }
    mapping = json.loads(files["calibration.json"])["mapping"]
    if set(mapping) != set(MOTORS) or any(
        mapping[m]["feature"] != m + ".pos" for m in MOTORS
    ):
        raise ValueError("Unexpected FK mapping")
    return files


class Session:
    def __init__(self, x, w, root, settings, gains, count):
        self.x, self.w, self.root = x, w, root
        self.settings, self.gains, self.count = settings, gains, count
        self.current = self.screen = None
        self.frames = []
        self.ep = 0
        self.phase = "WAIT"

    def observe(self, q, ts):
        if self.x.error:
            raise self.x.error
        fid, us, t, raw = self.x.latest
        wh, hand = self.w.check()
        if clock() - t > 0.1 or clock() - wh > 0.15:
            raise RuntimeError("Stale camera input")
        self.images = {
            "wrist": cv.cvtColor(hand, cv.COLOR_BGR2RGB),
            "environment": cameras.scene_rgb(raw, self.gains),
        }
        self.screen = self.images
        self.current = dict(
            device_frame=fid,
            device_us=us,
            host_s=t,
            wrist_s=wh,
            motor_s=ts,
            motor_minus_image_ms=(ts - t) * 1000,
            wrist_minus_image_ms=(wh - t) * 1000,
            q=q,
        )

    def add(self, frame, original):
        if self.current is None:
            raise RuntimeError("Missing paired observation")
        meta = self.current
        self.current = None
        state = np.asarray([meta["q"][k] for k in FEATURES], np.float32)
        action = np.asarray(frame["action"], np.float32)
        if (
            action.shape != (6,)
            or not np.isfinite(action).all()
            or not np.isfinite(state).all()
        ):
            raise ValueError("Invalid joint data")
        if not np.array_equal(
            state, np.asarray(frame["observation.state"], np.float32)
        ):
            raise ValueError("Recorded state differs from follower reading")
        meta.update(
            episode_index=self.ep, frame_index=len(self.frames), action=action.tolist()
        )
        result = original(frame)
        self.phase = "RECORD"
        self.frames.append(meta)
        return result

    def discard(self):
        self.phase = "RESET"
        self.frames = []
        self.current = None

    def save(self, original):
        folder = self.root / "d50"
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"ep_{self.ep:06d}.jsonl"
        temp = file.with_suffix(".pending")
        if file.exists() or not self.frames:
            raise RuntimeError("Duplicate or empty episode")
        if self.ep == 0:
            settings = folder / "settings"
            settings.mkdir()
            for name, data in self.settings.items():
                (settings / name).write_bytes(data)
            (settings / "capture.json").write_text(
                json.dumps(
                    dict(
                        wrist_index=self.w.index,
                        format="BGGR8",
                        algorithm="block",
                        rgb_gains=self.gains,
                        gamma=1.55,
                        brightness=0.9,
                        exposure_us=10000,
                        gain_db=10,
                        fps=30,
                        device=self.x.rate,
                    ),
                    indent=2,
                )
            )
        self.phase = "SAVING"
        rows = self.frames
        with temp.open("x", encoding="utf8") as out:
            for meta in rows:
                print(json.dumps(meta, allow_nan=False), file=out)
        result = original()
        temp.rename(file)
        dt = rows[-1]["motor_s"] - rows[0]["motor_s"]
        summary = dict(
            frames=len(rows),
            motor_hz=round((len(rows) - 1) / dt, 2) if dt > 0 else None,
            scene_repeats=sum(
                a["device_frame"] == b["device_frame"] for a, b in zip(rows, rows[1:])
            ),
            wrist_repeats=sum(
                a["wrist_s"] == b["wrist_s"] for a, b in zip(rows, rows[1:])
            ),
        )
        print(f"Episode {self.ep}:", summary, flush=True)
        (folder / f"timing_{self.ep:06d}.json").write_text(
            json.dumps(summary, indent=2)
        )
        self.ep += 1
        self.discard()
        return result


class Viewer(threading.Thread):
    def __init__(self, s):
        super().__init__(daemon=True)
        self.s = s
        self.stop = threading.Event()

    def run(self):
        s = self.s
        win = "03 / Data Collection"
        try:
            while not self.stop.wait(0.08):
                images = s.screen
                if images is None:
                    continue
                view = panel(
                    images["environment"],
                    images["wrist"],
                    [
                        f"03  /  DATA COLLECTION      {s.phase}       Episode {min(s.ep+1,s.count)} / {s.count}       {len(s.frames)} frames",
                        "Environment RGB                                               Wrist RGB       /       30 Hz target",
                        "N / Right   End phase      R / Left   Retry unsaved      Q / Esc   Stop (may save partial)",
                    ],
                )
                cv.imshow(win, view)
                cv.waitKey(1)
                if cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                    print("Preview closed. Press Q to stop LeRobot.", flush=True)
                    break
        finally:
            cv.destroyAllWindows()


class Feed:
    width, height, fps, use_rgb = 640, 480, 30, True
    is_connected = False

    def __init__(self, key, session):
        self.key, self.session = key, session

    def connect(self, *a, **kw):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def read_latest(self, *a, **kw):
        return self.session.images[self.key]

    async_read = read_latest
    read = read_latest


def attach(robot, session):
    if robot.cameras:
        raise ValueError("Unexpected extra camera")
    if not robot.config.use_degrees:
        raise ValueError("Need degrees")
    robot.cameras.update({k: Feed(k, session) for k in ("wrist", "environment")})
    original = robot.bus.sync_read

    def read(key, *args, **kw):
        a = clock()
        q = original(key, *args, **kw)
        if key == "Present_Position" and getattr(session, "observing", False):
            session.observe(
                {n + ".pos": float(q[n]) for n in MOTORS}, (a + clock()) / 2
            )
        return q

    robot.bus.sync_read = read
    obs = robot.get_observation

    def observe():
        session.observing = True
        session.current = None
        try:
            result = obs()
            if session.current is None:
                raise RuntimeError("Missing position read")
            return result
        finally:
            session.observing = False

    robot.get_observation = observe
    return robot


def native(session, args):
    import lerobot.scripts.lerobot_record as rec

    previous_listener = rec.init_keyboard_listener
    cls = rec.LeRobotDataset
    factory = rec.make_robot_from_config
    add, save, clear = cls.add_frame, cls.save_episode, cls.clear_episode_buffer

    def write(ds, frame):
        if any(
            tuple(ds.features[key]["names"]) != FEATURES
            for key in ("observation.state", "action")
        ):
            raise RuntimeError("Unexpected state mapping")
        if any(k not in frame for k in KEYS):
            raise RuntimeError("Missing camera")
        return session.add(frame, lambda f: add(ds, f))

    def commit(ds, *a, **kw):
        return session.save(lambda: save(ds, *a, **kw))

    def discard(ds, *a, **kw):
        result = clear(ds, *a, **kw)
        session.discard()
        return result

    # Process-local hooks only. Restore even on interrupted recording.
    original_loop = getattr(rec, "record_loop", None)

    def loop(*a, **kw):
        bound = inspect.signature(original_loop).bind_partial(*a, **kw)
        session.phase = "RESET" if bound.arguments.get("dataset") is None else "RECORD"
        return original_loop(*a, **kw)

    if original_loop:
        rec.record_loop = loop
    old = sys.argv
    rec.init_keyboard_listener = listener
    rec.make_robot_from_config = lambda cfg: attach(factory(cfg), session)
    cls.add_frame, cls.save_episode, cls.clear_episode_buffer = write, commit, discard
    try:
        sys.argv = [
            "lerobot-record",
            "--robot.type=so101_follower",
            "--robot.port=" + args.follower,
            "--robot.id=follower_arm_gray",
            "--robot.use_degrees=true",
            "--teleop.type=so101_leader",
            "--teleop.port=" + args.leader,
            "--teleop.id=leader_arm_red",
            "--teleop.use_degrees=true",
            "--dataset.repo_id=local/" + session.root.name,
            "--dataset.root=" + session.root.as_posix(),
            "--dataset.single_task=" + TASK,
            "--dataset.num_episodes=" + str(args.episodes),
            "--dataset.episode_time_s=" + str(args.duration),
            "--dataset.reset_time_s=" + str(args.reset),
            "--dataset.fps=30",
            "--dataset.video=true",
            "--dataset.rgb_encoder.vcodec=h264",
            "--dataset.streaming_encoding=true",
            "--dataset.push_to_hub=false",
            "--dataset.no_stamp=true",
            "--display_data=false",
        ]
        rec.main()
    finally:
        rec.init_keyboard_listener = previous_listener
        if original_loop:
            rec.record_loop = original_loop
        sys.argv = old
        rec.make_robot_from_config = factory
        cls.add_frame, cls.save_episode, cls.clear_episode_buffer = add, save, clear


def pack(root):
    """Verify videos, sidecars and Parquet before publishing a local archive."""
    info = json.loads((root / "meta/info.json").read_text(encoding="utf8"))
    folder = root / "d50"
    if info["fps"] != 30 or any(k not in info["features"] for k in KEYS):
        raise ValueError("Unexpected video schema")
    if len(list(folder.glob("ep_*.jsonl"))) != info["total_episodes"] or list(
        folder.glob("*.pending")
    ):
        raise ValueError("Incomplete sidecars")
    profile(folder / "settings")
    for k in KEYS:
        total = 0
        for file in sorted((root / "videos" / k).rglob("*.mp4")):
            cap = cv.VideoCapture(str(file))
            try:
                if not cap.isOpened():
                    raise ValueError(f"Cannot open {file}")
                while True:
                    ok, pic = cap.read()
                    if not ok:
                        break
                    if pic.shape != (480, 640, 3):
                        raise ValueError("Video shape " + k)
                    total += 1
            finally:
                cap.release()
        if total != info["total_frames"]:
            raise ValueError(f"Video count mismatch for {k}: {total}")
    out = root.with_name(root.name + ".zip")
    tmp = root.with_name(root.name + ".partial")
    if out.exists():
        raise FileExistsError(out)
    with tmp.open("xb") as target:
        try:
            with zipfile.ZipFile(target, "w", allowZip64=True) as z:
                for f in root.rglob("*"):
                    if f.is_file():
                        z.write(f, f.relative_to(root.parent).as_posix())
            target.close()
            with zipfile.ZipFile(tmp) as z:
                if z.testzip():
                    raise ValueError("ZIP failed")
            result = inspect_dataset(tmp)
            if not result["d50_checked"]:
                raise ValueError("Missing sidecar")
        except BaseException:
            target.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.rename(out)
    print("Verified local ZIP", out, result)
    return out


def check_native():
    import lerobot.scripts.lerobot_record as lr
    from lerobot.robots.so_follower import SOFollower

    for f in ("save_episode", "clear_episode_buffer", "add_frame"):
        getattr(lr.LeRobotDataset, f)
    if "sync_read" not in inspect.getsource(inspect.unwrap(SOFollower.get_observation)):
        raise RuntimeError("Check SOFollower.get_observation compatibility")
    print("LeRobot", lr.__file__)


def validate_first(args, settings):
    """A new process releases LeRobot, keyboard hooks and XIMEA before recording."""
    while True:
        token = uuid4().hex
        folder = Path("local/validation") / token
        cmd = [
            sys.executable,
            "-m",
            "so101_act.validation",
            "--teleop",
            "--session-id",
            token,
            "--settings",
            str(args.settings),
            "--leader",
            args.leader,
            "--follower",
            args.follower,
        ]
        if args.serial:
            cmd.extend(["--serial", args.serial])
        print(
            "FK check: physical teleoperation starts after camera lock. S marks a still pose, Q ends review capture.",
            flush=True,
        )
        subprocess.run(cmd, check=True)
        decision = folder / "decision.json"
        if not decision.exists():
            return False
        choice = json.loads(decision.read_text(encoding="utf8"))["decision"]
        if choice == "repeat":
            continue
        if choice != "accept":
            return False
        if profile(args.settings) != settings:
            raise RuntimeError("Calibration changed during validation")
        report = json.loads((folder / "report.json").read_text(encoding="utf8"))
        if not report["marked"]["valid"]:
            return False
        for name in ("alignment.json", "report.json", "decision.json"):
            settings["validation_" + name] = (folder / name).read_bytes()
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = p.add_mutually_exclusive_group(required=True)
    for flag in ("preflight", "record"):
        modes.add_argument("--" + flag, action="store_true")
    modes.add_argument("--pack", type=Path)
    p.add_argument(
        "--validate",
        action="store_true",
        help="Run physical FK teleoperation first. Requires --record and explicit acceptance.",
    )
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--duration", type=int, default=20)
    p.add_argument("--reset", type=int, default=15)
    p.add_argument("--wrist", type=int, default=0)
    p.add_argument("--serial")
    p.add_argument("--no-awb", action="store_true")
    p.add_argument("--settings", type=Path, default=Path("local/d50_one"))
    p.add_argument("--parent", type=Path, default=Path("local/datasets"))
    p.add_argument("--leader", default="COM9")
    p.add_argument("--follower", default="COM7")
    args = p.parse_args()
    if args.validate and not args.record:
        p.error("--validate requires --record")
    if args.pack:
        return pack(args.pack.resolve())
    if min(args.episodes, args.duration, args.reset) < 1:
        p.error("Episodes and durations must be positive")
    if args.leader.upper() == args.follower.upper():
        p.error("Choose different ports")
    cv.setNumThreads(1)
    settings = profile(args.settings)
    check_native()
    if args.validate and not validate_first(args, settings):
        print("FK check not accepted. Recording cancelled.")
        return
    root = (
        args.parent / datetime.now().strftime("so101_pickplace_%Y%m%d_%H%M%S_%f")
    ).resolve()
    if args.record:
        root.parent.mkdir(parents=True, exist_ok=True)
    with streams(args) as (x, w):
        gains = startup(x, w, args)
        if gains is None or not args.record:
            return
        s = Session(x, w, root, settings, gains, args.episodes)
        print(args.leader, "->", args.follower, root, flush=True)
        viewer = Viewer(s)
        viewer.start()
        try:
            native(s, args)
        finally:
            viewer.stop.set()
            viewer.join(4)
    if not s.ep:
        raise RuntimeError("No accepted episodes")
    pack(root)


if __name__ == "__main__":
    main()
