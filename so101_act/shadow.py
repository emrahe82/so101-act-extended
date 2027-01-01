"""SO-101 Shadow. Native leader teleoperation with an isolated ACT display."""

import argparse
import math
import multiprocessing as mp
import queue
import socket
import tempfile
import zipfile
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter as clock

import cv2 as cv
import numpy as np

from .shadow_attention import Panel
from .shadow_driver import START, STOP, WAIT, drive
from .shadow_ghost import Loop, paint
from .shadow_link import Receiver
from .shadow_policy import RobotFK, geometry, worker

WIN = "04 / Shadow Mode    |    Human control only"
white = (244, 239, 226)
mint = (176, 227, 93)
violet = (252, 130, 207)
gold = (65, 180, 255)
gray = (174, 157, 130)


def text(img, s, x, y, color=white, size=0.55):
    cv.putText(img, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)


def arm(fk):
    base = fk.data.body("base")
    return np.array(
        [
            base.xmat.reshape(3, 3).T @ (fk.data.body(k).xpos - base.xpos) * 1000
            for k in (
                "base",
                "shoulder",
                "upper_arm",
                "lower_arm",
                "wrist",
                "gripper",
                "moving_jaw_so101_v1",
            )
        ]
    )


class View:
    def __init__(self):
        self.reset()
        self.point = 1
        self.prev = None
        self.loop = Loop()
        self.overlay = True
        self.hist = deque(maxlen=180)

    visual = None
    show_model = True

    def setup_visual(self, fk, args):
        if getattr(args, "settings", None) is None or getattr(args, "sticks", False):
            return
        try:
            from .shadow_visual import Visual

            self.visual = Visual(fk, args.settings, getattr(args, "scene", None))
        except Exception as exc:  # noqa: BLE001
            print("3D visual unavailable, using skeleton:", exc, flush=True)

    camera = None

    def reset(self):
        self.orbit = False
        self.az = -0.65
        self.el = 0.54
        self.zoom = 1.0

    def mouse(self, event, x, y, flags, _):
        if self.overlay and self.visual:
            return
        if event == cv.EVENT_MOUSEWHEEL:
            self.zoom = np.clip(
                self.zoom * (1.12 if flags > 0 else 1 / 1.12), 0.45, 3.0
            )
        if event == cv.EVENT_MOUSEMOVE and flags & cv.EVENT_FLAG_LBUTTON and self.prev:
            self.orbit = True
            self.az += (x - self.prev[0]) * 0.009
            self.el = np.clip(self.el + (y - self.prev[1]) * 0.009, -1.5, 1.5)
        self.prev = x, y

    def key(self, k):
        if k in (71, 103, 32):
            self.loop.clear()
            if k != 32:
                self.overlay = not self.overlay
                self.reset()
        if k in (77, 109):
            self.show_model = not self.show_model
        if k in (ord("d"), ord("D")):
            self.point = 1 - self.point
        if k in (ord("r"), ord("R")):
            self.reset()

    def draw(self, images, pose, result, mode, device, note):
        im = np.full((830, 1480, 3), (29, 21, 12), np.uint8)
        im[70:766, 636:] = (42, 31, 19)
        text(im, "04   /   SHADOW MODE", 22, 40, mint, 0.8)
        text(im, mode, 350, 39, gold, 0.6)
        text(
            im,
            getattr(self, "label", "Vanilla").upper()
            + " ACT    /    "
            + device.upper()
            + "    /    100 targets at 30 Hz",
            905,
            39,
            white,
            0.55,
        )
        for idx, (rgb, s) in enumerate(
            zip(images, ["XIMEA   /   ENVIRONMENT", "C270   /   WRIST"])
        ):
            x = 15 + idx * 309
            text(im, s, x, 98, gray, 0.5)
            im[110:335, x : x + 300] = cv.resize(
                cv.cvtColor(rgb, cv.COLOR_RGB2BGR),
                (300, 225),
                interpolation=cv.INTER_AREA,
            )
        if self.overlay and self.visual:
            try:
                return paint(
                    im,
                    self,
                    images[0],
                    pose,
                    getattr(self, "preview_time", clock()),
                    note,
                )
            except Exception as exc:  # noqa: BLE001
                print("Overlay fallback", exc, flush=True)
                self.overlay = False
        text(im, "FOLLOWER    /    encoder FK", 22, 385, mint, 0.62)
        text(im, "ACT    /    predicted command FK", 22, 490, violet, 0.62)
        text(
            im,
            "BASE FRAME    /    " + ["Gripper body origin", "D50 center"][self.point],
            660,
            103,
            white,
            0.63,
        )
        camera = None if self.orbit else self.camera
        text(im, camera.label if camera else "Orbit", 1240, 103, gray, 0.53)
        # Keep zoomed geometry inside the viewport.
        border = im.copy()
        co, si = math.cos(self.az), math.sin(self.az)

        def proj(v):
            if camera and camera.R is not None:
                return camera.project(v, self.zoom)
            x, y, z = (np.asarray(v) - [160, 0, 155]).T
            return (
                np.stack(
                    [
                        1058 + (x * co - y * si) * self.zoom,
                        418
                        + (
                            -(x * si + y * co) * math.sin(self.el)
                            - z * math.cos(self.el)
                        )
                        * self.zoom,
                    ],
                    axis=-1,
                )
                .round()
                .astype(np.int32)
            )

        def stroke(v, col, width=1):
            cv.polylines(im, [proj(v)], False, col, width, cv.LINE_AA)

        for j in range(-300, 301, 100):
            stroke([[-100, j, 0], [500, j, 0]], (73, 56, 37))
            stroke([[j + 200, -300, 0], [j + 200, 300, 0]], (73, 56, 37))
        for vec, c, axis in zip(
            np.eye(3) * 90, [(100, 100, 250), mint, (250, 180, 110)], "XYZ"
        ):
            stroke([[0, 0, 0], vec], c, 2)
            text(im, axis, *proj(vec), c)

        def xyz(v):
            return "   ".join(f"{a:+6.1f}" for a in v) + "   mm"

        solid = False
        if pose is not None and self.visual and self.show_model:
            try:
                self.visual.paint(im, self, camera)
                solid = True
            except Exception as exc:  # noqa: BLE001
                print("Visual fallback:", exc, flush=True)
                self.show_model = False
        text(
            border,
            "M: " + (self.visual.label if solid else "Skeleton"),
            1030,
            103,
            gray,
            0.49,
        )
        if result is not None and pose is not None:
            start = pose[0][self.point]
            end = result[2][0, self.point]
            gap = float(np.linalg.norm(end - start))
            a, b = proj([start, end])
            length = np.linalg.norm(a - b)
            if length > 20:
                for u in np.linspace(a, b, min(120, int(length / 9) + 1))[1:-1]:
                    cv.circle(
                        im,
                        tuple(u.round().astype(int)),
                        1,
                        (63, 65, 122),
                        -1,
                        cv.LINE_AA,
                    )
            if length > 112:
                mid = (a + b) // 2
                text(
                    im,
                    f"{gap:.1f} mm",
                    int(mid[0]) + 6,
                    int(mid[1]) - 10,
                    (123, 132, 203),
                    0.48,
                )
            text(
                border,
                f"Live to ACT[0]    {gap:.1f} mm",
                22,
                456,
                (138, 146, 219),
                0.53,
            )
        if pose is not None:
            points, bones = pose
            stroke([h[self.point] for h in self.hist], mint, 3)
            if not solid:
                stroke(bones, white, 3)
                if self.point:
                    stroke([bones[-1], points[1]], gray, 1)
                for u in proj(bones):
                    cv.circle(im, u, 5, white, -1, cv.LINE_AA)
            cv.circle(im, proj(points[self.point]), 8, mint, -1, cv.LINE_AA)
            text(border, xyz(points[self.point]), 22, 422, white, 0.66)
        if result is not None:
            _, _stamp, paths, flags, ms = result[:5]
            p = paths[:, self.point]
            stroke(p, violet, 3)
            labels = []
            for j in [0, 30, 60, 99]:
                u = proj(p[j])
                col = gold if not j else violet
                cv.circle(im, u, 6, col, -1, cv.LINE_AA)
                if any(abs(u[0] - a) < 44 and abs(u[1] - b) < 20 for a, b in labels):
                    continue
                labels.append(u)
                text(
                    im,
                    ["0", "1s", "2s", "3.3s"][[0, 30, 60, 99].index(j)],
                    u[0] + 9,
                    u[1] - 6,
                    col,
                )
            if pose is not None:
                cv.circle(im, proj(points[self.point]), 8, mint, -1, cv.LINE_AA)
            cv.circle(im, proj(p[0]), 5, gold, -1, cv.LINE_AA)
        im[:, :636] = border[:, :636]
        im[:114, 636:] = border[:114, 636:]
        im[724:, 636:] = border[724:, 636:]
        if result is not None:
            for j, k in enumerate((0, 30, 60, 99)):
                text(
                    im,
                    f"+{k / 30:.1f}s    " + xyz(p[k]),
                    22,
                    530 + 34 * j,
                    gold if not k else white,
                    0.58,
                )
            text(
                im,
                f"Inference + FK  {ms:.0f} ms     |     Model limits  {sum(flags)}/100",
                22,
                691,
                gold if any(flags) else gray,
            )
        text(im, note, 22, 735, gray, 0.52)
        text(im, "Measured history", 660, 740, mint)
        text(im, "First target", 895, 740, gold)
        text(im, "ACT prediction", 1100, 740, violet)
        text(
            im,
            getattr(self, "footer", "Offline preview"),
            20,
            805,
        )
        return im


def receive(q, timeout):
    r = q.get(timeout=timeout)
    if r[0] == "error":
        raise RuntimeError(r[1])
    return r


@contextmanager
def weights(p):
    if p.is_dir():
        yield p / "pretrained_model" if (p / "pretrained_model").is_dir() else p
        return
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(p) as z:
        for f in z.namelist():
            parts = f.replace("\\", "/").split("/")
            if "pretrained_model" in parts and parts[-1].endswith(
                (".safetensors", ".json")
            ):
                if ":" in parts[-1]:
                    raise ValueError("Bad filename")
                (Path(tmp) / parts[-1]).write_bytes(z.read(f))
        yield Path(tmp)


class Controls:
    def __init__(self, command):
        self.command = command
        self.confirm = False

    def key(self, k, ready):
        if self.command is None:
            return k in (27, 81, 113)
        if self.command.value == WAIT:
            if ready and k in (10, 13):
                self.command.value = START
            return k in (27, 81, 113)
        if self.confirm and k in (89, 121):
            self.command.value = STOP
            return True
        if k in (81, 113):
            self.confirm = True
        elif k in (27, 78, 110):
            self.confirm = False
        return False

    def footer(self, ready):
        if self.command is None:
            return "Drag: orbit   Wheel: zoom   R: reset   D: point   Q: close display only"
        if self.command.value == WAIT:
            return (
                "ENTER: start PHYSICAL teleop COM9 -> COM7"
                if ready
                else "Waiting for cameras and ACT"
            ) + "   |   Q: cancel"
        if self.confirm:
            return "TELEOP ACTIVE   |   Park arm on support first. Torque may release.   Y: end teleop   N: cancel"
        return "Q: end teleop (confirm)   |   X: close display ONLY   |   D: point   R: reset"


def viewer(args, telemetry, command=None):
    controls = Controls(command)
    panel = Panel(getattr(args, "attention", False))
    pending = None
    next_map = 0
    last_stats = None
    disabled = False
    from .cameras import scene_rgb
    from .collect import white_balance
    from .shadow_camera import streams

    v = View()
    v.label = getattr(args, "label", "Vanilla")
    from .shadow_projection import Perspective

    if args.settings is not None:
        v.camera = Perspective(args.settings)
    tries = 0
    fk = RobotFK(args.settings)
    if args.settings is not None:
        v.setup_visual(fk, args)
    try:
        with streams(args) as (x, w):
            cv.namedWindow(WIN, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
            cv.resizeWindow(WIN, 1280, 718)
            cv.setMouseCallback(WIN, v.mouse)
            gains = np.ones(3)
            samples = deque(maxlen=12)
            last = None
            sample = None
            busy = None
            result = None
            pose = None
            last_sent = -1
            previous = "init"
            valid_since = 0
            blank = np.zeros((480, 640, 3), np.uint8)
            failed = False
            while True:
                if command is not None and command.value == STOP:
                    break
                now = clock()
                fid, _, ts, raw = x.latest
                wrist = w.latest
                tw, hand = wrist if wrist else (0, None)
                scene_ok = not x.error and now - ts <= 0.10
                wrist_ok = not w.error and hand is not None and now - tw <= 0.15
                issue = " + ".join(
                    k for k, ok in [("XIMEA", scene_ok), ("WRIST", wrist_ok)] if not ok
                )
                info = (
                    f"XIMEA {max(0, now - ts) * 1000:.0f}ms   Wrist "
                    + (f"{max(0, now - tw) * 1000:.0f}ms" if wrist else "waiting")
                    + f"   Open #{getattr(w, 'attempt', 1)}"
                )
                if issue != previous:
                    print(
                        "[Shadow]",
                        issue or "RGB ready",
                        info,
                        "errors:",
                        x.error,
                        w.error,
                        flush=True,
                    )
                    previous = issue
                if issue:
                    valid_since = now
                    result = None
                if scene_ok and fid != last and len(samples) < 12:
                    g = white_balance(scene_rgb(raw, gamma=1, brightness=1))
                    if g is not None:
                        samples.append(g)
                    if samples:
                        gains = np.median(samples, axis=0)
                if (
                    scene_ok
                    and fid != last
                    and args.settings is not None
                    and tries < 30
                    and v.camera.label != "XIMEA live"
                    and (command is None or command.value == WAIT)
                ):
                    tries += 1
                    try:
                        v.camera.acquire(raw)
                    except (cv.error, ValueError, IndexError) as exc:
                        print("View alignment skipped", exc, flush=True)
                        tries = 30
                last = fid
                current = telemetry.latest()
                if sample and now - sample[0] > 0.3:
                    sample = None
                if current is not None:
                    sample = current
                now = clock()
                if busy is not None:
                    try:
                        result = receive(args.results, 0)
                        if (
                            len(result) > 6
                            and result[1] >= valid_since
                            and not issue
                            and now - result[1] < 1
                        ):
                            last_stats = result[6]
                            if "error" in last_stats:
                                disabled = True
                                panel.active = False
                                panel.clear()
                            elif panel.active and pending is not None:
                                panel.update(pending, last_stats, now)
                        busy = None
                    except queue.Empty:
                        if now - busy > 12:
                            failed = True
                            busy = result = None
                    except (RuntimeError, OSError, EOFError) as exc:
                        print(exc, flush=True)
                        failed = True
                        busy = result = None
                if not getattr(args, "worker_alive", lambda: True)():
                    failed = True
                    busy = result = None
                imgs = (
                    scene_rgb(raw, gains) if scene_ok else blank,
                    cv.cvtColor(hand, cv.COLOR_BGR2RGB) if wrist_ok else blank,
                )
                mode = "WATCH ONLY / No encoder data"
                note = "Waiting for independent driver"
                ghost = not panel.active and getattr(v, "overlay", False) and v.visual
                if ghost and (
                    issue or failed or sample is None or now - sample[0] >= 0.12
                ):
                    v.loop.clear()
                if sample and now - sample[0] < 0.12:
                    stamp, values, sim = sample
                    q = np.array(values)
                    points = geometry(fk, q)
                    pose = points, arm(fk)
                    v.hist.append(points)
                    mode = (
                        "SIMULATION / Synthetic joints"
                        if sim
                        else "WATCH ONLY / Encoder live"
                    )
                    request = True
                    if ghost:
                        request = False
                        if not issue and not failed and v.loop.update(q, now):
                            if (
                                result
                                and result[1] >= max(v.loop.since, valid_since)
                                and now - result[1] < 1
                                and v.loop.track is None
                                and not v.loop.error
                            ):
                                try:
                                    v.loop.begin(v.visual, result[5], clock())
                                    v.loop.start = clock()
                                except Exception as exc:  # noqa: BLE001
                                    print("Ghost unavailable:", exc, flush=True)
                                    v.loop.error = str(exc)
                            request = v.loop.track is None and not v.loop.error
                    if (
                        request
                        and not issue
                        and not failed
                        and busy is None
                        and fid != last_sent
                        and (not panel.active or now >= next_map)
                    ):
                        pending = (
                            tuple(img.copy() for img in imgs) if panel.active else imgs
                        )
                        args.inbox.put_nowait(
                            (min(ts, tw, stamp), q, *pending, panel.selection)
                        )
                        if panel.active:
                            next_map = now + 1 / args.attention_hz
                        last_sent = fid
                        busy = now
                    note = f"Encoder age {(now - stamp) * 1000:.0f} ms"
                    if result:
                        age = now - result[1]
                        if issue or result[1] < valid_since or age > 1:
                            result = None
                        else:
                            note += f"   |   Input age {age * 1000:.0f} ms"
                else:
                    pose = result = None
                ready = (
                    not issue and not failed and len(samples) >= 8 and sample is None
                )
                if command is not None:
                    if command.value == WAIT:
                        mode = "PREVIEW / Motors not started"
                        note = "Encoder stream occupied" if sample else "Camera check"
                    else:
                        mode = "TELEOP / ACT display only"
                        if not sample or now - sample[0] >= 0.12:
                            note = "Waiting for follower telemetry"
                if issue:
                    mode = f"{issue} LOST / ACT paused"
                if failed:
                    mode = "ACT OFFLINE / No prediction"
                v.footer = controls.footer(ready)
                if panel.active:
                    if (
                        result is None
                        or issue
                        or failed
                        or sample is None
                        or now - sample[0] >= 0.12
                    ):
                        panel.clear()
                    canvas = panel.draw(
                        imgs, mode, note, v.footer, v.label, args.backend
                    )
                else:
                    canvas = v.draw(imgs, pose, result, mode, args.backend, note)
                    tip = "Attention unavailable" if disabled else "A: Attention"
                    if last_stats and "selection" not in last_stats:
                        tip += f"   ACT {last_stats['infer']:.0f} ms"
                        if last_stats["mb"] is not None:
                            tip += f"   {last_stats['mb']:.0f} MiB"
                    if not controls.confirm:
                        text(canvas, tip, 1040, 805, mint, 0.45)
                text(canvas, info, 22, 765, gold if issue else mint, 0.48)
                if not wrist_ok:
                    text(
                        canvas,
                        str(w.error or "Waiting for new frame")[:30],
                        333,
                        220,
                        gold,
                        0.47,
                    )
                if not scene_ok:
                    text(canvas, "No fresh XIMEA frame", 26, 220, gold, 0.5)
                cv.imshow(WIN, canvas)
                k = cv.waitKey(12) & 255
                if cv.getWindowProperty(WIN, cv.WND_PROP_VISIBLE) < 1 or controls.key(
                    k, ready
                ):
                    break
                if not disabled and panel.key(k):
                    valid_since = clock()
                    result = last_stats = None
                    next_map = 0
                    if hasattr(v, "loop"):
                        v.loop.clear()
                    continue
                if k in (32, 71, 103):
                    valid_since = clock()
                    result = None
                v.key(k)
    finally:
        if command is not None and command.value == START:
            print(
                "DISPLAY CLOSED. TELEOP STILL ACTIVE. Support arm before Ctrl+C.",
                flush=True,
            )
        args.inbox.cancel_join_thread()
        if getattr(v, "visual", None):
            v.visual.close()
        cv.destroyAllWindows()


def check(args):
    if args.dataset:
        import av
        import pyarrow.parquet as pq

        p = args.dataset
        r = next(
            r
            for f in (p / "meta/episodes").glob("*/*.parquet")
            for r in pq.read_table(f).to_pylist()
            if r["episode_index"] == args.episode
        )
        if not 0 <= args.frame < r["length"]:
            raise ValueError("Frame outside episode")
        df = (
            p
            / "data"
            / f"chunk-{r['data/chunk_index']:03d}"
            / f"file-{r['data/file_index']:03d}.parquet"
        )
        q = next(
            x["observation.state"]
            for x in pq.read_table(df).to_pylist()
            if x["episode_index"] == args.episode and x["frame_index"] == args.frame
        )
        images = []
        for cam in ["environment", "wrist"]:
            key = "observation.images." + cam
            base = "videos/" + key + "/"
            f = (
                p
                / "videos"
                / key
                / f"chunk-{r[base + 'chunk_index']:03d}"
                / f"file-{r[base + 'file_index']:03d}.mp4"
            )
            index = round(r[base + "from_timestamp"] * 30) + args.frame
            with av.open(str(f)) as cap:
                images.append(
                    next(
                        x.to_ndarray(format="rgb24")
                        for j, x in enumerate(cap.decode(video=0))
                        if j == index
                    )
                )
        note = f"Recording  /  Episode {args.episode}  /  Frame {args.frame}"
    else:
        images = [np.zeros((480, 640, 3), np.uint8)] * 2
        q = np.zeros(6)
        note = "Synthetic input  /  connectivity check only"
    fk = RobotFK(args.settings)
    v = View()
    v.label = getattr(args, "label", "Vanilla")
    from .shadow_projection import Perspective

    v.camera = Perspective(args.settings)
    if args.dataset:
        v.camera.acquire(images[0], offline=True)
    print("Perspective", v.camera.label)
    v.setup_visual(fk, args)
    pts = geometry(fk, q)
    v.hist.append(pts)
    panel = Panel(args.attention)
    panel.live = False
    args.inbox.put((clock(), q, *images, panel.selection))
    r = receive(args.results, 120)

    if panel.active:
        if "error" in r[6]:
            raise RuntimeError(r[6]["error"])
        panel.update(images, r[6], clock())
        print("Shares %: XIMEA Wrist Motor FK Latent", r[6]["shares"])

    def render(t):
        if panel.active:
            return panel.draw(
                images,
                "OFFLINE / No hardware",
                note,
                "Offline attention preview",
                v.label,
                args.backend,
            )
        v.preview_time = t
        return v.draw(
            images, (pts, arm(fk)), r, "OFFLINE    /    No hardware", args.backend, note
        )

    if not panel.active and v.visual and args.dataset and v.camera.R is not None:
        v.loop.begin(v.visual, r[5], 0)
    else:
        v.overlay = False
    im = render(1.0)
    if args.movie and v.loop.track is not None:
        import av

        target = Path("local/shadow/overlay.mp4")
        target.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(target), "w") as output:
            stream = output.add_stream("libx264", rate=30)
            stream.width, stream.height = 1480, 830
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "18"}
            for i in range(218):
                frame = av.VideoFrame.from_ndarray(render(i / 30), format="bgr24")
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        print(target.resolve())
    if v.visual:
        v.visual.close()
    out = Path("local/shadow")
    out.mkdir(parents=True, exist_ok=True)
    file = out / ("attention.png" if panel.active else "preview.png")
    if not cv.imwrite(str(file), im):
        raise RuntimeError(file)
    print(
        "PASS",
        r[2].shape,
        "first D50 mm",
        r[2][0, 1].round(2),
        "model range flags",
        sum(r[3]),
        file,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--teleop", action="store_true")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--settings", type=Path)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--scene", type=Path)
    p.add_argument("--sticks", action="store_true")
    p.add_argument("--serial")
    p.add_argument("--wrist", type=int, default=0)
    p.add_argument("--movie", action="store_true")
    p.add_argument(
        "--attention", action="store_true", help="Start with decoder camera maps"
    )
    p.add_argument("--attention-hz", type=int, choices=range(1, 11), default=6)
    args = p.parse_args()
    if args.movie and args.attention:
        p.error("--movie is for Ghost only")
    if args.movie and not (args.dataset and args.check):
        p.error("--movie requires --check and --dataset")
    if args.dataset and not args.check:
        p.error("--dataset requires --check")
    args.settings = args.settings or (
        args.dataset / "d50/settings" if args.dataset else Path("local/d50_one")
    )
    RobotFK(args.settings)
    if args.teleop:
        from lerobot.robots.so_follower import SOFollower
        from lerobot.scripts.lerobot_teleoperate import main as native

        return combined(args, SOFollower, native)
    return display(args)


def combined(args, follower, native):
    ctx = mp.get_context("spawn")
    command = ctx.RawValue("b", WAIT)
    child = ctx.Process(target=display, args=(args, command))
    child.start()
    try:
        while command.value == WAIT and child.is_alive():
            child.join(0.05)
        if command.value != START or not child.is_alive():
            return
        print(
            "PHYSICAL TELEOP. Display loss does NOT stop control. Park on support before Ctrl+C.",
            flush=True,
        )
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            drive(follower, native, sock, command)
    finally:
        command.value = STOP
        child.join(5)
        if child.is_alive():
            child.terminate()
            child.join(2)


def display(args, command=None):
    ctx = mp.get_context("spawn")
    args.inbox = ctx.Queue(1)
    args.results = ctx.Queue(1)
    with weights(args.model) as folder:
        proc = ctx.Process(
            target=worker,
            args=(folder, args.settings, args.device, args.inbox, args.results),
            daemon=True,
        )
        proc.start()
        try:
            print(
                "Loading ACT and checking 100 predictions before hardware startup...",
                flush=True,
            )
            _, args.backend, args.label = receive(args.results, 180)
            print("ACT ready:", args.label, args.backend, flush=True)
            if args.check:
                return check(args)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                args.worker_alive = proc.is_alive
                viewer(args, Receiver(sock), command)
        finally:
            try:
                args.inbox.put_nowait(None)
            except queue.Full:
                pass
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
                proc.join(3)
            for q in [args.inbox, args.results]:
                q.cancel_join_thread()
                q.close()


if __name__ == "__main__":
    main()
