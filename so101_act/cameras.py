import argparse
import json
import threading
import time
from functools import lru_cache

import cv2 as cv
import numpy as np

clock = time.perf_counter


def stats(values):
    return dict(
        zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(values, [50, 95, 99, 100]).round(3).tolist(),
        )
    )


def device_rate(rows):
    delta = np.diff(np.array(rows, dtype=np.int64), axis=0)
    if not len(delta) or np.any(delta <= 0):
        raise ValueError("Bad device frame IDs/timestamps")
    return dict(
        device_fps=float(delta[:, 0].sum() * 1e6 / delta[:, 1].sum()),
        id_gaps=int(delta[:, 0].sum() - len(delta)),
        device_period_ms=stats(delta[:, 1] / delta[:, 0] / 1000),
    )


def stamp(img):
    return int(img.nframe), int(img.tsSec) * 1000000 + int(img.tsUSec)


def setup(cam):
    cam.set_downsampling("XI_DWN_1x1")
    cam.set_imgdataformat("XI_RAW8")
    cam.set_offsetX(0)
    cam.set_offsetY(0)
    cam.set_width(2048)
    cam.set_height(1536)
    cam.set_offsetX(8)
    cam.set_offsetY(4)
    actual = [cam.get_width(), cam.get_height(), cam.get_offsetX(), cam.get_offsetY()]
    if actual != [2048, 1536, 8, 4]:
        raise RuntimeError(f"Unexpected ROI {actual}")
    cam.disable_aeag()
    cam.set_exposure(10000)
    cam.set_gain(10)
    cam.enable_recent_frame()


class Wrist(threading.Thread):
    def __init__(self, index):
        super().__init__(daemon=True)
        self.index = index
        self.stop = threading.Event()
        self.latest = None
        self.count = 0
        self.error = None

    def run(self):
        cap = cv.VideoCapture(self.index, cv.CAP_DSHOW)
        try:
            if not cap.isOpened():
                raise RuntimeError("Cannot open wrist index")
            for key, val in [
                (cv.CAP_PROP_FRAME_WIDTH, 640),
                (cv.CAP_PROP_FRAME_HEIGHT, 480),
                (cv.CAP_PROP_FPS, 30),
            ]:
                cap.set(key, val)
            while not self.stop.is_set():
                ok, im = cap.read()
                if not ok or im.shape != (480, 640, 3):
                    raise RuntimeError("Wrist read failed or wrong dimensions")
                t = clock()
                self.latest = (t, im)
                self.count += 1
        except Exception as exc:
            self.error = str(exc)
        finally:
            cap.release()

    def check(self):
        if self.error:
            raise RuntimeError(self.error)
        if self.latest is None or clock() - self.latest[0] > 0.5:
            raise RuntimeError("Wrist stale. Check --wrist index")
        return self.latest


from contextlib import closing

GRAY_LUT = np.rint((np.arange(256) / 255 * 0.90) ** (1 / 2.4) * 255).astype("uint8")


def grayscale(raw):
    """Return linear gray for ArUco and gamma-corrected gray for Cuco."""
    gray = cv.cvtColor(raw, cv.COLOR_BayerBGGR2GRAY)
    return gray, cv.LUT(gray, GRAY_LUT)


def scene_rgb(raw, gains=(1.0, 1.0, 1.0), gamma=1.55, brightness=0.9):
    """Combine each BGGR cell before resizing. Gains are in RGB order."""
    if raw.shape != (1536, 2048) or raw.dtype != np.uint8:
        raise ValueError("Expected 2048x1536 RAW8")
    g = cv.addWeighted(raw[::2, 1::2], 0.5, raw[1::2, ::2], 0.5, 0)
    block = cv.merge((raw[1::2, 1::2], g, raw[::2, ::2]))
    small = cv.resize(block, (640, 480), interpolation=cv.INTER_LINEAR)
    return cv.LUT(small, color_lut(tuple(gains), gamma, brightness))


@lru_cache(maxsize=8)
def color_lut(gains, gamma, brightness):
    if len(gains) != 3 or not all(
        np.isfinite(x) and x > 0 for x in (*gains, gamma, brightness)
    ):
        raise ValueError("Invalid color settings")
    x = np.arange(256)[:, None, None] / 255
    return np.rint(
        np.clip(x * np.array(gains) * brightness, 0, 1) ** (1 / gamma) * 255
    ).astype(np.uint8)


def tune(cam, img):
    """Measure device timestamps before each session. Always stop trial streams."""
    limit = 1152
    for attempt in range(1, 4):
        cam.set_limit_bandwidth_mode("XI_ON")
        cam.set_limit_bandwidth(limit)
        actual = int(cam.get_limit_bandwidth())
        rows = []
        cam.start_acquisition()
        try:
            for i in range(50):
                cam.get_image(img, timeout=2000)
                if i >= 5:
                    rows.append(stamp(img))
        finally:
            cam.stop_acquisition()
        report = dict(
            attempt=attempt,
            requested_mbps=limit,
            actual_mbps=actual,
            **device_rate(rows),
        )
        print("Tune", json.dumps(report), flush=True)
        fps = report["device_fps"]
        if 40 <= fps <= 50:
            return report
        limit = max(1010, min(1350, round(actual * 45 / fps)))
    raise RuntimeError(
        "XIMEA did not reach 40-50 FPS in three trials. Check Tune output."
    )


def capture(serial=None, *, auto_tune=True):
    """Yield frame ID, device microseconds, host arrival seconds and owned RAW8."""
    from ximea import xiapi

    cam = xiapi.Camera()
    cam.disable_auto_bandwidth_calculation()
    if serial:
        cam.open_device_by_SN(serial)
    else:
        cam.open_device()
    try:
        setup(cam)
        bw, mode = cam.get_limit_bandwidth(), cam.get_limit_bandwidth_mode()
        try:
            img = xiapi.Image()
            if auto_tune:
                tune(cam, img)
            else:
                cam.set_limit_bandwidth_mode("XI_ON")
                cam.set_limit_bandwidth(1152)
            cam.start_acquisition()
            try:
                while True:
                    cam.get_image(img, timeout=2000)
                    arrival = clock()
                    raw = img.get_image_data_numpy()
                    if raw.shape != (1536, 2048) or raw.dtype != np.uint8:
                        raise RuntimeError("Unexpected XIMEA format")
                    yield (*stamp(img), arrival, raw.copy())
            finally:
                cam.stop_acquisition()
        finally:
            cam.set_limit_bandwidth(bw)
            cam.set_limit_bandwidth_mode(mode)
    finally:
        cam.close_device()


def preflight(index, serial, seconds, *, auto_tune=True):
    wrist = Wrist(index)
    wrist.start()
    try:
        deadline = clock() + 10
        while wrist.latest is None and not wrist.error and clock() < deadline:
            time.sleep(0.02)
        wrist.check()
        rows = []
        ages = []
        with closing(capture(serial, auto_tune=auto_tune)) as stream:
            for frame, us, arrival, raw in stream:
                scene_rgb(raw)
                t, bgr = wrist.check()
                cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
                if not rows:
                    start = arrival
                    initial = wrist.count
                rows.append((frame, us))
                ages.append(1000 * (clock() - t))
                if arrival - start >= seconds:
                    break
            elapsed = arrival - start
            measured = device_rate(rows)
            return dict(
                measured,
                device_rate_in_range=40 <= measured["device_fps"] <= 50,
                scene_host_hz=(len(rows) - 1) / elapsed,
                wrist_host_hz=(wrist.count - initial) / elapsed,
                wrist_age_ms=stats(ages),
            )
    finally:
        wrist.stop.set()
        wrist.join(timeout=3)
        if wrist.is_alive():
            raise RuntimeError("Wrist driver did not stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Camera-only dual stream check")
    parser.add_argument("--wrist", type=int, default=0)
    parser.add_argument("--serial")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Compare against the original fixed 1152 Mbit/s setting",
    )
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("Use at least one second")
    print(
        json.dumps(
            preflight(args.wrist, args.serial, args.seconds, auto_tune=not args.fixed),
            indent=2,
        )
    )
