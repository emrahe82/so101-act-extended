"""Shadow-only C270 recovery. No robot or policy dependencies."""

import multiprocessing as mp
import threading
from contextlib import contextmanager
from time import perf_counter as clock

import numpy as np

SHAPE = (480, 640, 3)


def capture(index, buf, stamp, lock, quit_flag):
    from .cameras import Wrist

    camera = Wrist(index)
    camera.start()
    image = np.frombuffer(buf, np.uint8).reshape(SHAPE)
    try:
        while not quit_flag.value:
            camera.join(0.005)
            if not camera.is_alive():
                print(f"[C270] capture ended: {camera.error}", flush=True)
                return
            current = camera.latest
            if current and current[0] != stamp.value:
                with lock:
                    image[:] = current[1]
                    stamp.value = current[0]
    finally:
        camera.stop.set()
        camera.join(0.5)


class RecoveringWrist(threading.Thread):
    def __init__(self, index, target=capture):
        super().__init__(daemon=True)
        self.index = index
        self.target = target
        self.stop = threading.Event()
        self.latest = None
        self.error = "starting"
        self.attempt = 0

    def run(self):
        ctx = mp.get_context("spawn")
        while not self.stop.is_set():
            self.attempt += 1
            self.latest = None
            self.error = "opening"
            buf = ctx.RawArray("B", 480 * 640 * 3)
            stamp = ctx.RawValue("d", 0)
            lock = ctx.Lock()
            quit_flag = ctx.RawValue("b", 0)
            proc = ctx.Process(
                target=self.target,
                args=(self.index, buf, stamp, lock, quit_flag),
                daemon=True,
            )
            print(
                f"[C270] opening DirectShow index {self.index}, attempt {self.attempt}",
                flush=True,
            )
            proc.start()
            start = clock()
            last = 0
            try:
                while not self.stop.wait(0.008):
                    if not proc.is_alive():
                        self.error = "capture exited"
                        break
                    if lock.acquire(timeout=0.02):
                        try:
                            if stamp.value > last:
                                last = stamp.value
                                self.latest = (
                                    last,
                                    np.frombuffer(buf, np.uint8).reshape(SHAPE).copy(),
                                )
                                self.error = None
                        finally:
                            lock.release()
                    age = clock() - (last or start)
                    if age > (2 if last else 12):
                        self.error = f"no new frame for {age:.1f}s"
                        break
            finally:
                quit_flag.value = 1
                proc.join(1)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(2)
            if proc.is_alive():
                self.error = "camera process stuck"
                print(
                    "[C270] previous process still active, no duplicate open",
                    flush=True,
                )
                return
            if not self.stop.is_set():
                print(f"[C270] {self.error}, reopening in 1s", flush=True)
                self.stop.wait(1)


@contextmanager
def streams(args):
    from .collect import Scene

    x = Scene(args.serial)
    w = RecoveringWrist(args.wrist)
    w.start()
    try:
        w.stop.wait(0.5)
        x.start()
        end = clock() + 45
        while x.latest is None:
            if x.error:
                raise x.error
            if clock() > end:
                raise TimeoutError("XIMEA startup")
            w.stop.wait(0.02)
        yield x, w
    finally:
        w.stop.set()
        x.stop.set()
        if x.ident is not None:
            x.join(8)
        w.join(4)
