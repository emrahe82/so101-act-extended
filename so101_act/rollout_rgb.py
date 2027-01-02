from contextlib import contextmanager
import time
import numpy as np

def fresh_pair(x, w, discard, clock=time.perf_counter, pause=time.sleep):
    start = clock()
    delayed = set()
    while True:
        scene, wrist = x.latest, w.latest
        t = clock()
        dx = t - scene[2] if scene else float("inf")
        dw = t - wrist[0] if wrist else float("inf")
        if (x.error or w.error or not scene or not wrist or
                dx > .200 or dw > .250 or t - start > .100):
            raise RuntimeError(f"Camera stale or lost | XIMEA {dx*1000:.1f} ms error={x.error} | "
                               f"Wrist {dw*1000:.1f} ms error={w.error} | wait {(t-start)*1000:.1f} ms")
        if dx <= .100 and dw <= .150:
            if delayed:
                discard()
                print(f"{'+'.join(sorted(delayed))} recovered after {(t-start)*1000:.1f} ms | ACT queue cleared", flush=True)
            return scene[2], scene[3], wrist
        if dx > .100:
            delayed.add('XIMEA')
        if dw > .150:
            delayed.add('C270')
        pause(.002)


@contextmanager
def cameras(args, discard):
    if args.check:
        black = np.zeros((480, 640, 3), np.uint8)
        yield lambda: (black, black, time.perf_counter())
        return
    from .shadow_camera import streams
    from .collect import white_balance
    from .cameras import scene_rgb

    with streams(args) as (x, w):
        gains = []
        last = None
        end = time.perf_counter() + 15
        while len(gains) < 12 or not w.latest or w.error:
            if x.error or time.perf_counter() > end:
                raise RuntimeError(f"Camera startup failed: {x.error}, {w.error}")
            fid, _, _, raw = x.latest
            if fid != last and len(gains) < 12:
                g = white_balance(scene_rgb(raw, gamma=1, brightness=1))
                if g is not None:
                    gains.append(g)
                last = fid
            time.sleep(0.005)
        balance = np.median(gains, axis=0)

        def read():
            ts, raw, wrist = fresh_pair(x, w, discard)
            return (
                scene_rgb(raw, balance),
                wrist[1][:, :, ::-1].copy(),
                min(ts, wrist[0]),
            )

        read()
        yield read


