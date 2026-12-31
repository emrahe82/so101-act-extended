import cv2 as cv
import numpy as np

from . import cuco as c

C = c.CORNERS
rot = np.array([cv.findHomography(C, np.roll(C, -k, axis=0), 0)[0] for k in range(5)])
points = np.vstack([C, c.RING, c.SAMPLE.reshape(-1, 2)])
P = np.stack([c.project(points, R) for R in rot])
idx = (np.arange(5)[:, None] + np.arange(5)) % 5


def fast(gray, q):
    if cv.contourArea(q, oriented=True) < 0:
        q = q[::-1].copy()
    H = cv.findHomography(C, q, 0)[0]
    if H is None or not np.isfinite(H).all():
        return
    b = c.project(P, H).reshape(5, -1, 2)
    edge = np.linalg.norm(q - q[[1, 2, 3, 4, 0]], axis=1)
    e = np.linalg.norm(b[:, :5] - q[idx], axis=2)
    keep = e.max(axis=1) <= max(1.5, 0.075 * edge.min())
    if not keep.any():
        return
    h, w = gray.shape
    pts = b[:, 5:]
    keep &= (
        (pts.min((1, 2)) >= 1)
        & (pts[:, :, 0].max(1) < w - 1)
        & (pts[:, :, 1].max(1) < h - 1)
    )
    if not keep.any():
        return
    ids = np.flatnonzero(keep)
    px = cv.remap(gray, pts[keep], None, cv.INTER_LINEAR)
    ring = px[:, :5]
    val = np.median(px[:, 5:].reshape(len(ids), 20, -1), axis=2)
    black = np.median(ring, axis=1)
    white = val.max(1)
    t = (black + white) * 0.5
    valid = (white - black >= 35) & ((ring > t[:, None]).sum(1) <= 1)
    winners = []
    for i in np.flatnonzero(valid):
        code = val[i] > t[i]
        tag = c.CODEBOOK.get(tuple(code))
        if tag is None or val[i, code].min() - float(val[i, ~code].max()) < 20:
            continue
        k = ids[i]
        v = q[idx[k]]
        exact = cv.findHomography(C, v, 0)[0]
        if exact is None:
            continue
        err = np.linalg.norm(c.project(C, exact) - v, axis=1)
        winners.append((tag, v, edge[idx[k]], float(err.mean())))
    return winners[0] if len(winners) == 1 else None
