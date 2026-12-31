"""SO101 table check. Camera only. No motor access or calibration writes."""

import cv2 as cv
import numpy as np

A = cv.aruco
D = A.getPredefinedDictionary(A.DICT_4X4_50)
par = A.DetectorParameters()
par.cornerRefinementMethod = A.CORNER_REFINE_SUBPIX
det = A.ArucoDetector(D, par)
K = np.array(
    [
        [1748.5022349274784, 0, 1043.114084664783],
        [0, 1750.1962323307753, 764.0658655298374],
        [0, 0, 1.0],
    ]
)
dist = np.array(
    [
        -0.21207958963713,
        0.1235932697617,
        -0.0012673000378,
        0.000421635539,
        0.012888535329,
    ]
)
obj = np.float64([[-25, -25, 0], [25, -25, 0], [25, 25, 0], [-25, 25, 0]])
sq = np.float32([[0, 0], [119, 0], [119, 119], [0, 119]])


def marker(i):
    return A.generateImageMarker(D, i, 120)


def detect(gray):
    if gray.shape != (1536, 2048):
        raise ValueError("Use native 2048x1536 grayscale")
    corners, ids, _ = det.detectMarkers(gray)
    return (
        {}
        if ids is None
        else {
            int(i): q.reshape(4, 2).astype(float)
            for i, q in zip(ids.ravel(), corners)
            if 0 <= i < 4 and np.count_nonzero(ids == i) == 1
        }
    )


def rms(err):
    return float(np.mean(np.sum(err**2, axis=-1)) ** 0.5)
