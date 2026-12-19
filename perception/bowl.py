"""Bowl center from its overview mask: fit the projected silhouette of the known bowl shape (no GT).

The bowl's outer surface is a frustum (rim circle at z = height, bottom circle at z = 0), so its image silhouette is
the convex hull of the two projected circles. We search the bowl center (x, y) on the table that maximizes the IoU
between that silhouette and the mask (coarse-to-fine pattern search, rendered at 4x sub-pixel resolution).
"""
from __future__ import annotations

import cv2
import numpy as np

from .select import project


def bowl_silhouette(xy, K, T, top_r: float, bottom_r: float, height: float, crop, n: int = 48, ss: int = 4):
    """Boolean silhouette of a bowl centered at xy, inside crop = (x0, y0, x1, y1) pixels."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.vstack([np.c_[xy[0] + top_r * np.cos(a), xy[1] + top_r * np.sin(a), np.full(n, height)],
                     np.c_[xy[0] + bottom_r * np.cos(a), xy[1] + bottom_r * np.sin(a), np.zeros(n)]])
    uv = project(pts, K, T)
    x0, y0, x1, y1 = crop
    big = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    cv2.fillConvexPoly(big, cv2.convexHull(np.round((uv - [x0, y0] + 0.5) * ss - 0.5).astype(np.int32)), 1)
    return cv2.resize(big.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 0.5


def fit_bowl_center(mask, K, T, top_r: float, bottom_r: float, height: float, xy0) -> tuple[np.ndarray, float]:
    """(xy, iou): bowl center on the table whose projected silhouette best matches `mask`; xy0 = initial guess."""
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    crop = (max(xs.min() - 15, 0), max(ys.min() - 15, 0), min(xs.max() + 16, W), min(ys.max() + 16, H))
    mc = mask[crop[1]:crop[3], crop[0]:crop[2]]

    def iou(xy):
        s = bowl_silhouette(xy, K, T, top_r, bottom_r, height, crop)
        return (s & mc).sum() / max((s | mc).sum(), 1)

    best = np.asarray(xy0, float)[:2].copy()
    bi = iou(best)
    for step in (0.004, 0.002, 0.001, 0.0005, 0.00025):
        improved = True
        while improved:
            improved = False
            for d in ((step, 0), (-step, 0), (0, step), (0, -step)):
                v = iou(best + d)
                if v > bi:
                    best, bi, improved = best + d, v, True
    return best, float(bi)
