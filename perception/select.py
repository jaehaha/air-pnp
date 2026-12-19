"""Target selection rules and mask -> 3D (camera ray intersected with a horizontal plane)."""
from __future__ import annotations

import numpy as np

from .segment import Instance

RULES = ("farthest", "nearest")


def select_target(instances: list[Instance], rule: str = "farthest", valid=None, cam_dist=None) -> int | None:
    """Index of the target instance among `valid` ones (default: all); None if no valid instance.
    Ranking: by mask area (farthest = smallest, nearest = largest), or by estimated camera distance if
    `cam_dist` (per-instance distance from the camera to its mask->3D point) is given."""
    if rule not in RULES:
        raise ValueError(f"unknown select_rule {rule!r}; use one of {RULES}")
    idx = [i for i in range(len(instances)) if (valid is None or valid[i])
           and (cam_dist is None or cam_dist[i] is not None)]
    if not idx:
        return None
    key = (lambda i: -cam_dist[i]) if cam_dist is not None else (lambda i: instances[i].area)
    return min(idx, key=key) if rule == "farthest" else max(idx, key=key)


def pixel_ray(uv, K: np.ndarray, T_cam_world: np.ndarray):
    """World-frame ray (origin, unit direction) through pixel uv. T is world->camera (OpenCV convention)."""
    R, t = T_cam_world[:3, :3], T_cam_world[:3, 3]
    d_cam = np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
    origin = -R.T @ t
    d = R.T @ d_cam
    return origin, d / np.linalg.norm(d)


def ray_plane_z(uv, K, T_cam_world, plane_z: float) -> np.ndarray | None:
    """3D point where the ray through pixel uv hits the plane z = plane_z (None if parallel/behind)."""
    o, d = pixel_ray(uv, K, T_cam_world)
    if abs(d[2]) < 1e-9:
        return None
    s = (plane_z - o[2]) / d[2]
    return o + s * d if s > 0 else None


def project(points, K, T_cam_world) -> np.ndarray:
    """(N,3) world points -> (N,2) pixels."""
    p = np.atleast_2d(points) @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    uv = p @ K.T
    return uv[:, :2] / uv[:, 2:3]


def expected_cube_area_fn(K, T_cam_world, cube_size: float, plane_z: float):
    """(u, v) -> approx. projected area [px] of one cube whose mask centroid is at (u, v)."""
    import cv2
    a = cube_size

    def fn(uv):
        c = ray_plane_z(uv, K, T_cam_world, plane_z)
        if c is None:
            return None
        corners = np.array([[c[0] + sx * a / 2, c[1] + sy * a / 2, z]
                            for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, a)])
        uv_c = project(corners, K, T_cam_world).astype(np.float32)
        return float(cv2.contourArea(cv2.convexHull(uv_c)))
    return fn
