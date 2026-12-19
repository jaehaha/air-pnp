"""Per-frame target masks for the ACT inputs (private/flow.md "마스크 유지") and the wrist-cam grip check.

Mask rule (user): BOTH cameras show the target CUBE through the grasp and lift until the grasp verifier says
"held"; then BOTH switch to the BOWL (MaskTracker.phase "cube" -> "bowl").

  phase  camera    mask source
  cube   overview  before the close: the step-1 mask (cube doesn't move)
                   after the close:  method A, the cube silhouette projected from gripper FK
                                     (cube pose = TCP pose x the TCP->cube offset fixed at the close)
         wrist     before the close: GT segmentation (TODO: private/flow.md tracking A/B)
                   after the close:  HSV blob tracked between the fingers (WristCubeTracker, no GT)
  bowl   overview  the step-4 mask (bowl is static)
         wrist     GT segmentation (TODO); empty when the bowl is out of view (left empty)
"""
from __future__ import annotations

import cv2
import numpy as np

from perception.segment import HSVSegmenter


def mask_to_rgb(m: np.ndarray) -> np.ndarray:
    """bool HxW -> uint8 HxWx3 (0/255), the 3-channel format the ACT image backbone expects."""
    return np.repeat((np.asarray(m, bool) * 255).astype(np.uint8)[..., None], 3, axis=2)


def _resize(m, w, h):
    if m is None or m.shape == (h, w):
        return m
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def _rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class HeldCubeProjector:
    """Method A for the overview: render the held cube's silhouette from gripper FK.

    attach() at the close stores T_tcp->cube from the cube pose estimate (perceived xyz + yaw) and the TCP pose.
    Each frame: cube pose = TCP pose x T_tcp->cube -> project the 8 corners -> filled convex hull.
    No occlusion handling (the fingers cover part of the cube; the mask is the full silhouette)."""

    def __init__(self, env, camera: str, size):
        self.env, self.camera = env, camera
        self.w, self.h = size
        self.K = env.camera_intrinsics(camera, self.w, self.h)
        s = env.cfg.cubes.size / 2
        self.corners = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)])
        self.T_tc = None

    def attach(self, cube_xyz, cube_yaw):
        p_tcp, R_tcp = self.env.tcp_pose()
        R_c = _rot_z(cube_yaw)
        self.R_tc = R_tcp.T @ R_c
        self.p_tc = R_tcp.T @ (np.asarray(cube_xyz, float) - p_tcp)
        self.T_tc = True

    def mask(self) -> np.ndarray:
        p_tcp, R_tcp = self.env.tcp_pose()
        R_c, p_c = R_tcp @ self.R_tc, p_tcp + R_tcp @ self.p_tc
        pts = self.corners @ R_c.T + p_c
        T = self.env.camera_extrinsics(self.camera)
        pc = pts @ T[:3, :3].T + T[:3, 3]
        uv = (pc @ self.K.T)[:, :2] / pc[:, 2:3]
        m = np.zeros((self.h, self.w), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        return m > 0


class WristCubeTracker:
    """HSV mask of the held cube in the wrist image (no GT).

    A held cube sits between the fingers, so its image position is fixed relative to the gripper: the expected
    point is the projection of (TCP - grasp_dz along z), where the cube center is when it is in the hand.
    Each frame: HSV blobs of the cube color -> the one nearest the previous centroid (first: nearest the expected
    point). Reports mask, area, centroid, the expected point and the projected cube edge length."""

    def __init__(self, env, color: str, grasp_dz: float, size):
        p = env.cfg.perception
        self.env, self.color, self.grasp_dz = env, color, grasp_dz
        self.w, self.h = size
        # same HSV ranges / face growth as the overview segmenter, but wrist-scale areas and no merge split
        self.seg = HSVSegmenter(p.hsv, min_area=100, max_area=self.w * self.h, min_solidity=0.3,
                                expected_area_fn=None, grow_v_min=p.grow_v_min)
        self.K = env.camera_intrinsics("wrist", self.w, self.h)
        self.prev = None
        self.last = None

    def expected(self, T_wrist) -> tuple[np.ndarray, float]:
        """(u, v) of the in-hand cube center and its projected edge length [px]."""
        tcp, _ = self.env.tcp_pose()
        c = tcp - np.array([0.0, 0.0, self.grasp_dz])          # gripper points down while lifting
        pc = T_wrist[:3, :3] @ c + T_wrist[:3, 3]
        uv = (self.K @ pc)[:2] / pc[2]
        return uv, float(self.K[0, 0] * self.env.cfg.cubes.size / pc[2])

    def update(self, rgb_wrist: np.ndarray, T_wrist) -> dict:
        uv_exp, side = self.expected(T_wrist)
        inst = self.seg.segment(rgb_wrist, self.color)
        out = {"mask": np.zeros((self.h, self.w), bool), "area": 0, "centroid": None, "uv_expected": uv_exp,
               "dist_px": None, "side_px": side, "n_blobs": len(inst)}
        if inst:
            ref = self.prev if self.prev is not None else uv_exp
            b = min(inst, key=lambda i: np.linalg.norm(i.centroid - ref))
            self.prev = b.centroid
            out.update(mask=b.mask, area=int(b.area), centroid=b.centroid,
                       dist_px=float(np.linalg.norm(b.centroid - uv_exp)))
        self.last = out
        return out


class MaskTracker:
    """tracker = MaskTracker(env, size)
    tracker.set_cube(ov_mask, xyz, yaw, cube_id, color)   # step 1  -> phase "cube"
    tracker.on_close()                                    # gripper closed: start method A + wrist HSV tracking
    tracker.set_bowl(ov_mask, center)                     # step 4
    tracker.switch_to_bowl()                              # verifier said "held" -> phase "bowl"
    ov_mask, wr_mask = tracker.update(rgb_overview, rgb_wrist, T_wrist)
    """

    def __init__(self, env, size=None, grasp_dz: float = 0.008):
        self.env = env
        self.w, self.h = size or (env.cfg.render.width, env.cfg.render.height)
        self.grasp_dz = grasp_dz
        self.phase = "cube"
        self.bowl_ov = None

    def set_cube(self, ov_mask, xyz, yaw, cube_id: int, color: str):
        self.phase = "cube"
        self.cube_ov = _resize(np.asarray(ov_mask, bool), self.w, self.h)
        self.cube_xyz, self.cube_yaw, self.cube_id, self.color = np.asarray(xyz, float), yaw, cube_id, color
        self.closed = False
        self.ov_proj = HeldCubeProjector(self.env, "overview", (self.w, self.h))
        self.wr_cube = WristCubeTracker(self.env, color, self.grasp_dz, (self.w, self.h))
        self._wr_prev = np.zeros((self.h, self.w), bool)

    def on_close(self):
        """Gripper closed on the cube: fix the TCP->cube offset for method A."""
        if not self.closed:
            self.ov_proj.attach(self.cube_xyz, self.cube_yaw)
            self.closed = True

    def set_bowl(self, ov_mask, center):
        self.bowl_ov = _resize(np.asarray(ov_mask, bool), self.w, self.h)
        self.bowl_center = center

    def switch_to_bowl(self):
        if self.bowl_ov is None:
            raise RuntimeError("switch_to_bowl() before set_bowl()")
        self.phase = "bowl"

    def overview_mask(self) -> np.ndarray:
        if self.phase == "bowl":
            return self.bowl_ov
        return self.ov_proj.mask() if self.closed else self.cube_ov

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        ov = self.overview_mask()
        if self.phase == "bowl":
            wr = self.env.bowl_mask("wrist", self.w, self.h)     # TODO(flow A/B): GT stub; may be empty -> left empty
        elif self.closed:
            wr = self.wr_cube.update(rgb_wrist, T_wrist)["mask"]
        else:
            wr = self.env.cube_mask(self.cube_id, "wrist", self.w, self.h)   # TODO(flow A/B): GT stub
            if not wr.any():                                     # fully occluded -> keep the previous mask
                wr = self._wr_prev
            self._wr_prev = wr
        return ov, wr
