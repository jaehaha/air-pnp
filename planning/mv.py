"""mv-to-cube end pose (= ACT-grasp start pose) and the wrist-camera done check. Shared by the mv-to-cube recorder
(scripts/record_demos.py --policy mv) and the grasp recorder, so the grasp start distribution is exactly the mv-to-cube
end distribution.

    from planning.mv import MvEndRanges, sample_mv_end_pose, wrist_done
    e = sample_mv_end_pose(env, target_xyz, rng)        # dict: q, tcp, yaw, params, predicted pixel, ok
    d = wrist_done(wrist_mask)                          # dict: done, du, dv (fraction of W/H), area, clipped

End pose: gripper pointing straight down (the IK has no pitch control -> no pitch variation), wrist roll = neutral +
U(+-roll), TCP height = cube top + U(h), and the TCP xy chosen so that the target cube CENTER projects into the wrist
image at (center + U(+-offset) * (W, H)). Solved in closed form along the camera ray (the camera is rigid on the TCP
body; with the gripper down its orientation depends only on the yaw), refined by IK + FK (3 iterations).

Done check (wrist camera, target mask at any resolution):
    area >= DONE_MIN_AREA_FRAC * W * H,  mask not touching the image border (DONE_BORDER_PX, "fully visible"),
    |centroid - center| <= DONE_WINDOW * (W, H) in both axes.
The sampler's offset range (0.07) sits inside the done window (0.10), leaving margin for the finger occlusion / the
perceived-vs-GT cube position, so every sampled end pose passes the done check (verified on the rendered GT mask).
"""
from __future__ import annotations

from dataclasses import dataclass

from .lazy_mujoco import mujoco          # imported on first use (sim only)
import numpy as np

from . import motions as M

DONE_WINDOW = 0.10            # |du| <= 0.10 W and |dv| <= 0.10 H (centroid offset from the image center)
DONE_MIN_AREA_FRAC = 0.005    # mask area >= 0.5 % of the image (640x480: 1536 px; 320x240: 384 px)
DONE_BORDER_PX = 2            # (at 640x480, scaled) mask must not touch the border = cube fully visible


@dataclass
class MvEndRanges:
    height: tuple = (0.04, 0.09)        # TCP above the cube top [m] (grasp pre-grasp was a fixed 0.06)
    roll_deg: float = 15.0              # wrist roll = neutral +- this [deg]
    offset: float = 0.07                # desired cube-center pixel offset, +- fraction of W and H (done window 0.10)
    tries: int = 20                     # re-draws if IK fails / the prediction leaves the window


def wrist_done(mask: np.ndarray, window: float = DONE_WINDOW) -> dict:
    """Done check on a wrist-camera target mask (bool HxW). window: DONE_WINDOW (v1 data / grasp_v3) or
    DONE_WINDOW_RUNTIME (mv v2)."""
    h, w = mask.shape
    area = int(mask.sum())
    out = {"done": False, "du": None, "dv": None, "area": area, "area_frac": area / (w * h), "clipped": None}
    if area == 0:
        return out
    b = max(1, int(round(DONE_BORDER_PX * w / 640)))
    clipped = bool(mask[:b].any() or mask[-b:].any() or mask[:, :b].any() or mask[:, -b:].any())
    ys, xs = np.nonzero(mask)
    du, dv = (xs.mean() + 0.5) / w - 0.5, (ys.mean() + 0.5) / h - 0.5
    out.update(du=float(du), dv=float(dv), clipped=clipped,
               done=bool(area >= DONE_MIN_AREA_FRAC * w * h and not clipped
                         and abs(du) <= window and abs(dv) <= window))
    return out


class _WristFK:
    """Wrist-camera pose for arbitrary arm joints, on a scratch MjData (env.data untouched)."""

    def __init__(self, env):
        self.env, self.d = env, mujoco.MjData(env.model)
        self.cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        self.K = env.camera_intrinsics("wrist")
        self.W, self.H = env.cfg.render.width, env.cfg.render.height

    def cam(self, q):
        d = self.d
        d.qpos[:] = self.env.data.qpos
        d.qpos[self.env.arm_qadr] = q
        mujoco.mj_kinematics(self.env.model, d)
        mujoco.mj_comPos(self.env.model, d)
        mujoco.mj_camlight(self.env.model, d)          # camera poses (not set by mj_kinematics)
        R_wc = d.cam_xmat[self.cid].reshape(3, 3) @ np.diag([1, -1, -1])     # opencv camera axes in world
        return d.cam_xpos[self.cid].copy(), R_wc

    def project(self, q, p):
        c, R = self.cam(q)
        pc = R.T @ (np.asarray(p, float) - c)
        uv = (self.K @ pc)[:2] / pc[2]
        return uv, pc[2]


def solve_centered_pose(env, target_xyz, height: float, yaw: float, px_target, fk: _WristFK | None = None,
                        iters: int = 3):
    """TCP xy (z = cube top + height, gripper down, given yaw) so that target_xyz projects to px_target.
    Returns (q, tcp, predicted_px, ok)."""
    fk = fk or _WristFK(env)
    c = np.asarray(target_xyz, float)
    z = c[2] + env.cfg.cubes.size / 2 + height
    p = np.array([c[0], c[1], z])
    q_seed = M.neutral_q(env, p)
    ray_c = np.linalg.inv(fk.K) @ np.array([px_target[0], px_target[1], 1.0])
    ok, q, uv = False, None, None
    for _ in range(iters):
        r = env.ik(p, yaw=yaw, q_init=q_seed)
        if not r.success:
            return None, p, None, False
        q = np.asarray(r.q, float)
        cam, R = fk.cam(q)
        d = R @ ray_c                                   # desired viewing ray in world
        s = (c[2] - cam[2]) / d[2]                      # camera height stays (tied to the TCP height)
        cam_new = c - s * d
        p = p + np.array([cam_new[0] - cam[0], cam_new[1] - cam[1], 0.0])
        q_seed = q
    r = env.ik(p, yaw=yaw, q_init=q_seed)
    if not r.success:
        return None, p, None, False
    q = np.asarray(r.q, float)
    uv, depth = fk.project(q, c)
    ok = bool(depth > 0 and np.all(np.abs(uv - np.asarray(px_target)) < 2.0))
    return q, p, uv, ok


def sample_mv_end_pose(env, target_xyz, rng, R: MvEndRanges | None = None) -> dict | None:
    """Random end pose meeting the done window (predicted from geometry; check the rendered mask with wrist_done).
    target_xyz = the PERCEIVED cube center (what the runtime knows). Returns None if no pose was found."""
    R = R or MvEndRanges()
    fk = _WristFK(env)
    W, H = fk.W, fk.H
    for k in range(R.tries):
        h = float(rng.uniform(*R.height))
        droll = float(np.radians(rng.uniform(-R.roll_deg, R.roll_deg)))
        off = rng.uniform(-R.offset, R.offset, size=2)
        c = np.asarray(target_xyz, float)
        p0 = np.array([c[0], c[1], c[2] + env.cfg.cubes.size / 2 + h])
        q_n = M.neutral_q(env, p0)
        yaw = env.kin.yaw(q_n) + droll                  # neutral roll + offset (no cube-yaw alignment)
        px = np.array([W * (0.5 + off[0]), H * (0.5 + off[1])])
        q, p, uv, ok = solve_centered_pose(env, c, h, yaw, px, fk)
        if not ok:
            continue
        roll = float(q[4] - q_n[4]) if q is not None else None
        return {"q": q, "tcp": p, "yaw": float(yaw), "neutral_yaw": float(env.kin.yaw(q_n)),
                "height": h, "roll_offset_deg": float(np.degrees(droll)), "roll_joint_deg": float(np.degrees(q[4])),
                "px_target": px.tolist(), "px_offset": off.tolist(), "px_pred": uv.tolist(), "tries": k + 1}
    return None


# ====================================================================== mv-to-cube v2 (deterministic end, feedback expert)
DONE_WINDOW_RUNTIME = 0.15    # v2 runtime done window (wrist_done(mask, window=DONE_WINDOW_RUNTIME)); DONE_WINDOW unchanged
MV2_HEIGHT = 0.067            # fixed end height: TCP above the cube top [m]
MV2_LEAD = 0.06               # feedback expert: action = q + lead along (q_goal - q) (-> ~0.9 rad/s), = q_goal when closer
MV2_CONV_TOL = 0.015          # converged when max|q_goal - q| < this [rad] (steady-state servo sag ~0.01)
MV2_LIFT_Z = 0.08             # lift-first: while TCP z < this and TCP xy farther than MV2_LIFT_R from the target ...
MV2_LIFT_R = 0.06             # ... the goal is the lift pose (current pan/roll, home shoulder/elbow/wrist)


def mv_end_pose_fixed(env, target_xyz, height: float = MV2_HEIGHT) -> dict | None:
    """v2 end pose: target cube centered in the wrist image, fixed height, exactly neutral roll (deterministic)."""
    c = np.asarray(target_xyz, float)
    p0 = np.array([c[0], c[1], c[2] + env.cfg.cubes.size / 2 + height])
    q_n = M.neutral_q(env, p0)
    yaw = float(env.kin.yaw(q_n))
    fk = _WristFK(env)
    q, p, uv, ok = solve_centered_pose(env, c, height, yaw, [fk.W / 2, fk.H / 2], fk)
    if not ok:
        return None
    return {"q": q, "tcp": p, "yaw": yaw, "neutral_yaw": yaw, "height": height, "roll_offset_deg": 0.0,
            "roll_joint_deg": float(np.degrees(q[4])), "px_target": [fk.W / 2, fk.H / 2], "px_offset": [0.0, 0.0],
            "px_pred": uv.tolist()}


def mv_feedback_action(env, q, q_goal, target_xyz, lead: float = MV2_LEAD) -> tuple[np.ndarray, str]:
    """Stateless expert: next arm target from the measured joints only. Returns (q_target (5,), phase)."""
    q, g = np.asarray(q, float), np.asarray(q_goal, float)
    tcp = env.kin.fk(q)[0]
    phase = "move"
    if tcp[2] < MV2_LIFT_Z and np.linalg.norm(tcp[:2] - np.asarray(target_xyz)[:2]) > MV2_LIFT_R:
        g = np.r_[q[0], env.home_q[1:4], q[4]]
        phase = "via_lift"
    e = g - q
    E = float(np.abs(e).max())
    return (g.copy() if E <= lead else q + e * (lead / E)), phase


# ====================================================================== runtime (no GT) wrist target mask + done check
class WristTargetMask:
    """Runtime wrist-camera mask of the target cube (no GT): HSV blobs of the target color (same ranges / face growth
    as the overview segmenter, wrist-scale areas), keep the blob nearest the projection of the PERCEIVED target center,
    gated to within max(3 cube edges, 0.15 W) of it (else empty: target not in view / another cube). Stateless.

        wm = WristTargetMask(env, color, xyz, size=(W, H))       # xyz = perceived target (step-1 overview)
        m = wm.mask(rgb_wrist, env.camera_extrinsics("wrist"))   # bool (H, W)
        d = wrist_done(m, DONE_WINDOW_RUNTIME)"""

    def __init__(self, env, color: str, target_xyz, size=None):
        from perception.segment import HSVSegmenter
        p = env.cfg.perception
        self.w, self.h = size or (env.cfg.render.width, env.cfg.render.height)
        self.color, self.xyz = color, np.asarray(target_xyz, float)
        self.size = env.cfg.cubes.size
        self.seg = HSVSegmenter(p.hsv, min_area=max(10, int(100 * self.w * self.h / (640 * 480))),
                                max_area=self.w * self.h, min_solidity=0.3, expected_area_fn=None,
                                grow_v_min=p.grow_v_min)
        self.K = env.camera_intrinsics("wrist", self.w, self.h)
        self.last = None

    def expected(self, T_wrist):
        pc = T_wrist[:3, :3] @ self.xyz + T_wrist[:3, 3]
        if pc[2] <= 1e-3:
            return None, None
        return (self.K @ pc)[:2] / pc[2], float(self.K[0, 0] * self.size / pc[2])

    def mask(self, rgb_wrist: np.ndarray, T_wrist) -> np.ndarray:
        uv, side = self.expected(T_wrist)
        out = np.zeros((self.h, self.w), bool)
        self.last = {"uv_expected": uv, "dist_px": None, "n_blobs": 0}
        if uv is None:
            return out
        inst = self.seg.segment(rgb_wrist, self.color)
        self.last["n_blobs"] = len(inst)
        if not inst:
            return out
        b = min(inst, key=lambda i: np.linalg.norm(i.centroid - uv))
        dist = float(np.linalg.norm(b.centroid - uv))
        self.last["dist_px"] = dist
        return b.mask if dist <= max(3 * side, 0.15 * self.w) else out


def wrist_done_runtime(wm: WristTargetMask, rgb_wrist, T_wrist, window: float = DONE_WINDOW_RUNTIME) -> dict:
    """Runtime done check (no GT): wrist_done on the WristTargetMask."""
    d = wrist_done(wm.mask(rgb_wrist, T_wrist), window)
    d["dist_px"] = wm.last["dist_px"]
    return d
