"""FK / IK for the end effector (TCP site) using MuJoCo kinematics on a scratch MjData.

IK target = TCP position + gripper approach axis pointing straight down (-z),
optionally plus a gripper yaw (only achievable on robots with a wrist roll joint;
on the 4-DOF OpenMANIPULATOR-X the yaw is fixed by joint1 = atan2(y, x)).
"""
from __future__ import annotations

from dataclasses import dataclass

from .lazy_mujoco import mujoco          # imported on first use (sim only)
import numpy as np

DOWN = np.array([0.0, 0.0, -1.0])


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    pos_err: float      # [m]
    ang_err: float      # [rad] approach-axis error (and yaw error if requested)
    iters: int


class Kinematics:
    def __init__(self, model: mujoco.MjModel, arm_joints: list[str], site: str = "tcp",
                 approach_axis=(1, 0, 0), closing_axis=(0, 1, 0), joint_limits: dict | None = None,
                 base_pos=(0.0, 0.0, 0.0), base_yaw: float = 0.0):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        self.jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in arm_joints]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jids])
        lo = model.jnt_range[self.jids, 0].copy()
        hi = model.jnt_range[self.jids, 1].copy()
        for k, name in enumerate(arm_joints):
            if joint_limits and name in joint_limits:
                lo[k], hi[k] = joint_limits[name]
        self.lo, self.hi = lo, hi
        self.base_pos = np.asarray(base_pos, float)
        self.base_yaw = float(base_yaw)
        # site frame = tcp_body frame (site has identity orientation)
        self.a_loc = np.asarray(approach_axis, float)
        self.c_loc = np.asarray(closing_axis, float)

    # ------------------------------------------------------------------ FK
    def _set(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Returns (tcp position (3,), tcp rotation matrix (3,3)) in world/base frame."""
        self._set(np.asarray(q, float))
        return self.d.site_xpos[self.site_id].copy(), self.d.site_xmat[self.site_id].reshape(3, 3).copy()

    def yaw(self, q) -> float:
        """Gripper yaw = angle of the finger closing axis in the xy-plane (rad), as used by ik(yaw=...)."""
        _, R = self.fk(q)
        c = R @ self.c_loc
        return float(np.arctan2(c[1], c[0]))

    # ------------------------------------------------------------------ IK
    def ik(self, target_pos, yaw: float | None = None, q_init=None, max_iters: int = 200,
           pos_tol: float = 1e-3, ang_tol: float = 1e-2, damping: float = 1e-3,
           restarts: int = 6, rng: np.random.Generator | None = None) -> IKResult:
        """Damped-least-squares IK. yaw = angle of the finger closing axis in the xy-plane (rad)."""
        target_pos = np.asarray(target_pos, float)
        rng = rng or np.random.default_rng(0)
        seeds = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, float))
        mid = np.clip(np.zeros(len(self.jids)), self.lo, self.hi)
        rel = target_pos - self.base_pos
        mid[0] = (np.arctan2(rel[1], rel[0]) - self.base_yaw + np.pi) % (2 * np.pi) - np.pi  # joint1 towards target
        seeds.append(mid)
        for _ in range(restarts):
            s = rng.uniform(np.maximum(self.lo, -1.6), np.minimum(self.hi, 1.6))
            s[0] = mid[0]
            seeds.append(s)
        best = None
        for s in seeds:
            r = self._solve(s, target_pos, yaw, max_iters, pos_tol, ang_tol, damping)
            if r.success:
                return r
            if best is None or r.pos_err + 0.05 * r.ang_err < best.pos_err + 0.05 * best.ang_err:
                best = r
        return best

    def _errors(self, target_pos, yaw):
        R = self.d.site_xmat[self.site_id].reshape(3, 3)
        a = R @ self.a_loc
        e_pos = target_pos - self.d.site_xpos[self.site_id]
        e_ang = np.cross(a, DOWN)                    # rotate approach axis towards -z
        if yaw is not None:
            c = R @ self.c_loc
            c_des = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            # parallel-jaw symmetry: closing axis is equivalent under 180 deg flip
            if c @ c_des < 0:
                c_des = -c_des
            e_ang = e_ang + np.cross(c, c_des)
        return e_pos, e_ang, a

    def _solve(self, q0, target_pos, yaw, max_iters, pos_tol, ang_tol, damping) -> IKResult:
        q = np.clip(q0.copy(), self.lo, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        w_ang = 0.3   # weight of orientation error vs position (m vs rad)
        for it in range(max_iters):
            self._set(q)
            e_pos, e_ang, a = self._errors(target_pos, yaw)
            pe, ae = np.linalg.norm(e_pos), np.linalg.norm(e_ang)
            if pe < pos_tol and ae < ang_tol:
                return IKResult(q, True, pe, ae, it)
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site_id)
            Jp = jp[:, self.dadr]
            Jr = jr[:, self.dadr]
            if yaw is None:
                # don't constrain rotation about the approach axis
                P = np.eye(3) - np.outer(a, a)
                Jr = P @ Jr
            J = np.vstack([Jp, w_ang * Jr])
            e = np.concatenate([e_pos, w_ang * e_ang])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.lo, self.hi)
        self._set(q)
        e_pos, e_ang, _ = self._errors(target_pos, yaw)
        pe, ae = np.linalg.norm(e_pos), np.linalg.norm(e_ang)
        return IKResult(q, pe < pos_tol and ae < ang_tol, pe, ae, max_iters)
