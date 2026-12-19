"""place v2 expert core (genius design review, user-approved): stateless Cartesian feedback toward the release pose,
open as soon as the held cube is over the bowl within tolerance, short deterministic dwells.

    from planning import place2 as P2
    a = P2.feedback_action(env, q, cube_xyz, bowl_center_xy)      # -> Action(q_target, grip, phase, at_goal)

Release pose (review #2): the TCP place pose over the PERCEIVED bowl center (env.bowl_place_pos: rim +
bowl.place_height) + a constant NOMINAL_OFFSET; no GT grip offset (unobservable). Gripper down, wrist roll kept.
Feedback: every control step, from the MEASURED joints only (no plan, no time index): next TCP point = current TCP +
(release TCP - current TCP) capped at SPEED * dt, solved by IK (nearest branch, joint step capped).
Open: at_goal = TCP xy within OPEN_TOL_XY of the release target AND within OPEN_TOL_Z of its height. The caller
(recorder / scripted runner) holds DWELL_FRAMES at at_goal, then commands open and keeps the arm still.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEED = 0.15            # TCP speed toward the release pose [m/s] (0.5 cm per 30 Hz step)
NOMINAL_OFFSET = np.zeros(3)   # constant TCP offset from the place pose (held cube ~centered under the TCP)
OPEN_TOL_XY = 0.015     # TCP within this xy distance of the release target -> at goal [m]
OPEN_TOL_Z = 0.01       # TCP within this of the release height [m]
DWELL_FRAMES = 3        # fixed hold at the goal before the open command (deterministic, short)
MAX_JOINT_STEP = 0.06  # per-joint cap on one step's target change [rad] (record_demos MAX_JOINT_JUMP = 0.1)
OPEN_HOLD_MIN = 20      # after the open command: hold open at least this many frames, then until the cube settles


@dataclass
class Action:
    q_target: np.ndarray    # (5,) arm joint targets
    p_target: np.ndarray    # (3,) TCP point that was solved for
    at_goal: bool
    dist_xy: float          # cube center to the bowl center [m]
    dz: float               # TCP z - release z [m]
    ik_ok: bool


def release_tcp(env, bowl_xy) -> np.ndarray:
    """TCP release target: the place pose over the perceived bowl center + the constant NOMINAL_OFFSET (review #2:
    no GT grip offset; it is not observable and ~0 in the scripted grasps -> it would only add label noise)."""
    return env.bowl_place_pos(np.asarray(bowl_xy, float)[:2]) + NOMINAL_OFFSET


def feedback_action(env, q, bowl_xy, speed: float = SPEED) -> Action:
    q = np.asarray(q, float)
    tcp = env.kin.fk(q)[0]
    goal = release_tcp(env, bowl_xy)
    e = goal - tcp
    d = float(np.linalg.norm(e))
    step = speed * env.control_dt
    p = goal if d <= step else tcp + e * (step / d)
    q_t, ok = _ik_near(env, p, q)
    dist_xy = float(np.linalg.norm(tcp[:2] - goal[:2]))         # TCP (measured joints, FK): observable
    dz = float(tcp[2] - goal[2])
    return Action(q_t, p, bool(dist_xy <= OPEN_TOL_XY and abs(dz) <= OPEN_TOL_Z), dist_xy, dz, ok)


def _ik_near(env, p, q) -> tuple[np.ndarray, bool]:
    """IK for TCP point p (gripper down) closest to q: candidates yaw kept, yaw + pi (the same grip, other roll
    branch), free yaw; the one with the smallest max joint change wins. The step is then capped at MAX_JOINT_STEP
    per joint (a far solution is approached, never jumped to). No solution -> hold q."""
    yaw = env.kin.yaw(q)
    best = None
    for y in (yaw, yaw + np.pi, None):
        r = env.ik(p, yaw=y, q_init=q) if y is not None else env.ik(p, q_init=q)
        if r.success:
            qs = np.asarray(r.q, float)[:5]
            dq = float(np.abs(qs - q[:5]).max())
            if best is None or dq < best[1]:
                best = (qs, dq)
    if best is None:
        return q[:5].copy(), False
    qs = best[0]
    return q[:5] + np.clip(qs - q[:5], -MAX_JOINT_STEP, MAX_JOINT_STEP), True
