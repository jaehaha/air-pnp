"""Simple trajectory generation: joint-space min-jerk and Cartesian straight lines via IK."""
from __future__ import annotations

import numpy as np

from .ik import Kinematics


def min_jerk(q0, q1, n: int) -> np.ndarray:
    """(n, dof) joint waypoints from q0 to q1 (excluding q0, including q1) with a min-jerk profile."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    t = np.linspace(0, 1, n + 1)[1:]
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    return q0 + s[:, None] * (q1 - q0)


def equivalent_yaw(yaw: float, ref: float) -> float:
    """Parallel-jaw symmetry: yaw and yaw + pi are the same grasp. Returns the one closest to ref."""
    d = (yaw - ref + np.pi / 2) % np.pi - np.pi / 2
    return float(ref + d)


def cartesian_line(kin: Kinematics, q_start, p_start, p_goal, n: int, yaw=None, yaw_goal=None):
    """IK along a straight TCP line (gripper pointing down). Returns ((n, dof) waypoints, all_ok).
    yaw_goal: if given, the gripper yaw is interpolated from `yaw` to `yaw_goal` along the line."""
    p_start, p_goal = np.asarray(p_start, float), np.asarray(p_goal, float)
    t = np.linspace(0, 1, n + 1)[1:]
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    q = np.asarray(q_start, float)
    out, ok = [], True
    for si in s:
        y = yaw if yaw_goal is None else yaw + si * (yaw_goal - yaw)
        # tight tolerances: with the default 1 mm / 0.01 rad the IK returns the seed unchanged for the small steps
        # near the ends of the quintic -> repeated (stalled) waypoints, then a catch-up step
        r = kin.ik(p_start + si * (p_goal - p_start), yaw=y, q_init=q, restarts=0, pos_tol=2e-5, ang_tol=2e-4)
        ok &= r.success
        q = r.q
        out.append(q)
    return np.array(out), ok
