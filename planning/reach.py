"""Reachability check for a cube position: can the robot reach pre-grasp and grasp poses with the gripper down?"""
from __future__ import annotations

import numpy as np

from .ik import Kinematics


class ReachChecker:
    def __init__(self, kin: Kinematics, base_pos, base_yaw: float, cube_size: float,
                 radius=(0.06, 0.24), pregrasp_height: float = 0.06, grasp_dz: float = 0.008):
        self.kin, self.base_pos, self.base_yaw = kin, np.asarray(base_pos, float), base_yaw
        self.cube_size, self.radius = cube_size, radius
        self.pregrasp_height, self.grasp_dz = pregrasp_height, grasp_dz

    def check(self, cube_xy) -> tuple[bool, str]:
        """(ok, reason). cube_xy = cube center (x, y) in world."""
        rel = np.asarray(cube_xy[:2], float) - self.base_pos[:2]
        r = float(np.linalg.norm(rel))
        if not (self.radius[0] <= r <= self.radius[1]):
            return False, f"r={r:.3f} outside {list(self.radius)}"
        x, y = cube_xy[0], cube_xy[1]
        pre = self.kin.ik([x, y, self.cube_size + self.pregrasp_height], restarts=4)
        if not pre.success:
            return False, "no IK (pre-grasp)"
        grasp = self.kin.ik([x, y, self.cube_size / 2 + self.grasp_dz], q_init=pre.q, restarts=4)
        if not grasp.success:
            return False, "no IK (grasp)"
        return True, "ok"

    def check_place(self, bowl_xy, rim_z: float, place_height: float) -> tuple[bool, str]:
        """Place pose above a bowl: TCP at (bowl x, y, rim + place_height), gripper pointing down, any wrist roll."""
        r = self.kin.ik([bowl_xy[0], bowl_xy[1], rim_z + place_height], restarts=4)
        return (True, "ok") if r.success else (False, "no IK (place)")
