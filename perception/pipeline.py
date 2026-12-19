"""Color prompt -> target cube: segment the overview RGB, mask -> 3D, reachability filter, selection rule.

Uses only the image + camera parameters + robot kinematics (no ground truth)."""
from __future__ import annotations

import numpy as np

from .bowl import fit_bowl_center
from .segment import make_segmenter
from .select import expected_cube_area_fn, ray_plane_z, select_target


class TargetFinder:
    def __init__(self, env):
        """env: PickPlaceEnv (provides overview K/T, camera position, config and the reach checker)."""
        self.env, self.cfg = env, env.cfg
        self.K, self.T = env._ov_K, env._ov_T
        self.cam_pos = env.overview_cam_pos
        p = self.cfg.perception
        self.plane_z = p.plane_z if p.plane_z is not None else self.cfg.cubes.size / 2
        self.seg = make_segmenter(p, expected_cube_area_fn(self.K, self.T, self.cfg.cubes.size, self.plane_z))

    def find(self, rgb: np.ndarray, color: str) -> dict:
        """Returns {color, rule, rank_by, instances, xyz_all, reach, target (index or None), xyz, mask, reason}.
        reason: "ok" | "none detected" (no blob of that color) | "none reachable" (all candidates filtered out)."""
        p = self.cfg.perception
        inst = self.seg.segment(rgb, color)
        xyz = [ray_plane_z(i.centroid, self.K, self.T, self.plane_z) for i in inst]
        if p.reach_filter:
            reach = [self.env.reach.check(x) if x is not None else (False, "no ray hit") for x in xyz]
        else:
            reach = [(True, "filter off")] * len(inst)
        valid = [ok for ok, _ in reach]
        dist = None
        if p.rank_by == "distance":
            dist = [float(np.linalg.norm(x - self.cam_pos)) if x is not None else None for x in xyz]
        elif p.rank_by != "area":
            raise ValueError(f"perception.rank_by must be 'area' or 'distance', got {p.rank_by!r}")
        k = select_target(inst, p.select_rule, valid, dist)
        if not inst:
            reason = "none detected"
        elif k is None:
            reason = "none reachable"
        else:
            reason = "ok"
        res = {"color": color, "rule": p.select_rule, "rank_by": p.rank_by, "instances": inst, "xyz_all": xyz,
               "reach": reach, "target": k, "xyz": None, "mask": None, "reason": reason}
        if k is not None:
            res["mask"] = inst[k].mask
            res["xyz"] = xyz[k]
        return res

    def find_bowl(self, rgb: np.ndarray) -> dict:
        """Bowl mask + 3D center (rim height). Returns {mask, center (x, y, rim z) or None, fit_iou, n_found, reason}.
        Center: silhouette fit of the known bowl shape (default), or mask centroid ray ∩ z = perception.bowl_center_z."""
        inst = self.seg.segment(rgb, "bowl")
        res = {"instances": inst, "n_found": len(inst), "mask": None, "center": None, "fit_iou": None,
               "reason": "ok" if inst else "none detected"}
        if not inst:
            return res
        b, p = self.cfg.bowl, self.cfg.perception
        m = inst[0].mask
        res["mask"] = m
        if p.bowl_center_z is not None:
            xy = ray_plane_z(inst[0].centroid, self.K, self.T, p.bowl_center_z)[:2]
        else:
            t = 0.002                                     # half wall thickness: diameters are wall mid-surface
            xy0 = ray_plane_z(inst[0].centroid, self.K, self.T, 0.8 * b.height)[:2]
            xy, res["fit_iou"] = fit_bowl_center(m, self.K, self.T, b.top_diameter / 2 + t, b.bottom_diameter / 2 + t,
                                                 b.height + t, xy0)
        res["center"] = np.array([xy[0], xy[1], b.height])
        return res
