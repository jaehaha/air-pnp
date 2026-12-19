"""GT-free replacements for the three ground-truth stubs on main/run_pipeline's runtime path.

  stub in main/                                    replacement here
  step-1 cube yaw  (GT cube nearest the mask)      estimate_yaw: the overview mask's top face, back-projected to the
                                                   cube-top plane, minAreaRect, folded to the cube's 90 deg symmetry
  wrist cube mask before the close (GT seg)        planning.mv.WristTargetMask (HSV blob of the target color nearest
                                                   the projection of the perceived target; = the mv-stage mask)
  wrist bowl mask during mv-to-bowl/place (GT seg) WristBowlMask: the overview bowl HSV range (perception.bowl_hsv) on
                                                   the wrist image, cube-colored pixels removed

RuntimeMaskTracker = main/masks.MaskTracker with those two wrist sources swapped in; everything else (overview masks,
the post-close FK projection and the wrist HSV tracker) is main's code unchanged."""
from __future__ import annotations

import cv2
import numpy as np

from masks import MaskTracker
from planning import mv as MV
from perception.segment import _fill_holes
from perception.select import ray_plane_z


# ---------------------------------------------------------------------- cube yaw
def fold_yaw(yaw: float) -> float:
    """Cube yaw modulo its 90 deg symmetry, in [-pi/4, pi/4)."""
    return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def yaw_err_deg(a: float, b: float) -> float:
    """|a - b| under the 90 deg symmetry, in degrees (0 .. 45)."""
    return abs(np.degrees(fold_yaw(a - b)))


def estimate_yaw(rgb: np.ndarray, mask: np.ndarray, color: str, finder, top_only: bool = False) -> float | None:
    """Cube yaw [rad] in [-pi/4, pi/4) from the overview mask (no GT).

    top_only: keep only the lit top face (the color's seed HSV threshold, i.e. without the darker grown side faces) when
    it holds enough pixels, else the whole mask. Its outline is back-projected through the overview camera onto the
    plane z = cube top, and cv2.minAreaRect of those metric points gives the edge direction."""
    m = np.asarray(mask, bool)
    if top_only:
        top = m & finder.seg.color_mask(rgb, color)
        if top.sum() >= 0.4 * m.sum():
            m = top
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    z = finder.cfg.cubes.size
    pts = [ray_plane_z(uv, finder.K, finder.T, z) for uv in c]
    pts = np.array([p[:2] for p in pts if p is not None], np.float32)
    if len(pts) < 5:
        return None
    (_, _), (_, _), ang = cv2.minAreaRect(pts * 1000.0)      # mm: minAreaRect works on float points
    return fold_yaw(np.radians(ang))


# ---------------------------------------------------------------------- wrist bowl mask
class WristBowlMask:
    """HSV bowl mask in the wrist image (no GT): the overview bowl range, 3x3 open + 5x5 close, components above a
    wrist-scale minimum area, holes filled, then every cube-colored pixel removed (a held cube or cubes already in
    the bowl occlude it, as in the GT segmentation the policies were trained on)."""

    def __init__(self, finder, size, min_area_frac: float = 0.002):
        self.seg = finder.seg
        self.w, self.h = size
        self.min_area = max(20, int(min_area_frac * self.w * self.h))

    def mask(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        m = np.zeros(rgb.shape[:2], np.uint8)
        for lo, hi in self.seg.bowl_hsv:
            m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= self.min_area]
        out = np.isin(lab, keep) if keep else np.zeros(m.shape, bool)
        if out.any():
            out = _fill_holes(out)
            cubes = np.zeros(out.shape, bool)
            for c in self.seg.hsv_ranges:
                cubes |= self.seg.color_mask(rgb, c)
            out &= ~cubes
        return out


# ---------------------------------------------------------------------- overview bowl with cubes inside
def find_bowl_with_cubes(finder, rgb: np.ndarray) -> dict:
    """Fallback for TargetFinder.find_bowl once cubes lie in the bowl (REPL scenes).

    find_bowl removes cube-colored pixels from each bowl component before its solidity test (>= 0.85); cubes
    inside the bowl punch holes and push it below (measured: 1 cube 0.91, 2 cubes 0.83, 4 cubes 0.73), so the bowl
    is "not found". Here the cube pixels inside the component's convex hull are counted as bowl for the solidity
    test and the silhouette fit (they are inside its outline); the returned mask (for the policies) still excludes
    them, as find_bowl's does. Same HSV range, morphology, area range and solidity floor."""
    from perception.bowl import fit_bowl_center
    seg, cfg = finder.seg, finder.cfg
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = np.zeros(rgb.shape[:2], np.uint8)
    for lo, hi in seg.bowl_hsv:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cubes = np.zeros(m.shape, bool)
    for c in seg.hsv_ranges:
        cubes |= seg.color_mask(rgb, c)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for k in range(1, n):
        if not (seg.bowl_area[0] <= st[k, cv2.CC_STAT_AREA] <= seg.bowl_area[1]):
            continue
        comp = lab == k
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(cnts)), 1)
        full = _fill_holes(comp | (cubes & (hull > 0)))
        cnts, _ = cv2.findContours(full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solidity = full.sum() / max(cv2.contourArea(cv2.convexHull(np.vstack(cnts))), 1.0)
        if solidity >= seg.bowl_min_solidity and (best is None or full.sum() > best[0].sum()):
            best = (full, solidity)
    res = {"mask": None, "center": None, "fit_iou": None, "n_found": int(best is not None)}
    if best is None:
        return res
    full = best[0]
    b, t = cfg.bowl, 0.002
    ys, xs = np.nonzero(full)
    xy0 = ray_plane_z(np.array([xs.mean(), ys.mean()]), finder.K, finder.T, 0.8 * b.height)[:2]
    xy, res["fit_iou"] = fit_bowl_center(full, finder.K, finder.T, b.top_diameter / 2 + t, b.bottom_diameter / 2 + t,
                                         b.height + t, xy0)
    res.update(mask=full & ~cubes, center=np.array([xy[0], xy[1], b.height]))
    return res


# ---------------------------------------------------------------------- mask tracker
class RuntimeMaskTracker(MaskTracker):
    """main/masks.MaskTracker without the GT stubs: before the close the wrist cube mask is WristTargetMask around
    the perceived target (empty -> the previous mask, as main's stub does under full occlusion by the fingers); in the
    bowl phase the wrist mask is WristBowlMask (empty when the bowl is out of view, as main's GT stub)."""

    def __init__(self, env, finder, size=None, grasp_dz: float = 0.008):
        super().__init__(env, size, grasp_dz)
        self.wr_bowl = WristBowlMask(finder, (self.w, self.h))

    def set_cube(self, ov_mask, xyz, yaw, cube_id, color: str):
        super().set_cube(ov_mask, xyz, yaw, cube_id, color)
        self.wr_target = MV.WristTargetMask(self.env, color, xyz, (self.w, self.h))

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        ov = self.overview_mask()
        if self.phase == "bowl":
            wr = self.wr_bowl.mask(rgb_wrist)
        elif self.closed:
            wr = self.wr_cube.update(rgb_wrist, T_wrist)["mask"]
        else:
            wr = self.wr_target.mask(rgb_wrist, T_wrist)
            if not wr.any():
                wr = self._wr_prev
            self._wr_prev = wr
        return ov, wr
