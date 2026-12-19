"""Color-prompted instance segmentation of the overview image.

Interface: Segmenter.segment(rgb, prompt) -> list[Instance]. The HSV segmenter is the fast sim baseline;
YOLO-seg / SAM3 can be added later as other Segmenter subclasses and selected with perception.segmenter.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Instance:
    mask: np.ndarray            # (H, W) bool
    area: int                   # pixels
    centroid: np.ndarray        # (u, v) pixel coords
    bbox: tuple                 # (x, y, w, h)
    score: float = 1.0
    flags: list = field(default_factory=list)   # e.g. ["split"] if cut out of a merged blob


class Segmenter(ABC):
    @abstractmethod
    def segment(self, rgb: np.ndarray, prompt: str) -> list[Instance]:
        """All instances matching `prompt` (a color name) in an RGB uint8 image."""


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes (e.g. a specular highlight or a dark edge line inside a face)."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    return filled > 0


def _instance(mask: np.ndarray, flags=None) -> Instance:
    ys, xs = np.nonzero(mask)
    x, y, w, h = cv2.boundingRect(np.c_[xs, ys].astype(np.int32))
    return Instance(mask=mask, area=int(mask.sum()), centroid=np.array([xs.mean(), ys.mean()]),
                    bbox=(x, y, w, h), flags=list(flags or []))


class HSVSegmenter(Segmenter):
    """HSV threshold -> morphology -> connected components -> area / solidity filter -> optional merge split
    -> hole fill. The mask covers every visible face (lit top and shaded sides): face colors differ mostly in V,
    so the V floor is low; the S floor rejects the table and anti-aliased cube/table edge pixels."""

    def __init__(self, hsv_ranges: dict, min_area: int = 40, max_area: int = 20000, min_solidity: float = 0.6,
                 expected_area_fn=None, merged_ratio: float = 1.6, grow_v_min: int | None = None,
                 bowl_hsv=None, bowl_area=(800, 10000), bowl_min_solidity: float = 0.85):
        self.bowl_hsv, self.bowl_area, self.bowl_min_solidity = bowl_hsv, bowl_area, bowl_min_solidity
        self.hsv_ranges = hsv_ranges
        self.min_area, self.max_area, self.min_solidity = min_area, max_area, min_solidity
        self.expected_area_fn = expected_area_fn   # (u, v) -> expected single-cube area in px (or None)
        self.merged_ratio = merged_ratio
        self.grow_v_min = grow_v_min               # optional: grow blobs into darker same-hue pixels (V >= this)

    def color_mask(self, rgb: np.ndarray, color: str) -> np.ndarray:
        if color not in self.hsv_ranges:
            raise KeyError(f"no HSV range for color {color!r}; known: {list(self.hsv_ranges)}")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        m = np.zeros(rgb.shape[:2], np.uint8)
        for lo, hi in self.hsv_ranges[color]:
            m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        return m > 0

    def _grow(self, hsv: np.ndarray, color: str, seed: np.ndarray, blocked: np.ndarray) -> np.ndarray:
        """Grow a seed blob into adjacent pixels of the same hue/saturation but darker (shaded faces), within
        3 px of the seed and never into pixels claimed by another color or instance; then fill holes."""
        roi = cv2.dilate(seed.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        dark = np.zeros(seed.shape, np.uint8)
        for lo, hi in self.hsv_ranges[color]:
            if self.grow_v_min >= lo[2]:
                continue
            # only pixels darker than the seed's V floor (same H and S limits): shaded faces, not edge pixels
            dark |= cv2.inRange(hsv, np.array([lo[0], lo[1], self.grow_v_min], np.uint8),
                                np.array([hi[0], hi[1], lo[2] - 1], np.uint8))
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0   # as in color_mask
        cand = roi & dark & ~blocked
        _, lab = cv2.connectedComponents((cand | seed).astype(np.uint8), connectivity=8)
        keep = np.unique(lab[seed])
        return _fill_holes(np.isin(lab, keep[keep > 0]))

    def segment(self, rgb: np.ndarray, prompt: str) -> list[Instance]:
        """Instances of `prompt` (a cube color, or "bowl"); each cube mask covers all visible faces (holes filled)."""
        if prompt.lower().strip() == "bowl":
            return self.segment_bowl(rgb)
        out = self._segment_blobs(rgb, prompt)
        color = prompt.lower().replace(" cube", "").strip()
        if self.grow_v_min is not None:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            others = np.zeros(rgb.shape[:2], bool)          # pixels claimed by any other color
            for c in self.hsv_ranges:
                if c != color:
                    others |= self.color_mask(rgb, c)
        refined = []
        for k, inst in enumerate(out):
            if self.grow_v_min is not None:
                blocked = others.copy()
                for j, o in enumerate(out):                 # nor into a same-color neighbor
                    if j != k:
                        blocked |= o.mask
                m = self._grow(hsv, color, inst.mask, blocked)
            else:
                m = _fill_holes(inst.mask)
            r = _instance(m, inst.flags)
            r.score = inst.score
            refined.append(r)
        return refined

    def segment_bowl(self, rgb: np.ndarray) -> list[Instance]:
        """Bowl instances (largest first): rim + inner/outer walls + visible bottom, never cube pixels."""
        if not self.bowl_hsv:
            raise KeyError("no bowl HSV range configured (perception.bowl_hsv)")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        m = np.zeros(rgb.shape[:2], np.uint8)
        for lo, hi in self.bowl_hsv:
            m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cubes = np.zeros(rgb.shape[:2], bool)              # every cube color (seed thresholds) is off-limits
        for c in self.hsv_ranges:
            cubes |= self.color_mask(rgb, c)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        out = []
        for k in range(1, n):
            if not (self.bowl_area[0] <= stats[k, cv2.CC_STAT_AREA] <= self.bowl_area[1]):
                continue
            comp = _fill_holes(labels == k) & ~cubes
            cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            solidity = comp.sum() / max(cv2.contourArea(cv2.convexHull(np.vstack(cnts))), 1.0)
            if solidity < self.bowl_min_solidity:
                continue
            inst = _instance(comp)
            inst.score = float(solidity)
            out.append(inst)
        return sorted(out, key=lambda i: -i.area)

    def _segment_blobs(self, rgb: np.ndarray, prompt: str) -> list[Instance]:
        color = prompt.lower().replace(" cube", "").strip()
        m = self.color_mask(rgb, color).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        out = []
        for k in range(1, n):
            area = stats[k, cv2.CC_STAT_AREA]
            if not (self.min_area <= area <= self.max_area):
                continue
            comp = labels == k
            cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull_area = cv2.contourArea(cv2.convexHull(np.vstack(cnts)))
            solidity = area / max(hull_area, 1.0)
            inst = _instance(comp)
            n_parts = 1
            if self.expected_area_fn is not None:
                exp = self.expected_area_fn(inst.centroid)
                if exp and area > self.merged_ratio * exp:
                    n_parts = int(round(area / exp))
            if n_parts > 1:
                out.extend(self._split(comp, n_parts))
                continue
            if solidity < self.min_solidity:
                continue
            inst.score = float(solidity)
            out.append(inst)
        return out

    @staticmethod
    def _split(comp: np.ndarray, k: int) -> list[Instance]:
        """Split a merged blob of k touching cubes with k-means on pixel coordinates."""
        ys, xs = np.nonzero(comp)
        pts = np.c_[xs, ys].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
        _, lab, _ = cv2.kmeans(pts, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        out = []
        for j in range(k):
            mk = np.zeros_like(comp)
            sel = lab.ravel() == j
            mk[ys[sel], xs[sel]] = True
            out.append(_instance(mk, flags=["split"]))
        return out


def make_segmenter(pcfg, expected_area_fn=None) -> Segmenter:
    """Build the segmenter named in config.perception.segmenter."""
    if pcfg.segmenter == "hsv":
        return HSVSegmenter(pcfg.hsv, pcfg.min_area_px, pcfg.max_area_px, pcfg.min_solidity,
                            expected_area_fn if pcfg.split_merged else None, pcfg.merged_ratio,
                            pcfg.grow_v_min, pcfg.bowl_hsv, pcfg.bowl_area_px, pcfg.bowl_min_solidity)
    raise NotImplementedError(f"segmenter {pcfg.segmenter!r} not available yet (only 'hsv'; SAM3/YOLO-seg planned)")
