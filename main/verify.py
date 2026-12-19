"""Grasp verification between private/flow.md steps 3 and 4: is the cube still held after the lift?

Pluggable: run_pipeline calls
    verifier.begin(env, tracker)                  before the grasp
    verifier.observe(env, tracker, "lift")        every control step of the lift (gripper closed, TCP rising)
    verifier.observe(env, tracker, "hold")        every step of a verifier.hold_s hold (gripper closed, arm still)
    verifier.decide() -> {"held": bool, ...}
On "held" the masks switch to the bowl; otherwise the pipeline retries from step 1.
"""
from __future__ import annotations

import numpy as np


class GraspVerifier:
    name = "base"
    hold_s = 0.3                 # extra still hold after the lift, used as the final check window

    def begin(self, env, tracker) -> None:
        pass

    def observe(self, env, tracker, phase: str) -> None:
        pass

    def decide(self) -> dict:
        raise NotImplementedError


class GripperVerifier(GraspVerifier):
    """Gripper value + wrist-cam cube mask (no GT).

    frame ok = a blob of the cube color (HSV, masks.WristCubeTracker) near the expected in-hand point
               (projection of TCP - grasp_dz) and at least in-hand size. side = projected cube edge [px].
    vision   = >= lift_frac of the lift frames ok, ALL hold frames ok, hold area stable (std/mean <= area_cv_max).
    gripper  = env.grasp_check() in every hold frame (stalled before full close + effort).
    held     = vision AND gripper."""
    name = "gripper+wrist_mask"

    def __init__(self, hold_s=0.3, dist_max=0.5, area_min=0.8, lift_frac=0.8, area_cv_max=0.2):
        self.hold_s, self.dist_max, self.area_min = hold_s, dist_max, area_min
        self.lift_frac_min, self.area_cv_max = lift_frac, area_cv_max

    def begin(self, env, tracker):
        self.samples = {"lift": [], "hold": []}
        self.grip = []

    def observe(self, env, tracker, phase):
        wt = tracker.wr_cube
        s = wt.update(env.render("wrist", wt.w, wt.h), env.camera_extrinsics("wrist"))
        side = s["side_px"]
        dist_rel = None if s["dist_px"] is None else s["dist_px"] / side
        ok = s["area"] > 0 and dist_rel <= self.dist_max and s["area"] >= self.area_min * side ** 2
        self.samples[phase].append({"ok": bool(ok), "found": s["area"] > 0, "area": s["area"],
                                    "dist_rel": dist_rel, "side_px": side})
        if phase == "hold":
            self.grip.append(env.grasp_check())

    def decide(self):
        lift, hold = self.samples["lift"], self.samples["hold"]
        if not hold:
            return {"held": False, "reason": "no hold frames"}
        lift_frac = float(np.mean([s["ok"] for s in lift])) if lift else 0.0
        areas = np.array([s["area"] for s in hold], float)
        cv = float(areas.std() / areas.mean()) if areas.mean() > 0 else float("inf")
        vision = lift_frac >= self.lift_frac_min and all(s["ok"] for s in hold) and cv <= self.area_cv_max
        gripper = bool(self.grip) and all(self.grip)
        d = [s["dist_rel"] for s in hold if s["dist_rel"] is not None]
        side = hold[0]["side_px"]
        return {"held": bool(vision and gripper), "vision": bool(vision), "gripper": bool(gripper),
                "lift_frac": lift_frac, "n_lift": len(lift), "hold_found": float(np.mean([s["found"] for s in hold])),
                "hold_area_mean": float(areas.mean()), "hold_area_rel": float(areas.mean() / side ** 2),
                "hold_area_cv": cv, "hold_dist_rel": float(np.mean(d)) if d else None, "side_px": side}


class VLMVerifier(GraspVerifier):
    """Stub: ask a VLM whether the cube is in the gripper (wrist image + mask). Not implemented."""
    name = "vlm"

    def begin(self, env, tracker):
        self.frames = []

    def observe(self, env, tracker, phase):
        if phase == "hold":
            self.frames.append(env.render("wrist"))

    def decide(self):
        raise NotImplementedError("VLMVerifier is a stub: plug a VLM call in decide() (e.g. last wrist frame + "
                                  "'is the {color} cube held between the fingers?'), or use --verifier gripper")


def make_verifier(vcfg) -> GraspVerifier:
    """vcfg: cfg.pipeline.verify (sim.config.VerifyConfig). Every field except `verifier` is a GripperVerifier kwarg."""
    params = {k: v for k, v in vars(vcfg).items() if k != "verifier"}
    if vcfg.verifier == "gripper":
        return GripperVerifier(**params)
    if vcfg.verifier == "vlm":
        v = VLMVerifier()
        v.hold_s = params.get("hold_s", v.hold_s)
        return v
    raise ValueError(f"unknown verifier {vcfg.verifier!r} (gripper | vlm)")
