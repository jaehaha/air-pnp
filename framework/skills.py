"""Skills: main/'s pipeline steps wrapped as named, GT-free actions on a shared Robot context.

  skill         wraps (main/run_pipeline unless noted)            GT-free source
  detect_bowl   TargetFinder.find_bowl (= step4_mask_bowl)        overview HSV + bowl silhouette fit
  perceive      TargetFinder.find (= step1_mask_cube)             overview HSV; cubes already in the bowl excluded;
                                                                  yaw from the mask (perception_rt.estimate_yaw)
  mv_to_cube    step2_learned (ACT mv-to-cube_v2; timeout -> scripted approach) | step2_move_above_cube
  grasp         step3_grasp (ACT grasp_v3 + PostCloseLift)        RuntimeMaskTracker (wrist HSV, no GT stub)
  verify        verify_grasp (main/verify.py GripperVerifier)     gripper value + wrist HSV mask
  mv_to_bowl    step5_learned (ACT mv-to-bowl; timeout -> scripted) | step5_move_above_bowl
  place         step6_place (ACT place_v2)                        RuntimeMaskTracker bowl phase (wrist HSV)
  go_home       motions.go_home; carry_home (gripper closed); retry_reset (open + home)
  confirm       TargetFinder.find after go_home: one more cube of the color inside the perceived bowl

Each skill returns a dict or raises SkillFailed(reason in Korean, kind). Robot.run(name, fn, ...) times it, emits a
Korean status line and appends a StepResult. GT is read only when Robot.score is True (evaluation): it is kept under
the "gt" keys and never feeds a decision."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import run_pipeline as rp                     # main/ (on sys.path via framework/__init__)
from perception.select import select_target
from planning import motions as M

from .parser import KO_NAME
from .perception_rt import RuntimeMaskTracker, estimate_yaw, find_bowl_with_cubes, yaw_err_deg

BOWL_IN_MARGIN = 0.005            # a perceived cube within (bowl top radius + this) of the bowl center is "in the bowl"


class SkillFailed(RuntimeError):
    """kind: refusal (nothing to do safely: not found / unreachable / already in the bowl; no motion yet) or
    fail (tried and did not succeed)."""

    def __init__(self, reason: str, kind: str = "fail", code: str = "", data: dict | None = None):
        super().__init__(reason)
        self.reason, self.kind, self.code, self.data = reason, kind, code, data or {}


@dataclass
class StepResult:
    step: str
    ok: bool
    reason: str
    sim_s: float
    wall_s: float
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"step": self.step, "ok": self.ok, "reason": self.reason, "sim_s": round(self.sim_s, 3),
                "wall_s": round(self.wall_s, 3), **{k: v for k, v in self.data.items() if _jsonable(v)}}


def _jsonable(v) -> bool:
    return isinstance(v, (bool, int, float, str, type(None), list, dict, tuple))


def ko(color: str) -> str:
    return KO_NAME.get(color, color)


class Robot:
    """Everything the skills share: env, perception, policies, verifier, recorder, the perceived bowl, the log."""

    def __init__(self, env, finder, grasp_pol, place_pol, verifier, mv_pol=None, mtb_pol=None, rec=None,
                 score=False, say=print):
        self.env, self.finder, self.verifier = env, finder, verifier
        self.grasp_pol, self.place_pol, self.mv_pol, self.mtb_pol = grasp_pol, place_pol, mv_pol, mtb_pol
        self.rec = rec if rec is not None else (lambda *a: None)
        self.score, self.say = score, say
        self.bowl = None                   # perceived bowl (dict: mask, center, where); static, kept across commands
        self.steps: list[StepResult] = []
        self.tracker = None
        self.gt_in_bowl = set()            # --score only: GT cube ids in the bowl after the last pick

    def reset_scene(self, seed: int):
        """New scene (the REPL keeps it across commands): env.reset, forget the bowl."""
        self.env.reset(seed=seed)
        self.bowl, self.steps, self.tracker = None, [], None
        if self.score:
            self.gt_in_bowl = {c["id"] for c in self.env.cube_poses() if self.env.cube_in_bowl(c["id"])}

    def new_tracker(self):
        size = rp._size(self.grasp_pol)
        cls = ScoredMaskTracker if self.score else RuntimeMaskTracker
        self.tracker = cls(self.env, self.finder, size, grasp_dz=rp.P.grasp_dz)
        return self.tracker

    def run(self, name: str, fn, *args, status=None, **kw):
        """Run one skill: time it, convert main's StepFailed, emit the Korean status line, keep a StepResult."""
        t_sim, t_wall = self.env.time, time.perf_counter()
        try:
            out = fn(self, *args, **kw)
            ok, reason = True, (status(out) if status else "완료")
        except rp.StepFailed as e:
            out, ok, reason = None, False, _ko_stepfailed(e)
            err = SkillFailed(reason, "fail", f"step{e.step}")
        except SkillFailed as e:
            out, ok, reason, err = None, False, e.reason, e
        data = out if isinstance(out, dict) else (err.data if not ok else {})
        r = StepResult(name, ok, reason, self.env.time - t_sim, time.perf_counter() - t_wall, data)
        self.steps.append(r)
        self.say(f"  [{name:<11}] {'✓' if ok else '✗'} {reason}  ({r.sim_s:.1f} s)")
        if not ok:
            raise err
        return out


def _ko_stepfailed(e) -> str:
    msgs = {2: "큐브 위로 가는 경로를 계산하지 못했어요(IK 실패)", 5: "그릇 위로 가는 경로를 계산하지 못했어요(IK 실패)",
            6: "놓기가 제한 시간 안에 끝나지 않았어요", 4: "그릇을 찾지 못했어요"}
    return f"{msgs.get(e.step, '단계 실패')} [{e.msg}]"


# ====================================================================== perception skills
def detect_bowl(R: Robot, where: str = "home") -> dict:
    rgb = R.env.render("overview")
    res, method = R.finder.find_bowl(rgb), "find_bowl"
    if res["center"] is None:                       # cubes already in the bowl break find_bowl's solidity test
        res, method = find_bowl_with_cubes(R.finder, rgb), "with cubes"
    if res["center"] is None:
        raise SkillFailed(f"그릇을 찾지 못했어요 ({where})", "fail", "bowl_not_found")
    out = {"mask": res["mask"], "center": np.asarray(res["center"], float), "fit_iou": res["fit_iou"], "where": where,
           "method": method}
    if R.score:                                                          # GT, evaluation only
        out["gt_center_err_cm"] = float(np.linalg.norm(out["center"][:2] - R.env.bowl_xy) * 100)
    R.bowl = out
    return out


def in_bowl(R: Robot, xyz) -> bool:
    if R.bowl is None or xyz is None:
        return False
    return bool(np.linalg.norm(np.asarray(xyz)[:2] - R.bowl["center"][:2]) < R.env.bowl_top_radius() + BOWL_IN_MARGIN)


def perceive(R: Robot, color: str, attempt: int = 0) -> dict:
    """Target cube of `color` (TargetFinder.find), excluding cubes already in the perceived bowl.
    Refusal (no motion yet) on attempt 0; a plain failure on a retry (the cube moved)."""
    rgb = R.env.render("overview")
    res = R.finder.find(rgb, color)
    inst, xyz, reach = res["instances"], res["xyz_all"], res["reach"]
    inb = [in_bowl(R, x) for x in xyz]
    valid = [ok and not b for (ok, _), b in zip(reach, inb)]
    p = R.env.cfg.perception
    dist = None
    if p.rank_by == "distance":
        dist = [float(np.linalg.norm(x - R.finder.cam_pos)) if x is not None else None for x in xyz]
    k = select_target(inst, p.select_rule, valid, dist)
    n_out = sum(not b for b in inb)
    kind = "refusal" if attempt == 0 else "fail"
    if k is None:
        if not inst:
            raise SkillFailed(f"{ko(color)} 큐브를 찾지 못했어요", kind, "not_found")
        if n_out == 0:
            raise SkillFailed(f"{ko(color)} 큐브는 이미 그릇에 있어요", kind, "in_bowl",
                              {"n_detected": len(inst), "n_in_bowl": int(sum(inb))})
        extra = f" (그릇 안에 이미 {sum(inb)}개)" if any(inb) else ""
        raise SkillFailed(f"{ko(color)} 큐브가 팔이 닿지 않는 곳에 있어요{extra}", kind, "unreachable",
                          {"n_detected": len(inst), "n_in_bowl": int(sum(inb))})
    yaw = estimate_yaw(rgb, inst[k].mask, color, R.finder)
    out = {"color": color, "mask": inst[k].mask, "xyz": np.asarray(xyz[k], float), "yaw": 0.0 if yaw is None else yaw,
           "yaw_ok": yaw is not None, "n_detected": len(inst), "n_in_bowl": int(sum(inb)),
           "n_reachable": int(sum(valid))}
    if R.score:                                                          # GT, evaluation only
        same = [c for c in R.env.cube_poses() if c["color"] == color]
        gt = min(same, key=lambda c: np.linalg.norm(c["pos"][:2] - out["xyz"][:2]))
        out.update(gt_cube_id=int(gt["id"]), gt_xy_err_cm=float(np.linalg.norm(gt["pos"][:2] - out["xyz"][:2]) * 100),
                   gt_yaw_err_deg=yaw_err_deg(out["yaw"], gt["yaw"]))
    return out


def main_r1(r1: dict) -> dict:
    """r1 in main/run_pipeline's key layout: its steps read the yaw / cube id from "yaw_gt" / "cube_id_gt". Here the
    yaw is the mask estimate and the cube id is unknown (only main's GT wrist stub used it; not ours)."""
    return dict(r1, yaw_gt=r1["yaw"], cube_id_gt=r1.get("gt_cube_id"))


def confirm(R: Robot, color: str, r1: dict) -> dict:
    """After go_home (no GT): one cube of `color` fewer outside the perceived bowl than at perceive, and at least
    one inside it. Counting the cubes inside alone fails when a cube lands on a same-color cube (one merged blob)."""
    res = R.finder.find(R.env.render("overview"), color)
    inb = [in_bowl(R, x) for x in res["xyz_all"]]
    n_in, n_out = int(sum(inb)), int(len(inb) - sum(inb))
    out_before = r1["n_detected"] - r1["n_in_bowl"]
    out = {"n_in_bowl": n_in, "n_out": n_out, "n_out_before": out_before, "n_in_before": r1["n_in_bowl"]}
    if n_in == 0:
        raise SkillFailed(f"그릇 안에서 {ko(color)} 큐브가 보이지 않아요", "fail", "not_in_bowl", out)
    if n_out >= out_before:
        raise SkillFailed(f"그릇 밖 {ko(color)} 큐브 수가 그대로예요 ({out_before}개 → {n_out}개): 그릇에 안 들어간 것 같아요",
                          "fail", "not_in_bowl", out)
    return out


# ====================================================================== motion skills
def mv_to_cube(R: Robot, r1: dict) -> dict:
    if R.mv_pol is None:
        return dict(rp.step2_move_above_cube(R.env, main_r1(r1), R.rec), done=True, fallback=False, steps=0, resettles=0)
    return rp.step2_learned(R.env, R.mv_pol, main_r1(r1), R.rec)


def grasp(R: Robot, r1: dict) -> dict:
    out = rp.step3_grasp(R.env, R.grasp_pol, R.tracker, R.verifier, main_r1(r1), R.rec)
    if out.get("exit") == "failed_grip":
        raise SkillFailed(f"잡기 실패(그리퍼 위치 {out['failed_grip'].get('gripper_pos', float('nan')):.2f}) → 열고 4 cm 올림", "fail", "failed_grip", out)
    if not out["done"]:
        raise SkillFailed(f"잡기가 {R.env.cfg.pipeline.grasp_timeout_s:.0f} 초 안에 끝나지 않았어요", "fail", "timeout", out)
    return out


def verify(R: Robot, r1: dict) -> dict:
    rv = rp.verify_grasp(R.env, R.tracker, R.verifier, R.rec)
    if R.score:
        rv["gt_held"] = bool(R.env.cube_pose(r1["gt_cube_id"])["pos"][2] > R.env.cfg.cubes.size / 2 + 0.03)
    if not rv["held"]:
        raise SkillFailed(f"큐브를 쥐고 있지 않아요 (vision {rv.get('vision')}, gripper {rv.get('gripper')})",
                          "fail", "not_held", rv)
    return rv


def mv_to_bowl(R: Robot) -> dict:
    if R.mtb_pol is None:
        return dict(rp.step5_move_above_bowl(R.env, None, R.bowl, R.rec), done=True, fallback=False, steps=0)
    return rp.step5_learned(R.env, R.mtb_pol, R.tracker, R.bowl, R.rec)


def place(R: Robot, r1: dict) -> dict:
    return rp.step6_place(R.env, R.place_pol, R.tracker, main_r1(r1), R.bowl, R.rec)


def go_home(R: Robot) -> dict:
    rp.run_seg(R.env, M.go_home(R.env, R.env.get_joint_positions(), rp.P), R.rec)
    return {}


def carry_home(R: Robot) -> dict:
    rp.carry_home(R.env, R.rec)
    return {}


def retry_reset(R: Robot) -> dict:
    rp.retry_reset(R.env, R.rec)
    return {}


# ====================================================================== evaluation-only mask scoring
class ScoredMaskTracker(RuntimeMaskTracker):
    """--score: RuntimeMaskTracker + per-frame wrist IoU vs the GT segmentation (pre-close cube / bowl phase).
    The GT masks are only measured, never returned to the policy."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.iou = {"cube_preclose": [], "bowl": []}
        self.gt_cube_id = None

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        ov, wr = super().update(rgb_overview, rgb_wrist, T_wrist)
        if self.phase == "bowl":
            gt = self.env.bowl_mask("wrist", self.w, self.h)
            self.iou["bowl"].append(self._visible(wr, gt))
        elif not self.closed and self.gt_cube_id is not None:
            gt = self.env.cube_mask(self.gt_cube_id, "wrist", self.w, self.h)
            self.iou["cube_preclose"].append(self._visible(wr, gt))
        return ov, wr

    def _visible(self, wr, gt):
        """IoU over frames where the GT target covers >= MIN_GT_FRAC of the image (None otherwise: a few edge
        pixels as the bowl enters the view would dominate the mean)."""
        return _iou(wr, gt) if gt.sum() >= self.MIN_GT_FRAC * gt.size else None

    MIN_GT_FRAC = 0.005

    def summary(self) -> dict:
        return {k: (round(float(np.mean([x for x in v if x is not None])), 3)
                    if any(x is not None for x in v) else None) for k, v in self.iou.items()}


def _iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return None if u == 0 else float((a & b).sum() / u)
