"""Full pick-and-place pipeline (private/flow.md steps 0-6) with wrist-cam grip verification and retry.

    .venv/bin/python main/run_pipeline.py --color red --seed 0
    .venv/bin/python main/run_pipeline.py --episodes 10 --video outputs/pipeline.mp4
    .venv/bin/python main/run_pipeline.py --episodes 10 --fault offset      # first grasp 3 cm off -> retry
    ~/miniconda3/envs/air-pnp-train/bin/python main/run_pipeline.py --color red --policy-mode act   # needs checkpoints

  0 prompt        color name
  1 mask cube     overview RGB -> TargetFinder.find(color): reachable candidates only, smallest mask area
  2 above cube    --mv-mode learned (default with --policy-mode act): ACT mv-to-cube_v2 until the runtime wrist done
                  (scripts/eval_full_chain.py stage 1: done 3 frames + speed gate, settle 5 frames, re-check 0.20,
                  else resume); timeout 10 s -> scripted approach (counted as a fallback).
                  --mv-mode scripted: motions.approach(yaw=None): pre-grasp pose 6 cm above the cube top, no yaw
                  alignment. learned: a failed-grip exit re-runs step 2 + 3 from where the arm is (up to 2 regrasps,
                  as eval_full_chain) before the open / home / step-1 retry.
  3 grasp         ACT-grasp (or scripted motions.grasp: align yaw, descend, close, lift)   [closed loop, max steps]
  4 mask bowl     TargetFinder.find_bowl(overview RGB). The bowl is static: once per episode, with the arm at home
                  right after step 1 (the arm can hide it at the grasp done). Not found -> again at the grasp done,
                  then after go-home: the retry's go-home if not held, else carry_home (closed) and look there.
  - verify        verify_grasp with a pluggable GraspVerifier (main/verify.py; default: gripper value + wrist-cam
                  HSV cube mask over the lift + 0.3 s hold). Not held -> open, go home, back to step 1
                  (max pipeline.max_retries). Masks: BOTH cameras show the cube until "held", then BOTH show the bowl.
  5 above bowl    learned: ACT mv-to-bowl until planning.to_bowl.RuntimeDone (relaxed after 6 s); timeout 10 s ->
                  scripted move_above_bowl (fallback). scripted: motions.move_above_bowl(perceived center)
  6 place         ACT-place (or scripted motions.release): align, open                [closed loop, max steps]

Ground truth is used only for: the cube yaw (not perceived yet), the wrist-mask stubs during grasp/place (masks.py),
fault injection, and scoring (cube lifted / in bowl). Every such use is marked GT below.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "main"))

import numpy as np

from masks import MaskTracker, mask_to_rgb
from verify import make_verifier
from perception import TargetFinder
from planning import motions as M
from planning import mv as MV
from planning import to_bowl as TB
from policies import CheckpointMissing, add_runner_args, make_mv_policies, make_policies, runner_opts
from sim import add_config_args, config_from_args      # PickPlaceEnv: imported in main() (MuJoCo)

P = M.MotionParams()
# timeouts, retries and verifier settings: cfg.pipeline (configs/env.yaml `pipeline:`); CLI flags override

FAULT_OFFSET_M = 0.03

# learned mv stages: = scripts/eval_mv.py (run_mv, settle=True) and scripts/eval_full_chain.py (stages 1 / 3)
MV_TIMEOUT_S = 10.0          # eval_full_chain --mv-timeout-s; then the scripted approach (fallback)
MV_DONE_FRAMES = 3           # eval_mv.DONE_FRAMES: runtime wrist done (0.15 window) this many frames ...
MV_SPEED_GATE = 0.15         # ... and max |arm joint speed| < this [rad/s] ...
MV_SOFT_TIMEOUT_S = 4.0      # ... until this soft timeout (gate dropped)
MV_SETTLE_FRAMES = 5         # hold the measured q this long, then ...
MV_SETTLE_WINDOW = 0.20      # ... re-check the runtime done with this window (pass = hand off, else resume mv)
MAX_REGRASPS = 2             # eval_full_chain --max-regrasps: failed-grip exit -> step 2 + 3 again (learned mv only)
MTB_TIMEOUT_S = 10.0         # eval_full_chain.MTB_TIMEOUT_S; then scripted move_above_bowl (fallback)
MTB_SOFT_TIMEOUT_S = 6.0     # eval_to_bowl.SOFT_TIMEOUT_S: then RuntimeDone is relaxed (DONE_XY_SOFT)


class StepFailed(RuntimeError):
    def __init__(self, step, msg: str):
        super().__init__(f"step {step}: {msg}")
        self.step, self.msg = step, msg


class Recorder:
    """overview | wrist video frames (320x240 each), every `every` control steps."""

    def __init__(self, env, enabled: bool, every: int = 2, size=(320, 240)):
        self.env, self.enabled, self.every, self.size = env, enabled, every, size
        self.frames, self.k = [], 0

    def __call__(self, *_):
        if not self.enabled:
            return
        self.k += 1
        if self.k % self.every == 0:
            w, h = self.size
            self.frames.append(np.concatenate([self.env.render("overview", w, h), self.env.render("wrist", w, h)], 1))


# ====================================================================== shared helpers
def run_seg(env, seg, rec):
    M.run_segment(env, seg, rec)
    return seg


def state6(env) -> np.ndarray:
    return np.append(env.get_joint_positions(), env.get_gripper_state()["position"]).astype(np.float32)


def build_obs(env, policy, tracker) -> dict:
    obs = {"observation.state": state6(env)}
    if not policy.needs_images:
        return obs
    hw = getattr(policy, "image_hw", None) or (env.cfg.render.height, env.cfg.render.width)
    ov = env.render("overview", hw[1], hw[0])
    wr = env.render("wrist", hw[1], hw[0])
    ov_m, wr_m = tracker.update(ov, wr, env.camera_extrinsics("wrist"))
    obs.update({"observation.images.overview": ov, "observation.images.wrist": wr,
                "observation.images.overview_mask": mask_to_rgb(ov_m),
                "observation.images.wrist_mask": mask_to_rgb(wr_m)})
    return obs


def run_policy(env, policy, tracker, done_fn, max_steps, rec, on_step=None) -> dict:
    """Closed loop: obs -> policy.act -> env.step until done_fn holds for pipeline.done_hold_s, or max_steps
    (control steps at the sim control rate; env.steps(seconds) converts)."""
    streak = 0
    for t in range(max_steps):
        a = np.asarray(policy.act(build_obs(env, policy, tracker)), float)
        if a.shape != (6,):
            raise ValueError(f"policy action must have shape (6,), got {a.shape}")
        env.step(a)                                    # [5 arm rad, gripper joint] = env/ACT layout
        rec()
        cmd = env.gripper_joint_to_cmd(a[5])           # 0 open .. 1 closed
        if on_step is not None:
            on_step(cmd)
        streak = streak + 1 if done_fn(cmd) else 0
        if streak >= env.steps(env.cfg.pipeline.done_hold_s) and getattr(policy, "finished", True):
            return {"steps": t + 1, "done": True}
        if getattr(policy, "exit", None) and getattr(policy, "finished", True):    # e.g. PostCloseLift failed grip
            return {"steps": t + 1, "done": False, "exit": policy.exit}
    return {"steps": max_steps, "done": False}


def _size(policy):
    hw = getattr(policy, "image_hw", None)
    return (hw[1], hw[0]) if hw else None


# ====================================================================== steps
def step0_prompt(env, color: str) -> dict:
    color = color.strip().lower()
    known = [c for c in env.cfg.cubes.colors if c in env.cfg.perception.hsv]
    if color not in known:
        raise StepFailed(0, f"unknown color {color!r}; choose from {known}")
    return {"color": color}


def step1_mask_cube(env, finder, color: str) -> dict:
    res = finder.find(env.render("overview"), color)
    n_det = len(res["instances"])
    if n_det == 0:
        raise StepFailed(1, f"no {color} cube found in the overview image ({res.get('reason', '')})")
    if res["target"] is None:
        raise StepFailed(1, f"no reachable {color} cube ({n_det} detected, all outside reach; {res.get('reason', '')})")
    # GT: yaw is not perceived yet -> from the GT cube of this color nearest the perceived position (also gives
    # the cube id for the grasp-phase wrist-mask stub and for scoring). TODO: estimate yaw from the mask.
    same = [c for c in env.cube_poses() if c["color"] == color]
    gt = min(same, key=lambda c: np.linalg.norm(c["pos"][:2] - res["xyz"][:2]))
    return {"color": color, "mask": res["mask"], "xyz": np.asarray(res["xyz"], float), "n_detected": n_det,
            "n_reachable": sum(ok for ok, _ in res["reach"]), "yaw_gt": float(gt["yaw"]), "cube_id_gt": int(gt["id"]),
            "xy_err_cm_gt": float(np.linalg.norm(gt["pos"][:2] - res["xyz"][:2]) * 100)}


def step2_move_above_cube(env, r1: dict, rec) -> dict:
    seg = M.approach(env, env.get_joint_positions(), r1["xyz"][:2], None, P)     # no yaw alignment (flow step 2)
    if not seg.ik_ok:
        raise StepFailed(2, f"IK failed for the pre-grasp pose {seg.p_end.round(3)}")
    run_seg(env, seg, rec)
    return {"pregrasp": seg.p_end, "tcp_err_cm": float(np.linalg.norm(env.tcp_pose()[0] - seg.p_end) * 100)}


class MvMasks:
    """mv-to-cube mask source (= scripts/eval_mv.MvMasks, runtime, no GT): overview = the step-1 mask (home pose),
    wrist = planning.mv.WristTargetMask around the perceived target (also the done check)."""

    def __init__(self, env, r1: dict, size):
        import cv2
        self.w, self.h = size
        self.wm = MV.WristTargetMask(env, r1["color"], r1["xyz"], size)
        m = r1["mask"]
        if m.shape != (self.h, self.w):
            m = cv2.resize(m.astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_NEAREST) > 0
        self.ov = m
        self.wr = np.zeros((self.h, self.w), bool)

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        self.wr = self.wm.mask(rgb_wrist, T_wrist)
        return self.ov, self.wr


def step2_learned(env, policy, r1: dict, rec) -> dict:
    """ACT mv-to-cube from the current pose (eval_mv.run_mv, settle=True). Trigger: runtime wrist done on
    MV_DONE_FRAMES frames + speed gate (dropped after MV_SOFT_TIMEOUT_S); then flush the queue, hold the measured q
    MV_SETTLE_FRAMES, re-check with MV_SETTLE_WINDOW: pass -> hand off, fail -> resume. Timeout -> scripted approach."""
    masks = MvMasks(env, r1, _size(policy))
    policy.reset({})
    max_steps, soft = env.steps(MV_TIMEOUT_S), env.steps(MV_SOFT_TIMEOUT_S)
    phase, streak, k, q_hold, latched, resettles, n = "mv", 0, 0, None, False, 0, 0
    for t in range(max_steps):
        obs = build_obs(env, policy, masks)
        n = t + 1
        if phase == "mv":
            slow = float(np.abs(env.get_joint_velocities()).max()) < MV_SPEED_GATE
            done = MV.wrist_done(masks.wr, MV.DONE_WINDOW_RUNTIME)["done"]
            streak = streak + 1 if done and (slow or t >= soft) else 0
            if streak >= MV_DONE_FRAMES:
                phase, k, q_hold = "settle", 0, env.get_joint_positions()
                policy.reset({})                           # flush the queue
        if phase == "settle":
            if k >= MV_SETTLE_FRAMES:
                if MV.wrist_done(masks.wr, MV_SETTLE_WINDOW)["done"]:
                    latched = True
                    break
                phase, streak, resettles = "mv", 0, resettles + 1
                policy.reset({})
            else:
                k += 1
                env.step(np.append(q_hold, env.grip_pregrasp))
                rec()
                continue
        env.step(np.asarray(policy.act(obs), float))
        rec()
    out = {"done": latched, "steps": n, "resettles": resettles, "fallback": False}
    if not latched:                                        # timeout -> the scripted move (fallback)
        out.update(step2_move_above_cube(env, r1, rec), fallback=True)
    return out


def step5_learned(env, policy, tracker, r4: dict, rec) -> dict:
    """ACT mv-to-bowl (eval_full_chain.run_mtb): until TB.RuntimeDone (relaxed after MTB_SOFT_TIMEOUT_S); timeout ->
    scripted move_above_bowl (fallback). Masks: the pipeline tracker, already on the bowl (verify said held)."""
    assert tracker.phase == "bowl", "mv-to-bowl before the grasp was verified"
    policy.reset({})
    d = TB.RuntimeDone(env, r4["center"])
    done, relaxed, n = False, False, 0
    for t in range(env.steps(MTB_TIMEOUT_S)):
        if not relaxed and t >= env.steps(MTB_SOFT_TIMEOUT_S):
            d.relax()
            relaxed = True
        env.step(np.asarray(policy.act(build_obs(env, policy, tracker)), float))
        rec()
        n = t + 1
        if d.update(env.get_joint_positions()):
            done = True
            break
    out = {"done": done, "relaxed": relaxed and done, "steps": n, "fallback": False}
    if not done:
        out.update(step5_move_above_bowl(env, None, r4, rec), fallback=True)
    out["tcp_err_cm"] = float(np.linalg.norm(env.tcp_pose()[0] - env.bowl_place_pos(r4["center"][:2])) * 100)
    return out


def step3_grasp(env, policy, tracker, verifier, r1: dict, rec, fault_drop=False) -> dict:
    """Closed-loop grasp. Feeds the lift frames to the verifier; starts method A / wrist tracking at the close."""
    tracker.set_cube(r1["mask"], r1["xyz"], r1["yaw_gt"], r1["cube_id_gt"], r1["color"])
    verifier.begin(env, tracker)
    policy.reset({"env": env, "target_xyz": r1["xyz"], "yaw": r1["yaw_gt"], "phase": "grasp", "params": P})
    z_grasp = M.grasp_pos(env, r1["xyz"][:2], P)[2]
    z_lifted = z_grasp + 0.8 * P.lift_height
    n_lift = {"n": 0}

    def on_step(cmd):
        if cmd > 0.9:
            tracker.on_close()                     # TCP->cube offset fixed at the close (method A)
            if env.tcp_pose()[0][2] > z_grasp + 0.01:          # lift window
                verifier.observe(env, tracker, "lift")
                n_lift["n"] += 1

    def done(cmd):           # lifted + gripper commanded closed and no longer moving (no GT)
        return (env.tcp_pose()[0][2] > z_lifted and cmd > 0.9
                and abs(env.get_gripper_state()["velocity"]) < 0.05)

    out = run_policy(env, policy, tracker, done, env.steps(env.cfg.pipeline.grasp_timeout_s), rec, on_step)
    if fault_drop:           # test fault: open right after the lift, then close again (empty)
        q = env.get_joint_positions()
        run_seg(env, _hold_seg(env, q, env.grip_open, 0.3), rec)
        run_seg(env, _hold_seg(env, q, env.grip_closed, 0.3), rec)
    out["n_lift"] = n_lift["n"]
    out["post_close_lift"] = getattr(policy, "handoff", None)     # PostCloseLift hand-off, else None
    out["failed_grip"] = getattr(policy, "failed_grip", None)     # PostCloseLift failed-grip exit (-> retry)
    return out


def step4_mask_bowl(env, finder) -> dict:
    res = finder.find_bowl(env.render("overview"))
    if res["center"] is None:
        raise StepFailed(4, f"bowl not found in the overview image ({res['n_found']} candidates)")
    return {"mask": res["mask"], "center": np.asarray(res["center"], float), "fit_iou": res["fit_iou"],
            "center_err_cm_gt": float(np.linalg.norm(res["center"][:2] - env.bowl_xy) * 100)}


def verify_grasp(env, tracker, verifier, rec) -> dict:
    """Hold still (gripper closed) for verifier.hold_s, feeding frames to the verifier, then decide.
    "held" -> both cameras switch to the bowl mask; otherwise the masks stay on the cube (caller retries)."""
    q = env.get_joint_positions()
    for a in _hold_seg(env, q, env.grip_closed, verifier.hold_s).actions:
        env.step(a)
        rec()
        verifier.observe(env, tracker, "hold")
    res = verifier.decide()
    res["verifier"] = verifier.name
    if res["held"] and tracker.bowl_ov is not None:      # bowl not perceived yet: the caller switches later
        tracker.switch_to_bowl()
    return res


def carry_home(env, rec):
    """Bowl not perceived yet but the cube is held: go home with the gripper CLOSED (M.go_home opens it), so the
    overview sees the bowl unoccluded."""
    seg = M.go_home(env, env.get_joint_positions(), P)
    for a in seg.actions:
        a = np.array(a, float)
        a[5] = env.grip_closed
        env.step(a)
        rec()


def retry_reset(env, rec):
    """flow retry path: open the gripper, go home (then the caller goes back to step 1)."""
    q = env.get_joint_positions()
    run_seg(env, _hold_seg(env, q, env.grip_open, 0.5), rec)
    run_seg(env, M.go_home(env, env.get_joint_positions(), P), rec)


def step5_move_above_bowl(env, r1: dict, r4: dict, rec) -> dict:
    q = env.get_joint_positions()
    seg = M.move_above_bowl(env, q, r4["center"][:2], env.kin.yaw(q), P)        # keep the current wrist roll
    if not seg.ik_ok:
        raise StepFailed(5, f"IK failed for the place pose {seg.p_end.round(3)}")
    run_seg(env, seg, rec)
    return {"place_pos": seg.p_end, "tcp_err_cm": float(np.linalg.norm(env.tcp_pose()[0] - seg.p_end) * 100)}


def step6_place(env, policy, tracker, r1: dict, r4: dict, rec) -> dict:
    assert tracker.phase == "bowl", "place before the grasp was verified"
    policy.reset({"env": env, "target_xyz": r4["center"], "yaw": r1["yaw_gt"], "phase": "place", "params": P})
    pc = env.cfg.pipeline
    need = env.steps(pc.place_settle_s)
    open_for = {"n": 0}

    def done(cmd):   # gripper commanded open and actually open for pipeline.place_settle_s (cube released + settled)
        is_open = cmd < 0.1 and env.get_gripper_state()["closure"] < 0.5
        open_for["n"] = open_for["n"] + 1 if is_open else 0
        return open_for["n"] >= need

    out = run_policy(env, policy, tracker, done, env.steps(pc.place_timeout_s), rec)
    if not out["done"]:
        raise StepFailed(6, f"place not finished within {pc.place_timeout_s} s (gripper open + settled)")
    return out


def _hold_seg(env, q, grip, seconds):
    seg = M.Segment("hold")
    seg.hold("hold", q, grip, seconds, env.control_dt)
    return seg


# ====================================================================== episode
class PhaseTimer:
    """Accumulates sim time (env.time) and wall time per phase: with timer("grasp"): ..."""

    def __init__(self, env):
        self.env, self.sim, self.wall = env, {}, {}

    def __call__(self, name):
        self.name = name
        return self

    def __enter__(self):
        import time
        self._t = (self.env.time, time.perf_counter(), self.name)

    def __exit__(self, *exc):
        import time
        t_sim, t_wall, name = self._t
        self.sim[name] = self.sim.get(name, 0.0) + self.env.time - t_sim
        self.wall[name] = self.wall.get(name, 0.0) + time.perf_counter() - t_wall
        return False


def run_episode(env, finder, grasp_pol, place_pol, verifier, color, seed, rec, fault="none",
                fault_attempts=1, verbose=True, mv_pol=None, mtb_pol=None) -> dict:
    """One pipeline run. log: ok, failed_step, reason, attempts (per grasp try), phase_sim_s / phase_wall_s.
    mv_pol / mtb_pol: learned steps 2 / 5 (make_mv_policies), None = scripted."""
    say = print if verbose else (lambda *a, **k: None)
    max_retries = env.cfg.pipeline.max_retries
    env.reset(seed=seed)
    T = PhaseTimer(env)
    log = {"seed": seed, "color": color, "ok": False, "failed_step": None, "reason": "", "attempts": []}
    tracker = MaskTracker(env, _size(grasp_pol), grasp_dz=P.grasp_dz)
    r4 = None
    try:
        r0 = step0_prompt(env, color)
        for attempt in range(max_retries + 1):
            with T("1_mask_cube"):
                r1 = step1_mask_cube(env, finder, r0["color"])
            say(f"  [try {attempt}] 1 mask cube : {r1['n_detected']} detected, {r1['n_reachable']} reachable -> "
                  f"xyz {r1['xyz'].round(3)} (GT xy err {r1['xy_err_cm_gt']:.2f} cm)")
            if r4 is None:          # bowl is static: perceive it with the arm at home (attempt 0, or after go-home)
                with T("4_mask_bowl"):
                    try:
                        r4 = step4_mask_bowl(env, finder)
                        r4["where"] = "home"
                        say(f"  [try {attempt}] 4 mask bowl : center {r4['center'].round(3)} "
                            f"(GT err {r4['center_err_cm_gt']:.2f} cm) [at home]")
                    except StepFailed as e:
                        say(f"  [try {attempt}] 4 mask bowl : {e.msg} [at home] -> again at the grasp done / after go-home")
            faulty = attempt < fault_attempts
            if faulty and fault == "offset":        # test fault: grasp 3 cm off target (along the cube yaw)
                y = r1["yaw_gt"]
                r1 = dict(r1, xyz=r1["xyz"] + FAULT_OFFSET_M * np.array([np.cos(y), np.sin(y), 0.0]))
            regrasps = []
            while True:
                with T("2_above_cube"):
                    if mv_pol is None:
                        r2 = step2_move_above_cube(env, r1, rec)
                    else:
                        r2 = step2_learned(env, mv_pol, r1, rec)
                        say(f"  [try {attempt}] 2 above cube: mv-to-cube {'done' if r2['done'] else 'TIMEOUT -> scripted'}"
                            f" in {r2['steps']} steps (resettles {r2['resettles']})")
                with T("3_grasp"):
                    r3 = step3_grasp(env, grasp_pol, tracker, verifier, r1, rec,
                                     fault_drop=faulty and fault == "drop")
                if mv_pol is None or r3.get("exit") != "failed_grip" or len(regrasps) >= MAX_REGRASPS:
                    break
                regrasps.append({"failed_grip": r3["failed_grip"], "grasp_steps": r3["steps"]})
                say(f"  [try {attempt}] 3 grasp     : failed grip {r3['failed_grip']} -> regrasp {len(regrasps)} "
                    f"(step 2 + 3 from here)")
            if r4 is None:                          # not found at home: try at the grasp done (old behavior) ...
                with T("4_mask_bowl"):
                    try:
                        r4 = step4_mask_bowl(env, finder)
                        r4["where"] = "grasp done"
                        say(f"  [try {attempt}] 4 mask bowl : center {r4['center'].round(3)} "
                            f"(GT err {r4['center_err_cm_gt']:.2f} cm) [at the grasp done]")
                    except StepFailed as e:             # ... else after go-home (held: carry_home; not: the retry)
                        say(f"  [try {attempt}] 4 mask bowl : {e.msg} [at the grasp done] -> again after go-home")
            if r4 is not None:
                tracker.set_bowl(r4["mask"], r4["center"])
            with T("verify"):
                rv = (verify_grasp(env, tracker, verifier, rec) if r3["done"] else
                      {"held": False, "timeout": True} if not r3.get("exit") else {"held": False, "exit": r3["exit"]})
            held_gt = bool(env.cube_pose(r1["cube_id_gt"])["pos"][2] > env.cfg.cubes.size / 2 + 0.03)   # GT, scoring
            rv.update(attempt=attempt, fault=fault if faulty else "none", held_gt=held_gt, grasp_steps=r3["steps"],
                      regrasps=regrasps)
            if mv_pol is not None:
                rv.update(mv_done=r2["done"], mv_steps=r2["steps"], mv_fallback=r2["fallback"])
            log["attempts"].append(rv)
            if rv.get("exit"):
                say(f"  [try {attempt}] 3 grasp     : {rv['exit']} exit (scripted open + rise) -> not held")
            elif rv.get("timeout"):
                say(f"  [try {attempt}] 3 grasp     : not finished within {env.cfg.pipeline.grasp_timeout_s} s -> not held")
            else:
                extra = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rv.items()
                         if k in ("vision", "gripper", "lift_frac", "n_lift", "hold_area_rel", "hold_area_cv",
                                  "hold_dist_rel")}
                say(f"  [try {attempt}] verify      : {'HELD' if rv['held'] else 'NOT HELD'} {extra} (GT held {held_gt})")
            if rv["held"]:
                if r4 is None:                      # held, bowl still unknown: carry the cube home and look there
                    with T("4_mask_bowl"):
                        carry_home(env, rec)
                        r4 = step4_mask_bowl(env, finder)          # not found here -> StepFailed(4)
                        r4["where"] = "home (carried)"
                    say(f"  [try {attempt}] 4 mask bowl : center {r4['center'].round(3)} "
                        f"(GT err {r4['center_err_cm_gt']:.2f} cm) [home, cube carried]")
                    tracker.set_bowl(r4["mask"], r4["center"])
                    tracker.switch_to_bowl()
                break
            if attempt == max_retries:
                raise StepFailed("verify", f"cube not held after {max_retries + 1} attempts (max retries {max_retries})")
            say(f"  [try {attempt}] retry       : open, go home, back to step 1")
            with T("retry"):
                retry_reset(env, rec)
        with T("5_above_bowl"):
            r5 = step5_move_above_bowl(env, r1, r4, rec) if mtb_pol is None else \
                step5_learned(env, mtb_pol, tracker, r4, rec)
        if mtb_pol is None:
            say(f"  5 above bowl  : TCP err {r5['tcp_err_cm']:.2f} cm")
        else:
            say(f"  5 above bowl  : mv-to-bowl {'done' if r5['done'] else 'TIMEOUT -> scripted'} in {r5['steps']} steps"
                f"{' (relaxed)' if r5['relaxed'] else ''}, TCP err {r5['tcp_err_cm']:.2f} cm")
            log["mtb"] = {k: r5[k] for k in ("done", "relaxed", "steps", "fallback", "tcp_err_cm")}
        with T("6_place"):
            r6 = step6_place(env, place_pol, tracker, r1, r4, rec)
        say(f"  6 place       : done in {r6['steps']} steps")
        with T("home"):
            run_seg(env, M.go_home(env, env.get_joint_positions(), P), rec)
        log["ok"] = env.cube_in_bowl(r1["cube_id_gt"])                    # GT success check
        log["reason"] = "cube in bowl" if log["ok"] else "pipeline finished but the cube is not in the bowl"
    except StepFailed as e:
        log["failed_step"], log["reason"] = e.step, e.msg
        say(f"  STOP at step {e.step}: {e.msg}")
    log["bowl_where"] = None if r4 is None else r4.get("where")
    log["phase_sim_s"] = {k: round(v, 3) for k, v in T.sim.items()}
    log["phase_wall_s"] = {k: round(v, 3) for k, v in T.wall.items()}
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--color", help="color prompt (default: random palette color per episode)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1, help="seeds seed .. seed+N-1")
    ap.add_argument("--video", help="write overview | wrist video (all episodes) to this .mp4")
    ap.add_argument("--policy-mode", choices=["act", "scripted"], default="scripted")
    ap.add_argument("--prompt", choices=["random", "reachable"], default="random",
                    help="color prompt when --color is not given. random (default, runtime behavior): any palette "
                         "color; no reachable cube of it -> step-1 refusal (a failure). reachable (evals): draw only "
                         "among colors with a reachable perceived cube at home; none -> the seed is skipped")
    ap.add_argument("--mv-mode", choices=["learned", "scripted"], default=None,
                    help="steps 2 / 5: learned = ACT mv-to-cube_v2 / mv-to-bowl (+ scripted fallback on timeout), "
                         "scripted = planned moves. Default: learned with --policy-mode act, else scripted")
    add_runner_args(ap)
    ap.add_argument("--max-retries", type=int, default=None,
                    help="grasp retries after a failed grip check (default: pipeline.max_retries)")
    ap.add_argument("--fault", choices=["none", "offset", "drop"], default="none",
                    help="test: offset = grasp 3 cm off target, drop = open right after the lift")
    ap.add_argument("--fault-attempts", type=int, default=1, help="apply --fault to the first N attempts")
    ap.add_argument("--verifier", choices=["gripper", "vlm"], default=None,
                    help="grasp verifier (main/verify.py; default: pipeline.verify.verifier): "
                         "gripper = gripper value + wrist-cam cube mask")
    ap.add_argument("--log-json", help="write per-episode / per-attempt results to this JSON file")
    args = ap.parse_args()

    try:
        grasp_pol, place_pol = make_policies(args.policy_mode, runner=runner_opts(args),
                                             post_close_lift=args.grasp_post_close_lift)
    except CheckpointMissing as e:
        sys.exit(f"[policy-mode act] {e}")
    if args.mv_mode is None:
        args.mv_mode = "learned" if args.policy_mode == "act" else "scripted"
    try:
        mv_pol, mtb_pol = make_mv_policies(args.mv_mode, runner=runner_opts(args))
    except CheckpointMissing as e:
        sys.exit(f"[mv-mode learned] {e}")

    cfg = config_from_args(args)
    if args.max_retries is not None:
        cfg.pipeline.max_retries = args.max_retries
    if args.verifier is not None:
        cfg.pipeline.verify.verifier = args.verifier
    verifier = make_verifier(cfg.pipeline.verify)
    cfg.render_obs = False
    from sim import PickPlaceEnv
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    rec = Recorder(env, enabled=bool(args.video))
    palette = list(cfg.cubes.colors)
    logs = []
    for ep in range(args.episodes):
        seed = args.seed + ep
        if args.color or args.prompt == "random":
            color = args.color or palette[np.random.default_rng(seed).integers(len(palette))]
        else:                                   # --prompt reachable: perception at home, no GT
            env.reset(seed=seed)
            rgb = env.render("overview")
            ok = [c for c in palette if finder.find(rgb, c)["target"] is not None]
            if not ok:
                print(f"episode {ep} seed {seed}: skip (no color with a reachable perceived cube)")
                logs.append({"seed": seed, "skip": "no reachable color", "ok": False, "attempts": [],
                             "failed_step": None})
                continue
            color = ok[np.random.default_rng(seed).integers(len(ok))]
        print(f"episode {ep} seed {seed} color {color} [{args.policy_mode}, mv {args.mv_mode}, fault={args.fault}]")
        try:
            log = run_episode(env, finder, grasp_pol, place_pol, verifier, color, seed, rec,
                              args.fault, args.fault_attempts, mv_pol=mv_pol, mtb_pol=mtb_pol)
        except NotImplementedError as e:
            sys.exit(f"[verifier {cfg.pipeline.verify.verifier}] {e}")
        print(f"  -> {'SUCCESS' if log['ok'] else 'FAIL'}: {log['reason']}")
        logs.append(log)

    if args.video and rec.frames:
        import imageio.v2 as imageio
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, rec.frames, fps=round(1 / (env.control_dt * rec.every)), quality=7, macro_block_size=8)
        print(f"saved video {args.video} ({len(rec.frames)} frames)")
    if args.log_json:
        import json
        Path(args.log_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log_json).write_text(json.dumps(logs, indent=1, default=float))

    skips = [l for l in logs if "skip" in l]
    logs = [l for l in logs if "skip" not in l]          # skipped seeds (--prompt reachable) are not episodes
    if skips:
        print(f"skipped {len(skips)} seed(s): {[l['seed'] for l in skips]} (no color with a reachable perceived cube)")
    if not logs:
        return
    n_ok = sum(l["ok"] for l in logs)
    stops = {}
    for l in logs:
        if l["failed_step"] is not None:
            stops[str(l["failed_step"])] = stops.get(str(l["failed_step"]), 0) + 1
    att = [a for l in logs for a in l["attempts"]]
    agree = sum(a["held"] == a["held_gt"] for a in att)
    print(f"\npolicy={args.policy_mode} mv={args.mv_mode} fault={args.fault}  episodes={len(logs)}  success={n_ok}/{len(logs)} "
          f"({n_ok / len(logs):.0%})  stopped at: {stops or 'none'}")
    print(f"grip check: {len(att)} attempts, decision = GT held in {agree}/{len(att)}  "
          f"(held {sum(a['held'] for a in att)}, GT held {sum(a['held_gt'] for a in att)}, "
          f"retries {sum(max(len(l['attempts']) - 1, 0) for l in logs)}, "
          f"regrasps {sum(len(a.get('regrasps', [])) for a in att)})")
    where = [l.get("bowl_where") for l in logs if l.get("bowl_where")]
    print(f"bowl perceived: at home {where.count('home')}, at the grasp done {where.count('grasp done')}, "
          f"home with the cube carried {where.count('home (carried)')}")
    if args.mv_mode == "learned":
        print(f"learned mv: step-2 fallbacks {sum(bool(a.get('mv_fallback')) for a in att)}/{len(att)}, "
              f"step-5 fallbacks {sum(bool(l.get('mtb', {}).get('fallback')) for l in logs)}/"
              f"{sum('mtb' in l for l in logs)}")


if __name__ == "__main__":
    main()
