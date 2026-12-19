"""Record the mv-to-bowl (learned carry) and place v2 (release) datasets. Shared start sampler / expert: planning/to_bowl.py
(carry) and planning/place2.py (release).

    PY=~/miniconda3/envs/air-pnp-train/bin/python
    $PY scripts/record_to_bowl.py --policy mv-to-bowl --episodes 10 --seed 92000 --out data/mtb_test
    $PY scripts/record_to_bowl.py --policy place2     --episodes 10 --seed 95000 --out data/place2_test
    $PY scripts/record_demos.py --check data/mtb_test

Storage / features / recorder = record_demos.record() unchanged (dataset policy "place": same features, bowl masks;
meta/air_pnp_info.json "variant" says which one). Seeds: mv-to-bowl 92000-94999, place v2 95000-97999.

Masks (= runtime, review #2): overview = ONE static bowl mask, the step-4 HSV mask perceived from the home pose, in
every frame; wrist = GT bowl segmentation, holes filled (the runtime's GT stub).
Setup grasp noise (review #2): the scripted grasp aims at the cube xy + N(0, 0.6 cm) (clipped 1.2 cm), yaw + U(+-8 deg).

mv-to-bowl episode:
  setup (unrecorded): to_bowl.sample_post_lift = hover start -> scripted grasp (cut at close-settle + 10 = grasp_v4)
        -> scripted post_close_lift. Start kinds: 50 % post-lift as is; 25 % random held pose (unrecorded carry to
        joints U(80 % of the ranges), TCP >= 9 cm, no contact); 25 % near-goal (end pose + per-joint U(+-s),
        s ~ U(NEAR_NOISE)).
  recorded: PRE_HOLD frames at the start (0..3), stateless feedback (to_bowl.feedback_action) to the FIXED end pose
        (place pose over the perceived bowl center, roll 0) until converged, END_HOLD frames (10..15) of the same expert.
  Dry run first (no rendering; rejects contacts / a dropped cube / no convergence / joint jumps), then the deterministic
  re-setup and the recorded run, checked to reproduce the dry run.
place v2 episode:
  setup (unrecorded): sample_post_lift -> carry (to_bowl expert) to a start pose around the mv-to-bowl end: TCP at the
        release target + (xy U(+-4 cm), z U(START_DZ)), roll U(+-15 deg), + joint noise N(0, 0.02 rad); INSIDE_FRAC
        of the episodes start already inside the open tolerance (xy disk INSIDE_R, z +-INSIDE_DZ). Hold SETTLE_FRAMES.
  recorded: place2 feedback toward the release target (TCP place pose over the perceived bowl center; no GT grip
        offset) -> at goal (TCP within 1.5 cm xy / 1 cm z) for DWELL_FRAMES -> open (arm held) -> hold open
        >= OPEN_HOLD_MIN frames and until the cube has settled (SETTLE_SPEED for SETTLE_HOLD_S) or the timeout.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("record_demos", ROOT / "scripts" / "record_demos.py")
RD = importlib.util.module_from_spec(_spec)
sys.modules["record_demos"] = RD
_spec.loader.exec_module(RD)

import numpy as np

from planning import motions as M
from planning import place2 as P2
from planning import to_bowl as TB
from sim import add_config_args

# mv-to-bowl
NEAR_FRAC = 0.25               # start kinds (review #2): 50 % post-lift, 25 % random held pose, 25 % near-goal
RANDOM_FRAC = 0.25
RANDOM_JOINT_FRAC = 0.8        # random held poses: joints U within this fraction of the actuator ranges ...
RANDOM_MIN_TCP_Z = 0.09        # ... TCP at least this high [m] (held cube bottom ~3 cm below the TCP)
NEAR_NOISE = (0.1, 0.4)        # [rad], per joint U(+-s) around the end pose (as mv v2)
PRE_HOLD_FRAMES = (0, 3)
END_HOLD_FRAMES = (10, 15)
TIMEOUT_S = 10.0
START_TRIES = 30
MAX_TCP_ERR = 0.008            # final TCP vs end pose [m] (servo sag under the cube load ~3-5 mm)
# place v2
START_XY = 0.04                # held cube xy offset from the perceived bowl center, U(+-) [m]
START_DZ = (-0.01, 0.015)      # TCP z offset from the release height [m]
START_ROLL_DEG = 15.0
INSIDE_FRAC = 0.25
INSIDE_R = 0.010               # inside starts: TCP within this of the release target (open tolerance 0.015)
INSIDE_DZ = 0.005
START_JOINT_SIGMA = 0.02       # place v2 start: + N(0, this) per arm joint [rad] (review #2)
SETTLE_FRAMES = 8              # unrecorded hold at the start pose (damps the carry)
PLACE_TIMEOUT_S = 6.0
VARIANT = {"policy": None}
TASK = {"mv-to-bowl": "move the held cube above the masked bowl", "place2": "place into the masked bowl"}


def bowl_masks(env, s):
    """= runtime (main/masks.MaskTracker, bowl phase): overview = ONE static mask, the step-4 HSV bowl mask perceived
    from the home pose, every frame; wrist = GT bowl segmentation, holes filled (the runtime's GT stub)."""
    ov = np.asarray(s["bowl_mask"], bool)
    h, w = env.cfg.render.height, env.cfg.render.width
    if ov.shape != (h, w):
        import cv2
        ov = cv2.resize(ov.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return lambda so, sw: (ov, RD._fill_holes(env.bowl_mask("wrist", seg=sw)))


def drive(env, cid, q_goal, max_steps, grip=None):
    """Unrecorded carry with the to_bowl expert. Returns (converged, contact)."""
    g = env.grip_closed if grip is None else grip
    for _ in range(max_steps):
        a, _ = TB.feedback_action(env, env.get_joint_positions(), q_goal)
        env.step(np.append(a, g))
        if TB.bad_contacts(env, cid):
            return False, True
        if np.abs(q_goal - env.get_joint_positions()[:5]).max() < TB.CONV_TOL:
            return True, False
    return False, False


# ====================================================================== mv-to-bowl
def draw_kind(rng) -> str:
    u = rng.random()
    return "near" if u < NEAR_FRAC else "random" if u < NEAR_FRAC + RANDOM_FRAC else "post_lift"


def mtb_plan(env, s, e, rng, kind):
    """Draw the start kind + holds, dry-run the expert. Returns the plan or {"bad": why}."""
    lo, hi = env.model.actuator_ctrlrange[env.arm_act].T
    near = kind != "post_lift"
    s_near = float(rng.uniform(*NEAR_NOISE)) if kind == "near" else None
    if kind == "near":
        q_near = np.clip(e["q"] + rng.uniform(-s_near, s_near, 5), lo, hi)
    elif kind == "random":
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * RANDOM_JOINT_FRAC
        for _ in range(200):                                  # cheap FK rejection, kind kept
            q_near = rng.uniform(mid - half, mid + half)
            if env.kin.fk(q_near)[0][2] >= RANDOM_MIN_TCP_Z:
                break
        else:
            return {"bad": "random start TCP too low"}
    else:
        q_near = None
    n_pre = int(rng.integers(PRE_HOLD_FRAMES[0], PRE_HOLD_FRAMES[1] + 1))
    n_end = int(rng.integers(END_HOLD_FRAMES[0], END_HOLD_FRAMES[1] + 1))
    pl = {"kind": kind, "near": near, "s_near": s_near, "q_near": q_near, "n_pre": n_pre, "n_end": n_end}
    r = mtb_run(env, s, e, pl, rec=None)
    pl["q_dry"] = r.get("q_end")
    return pl if r["bad"] is None else {"bad": r["bad"]}


def mtb_setup(env, s, pl):
    TB.run_post_lift(env, s)
    if pl["near"]:
        conv, hit = drive(env, s["cid"], pl["q_near"], env.steps(TIMEOUT_S))
        if hit or not conv:
            return f"{pl['kind']} start: contact" if hit else f"{pl['kind']} start: no convergence"
        if not TB.held(env, s["cid"]):
            return f"{pl['kind']} start: dropped"
    return None


def mtb_run(env, s, e, pl, rec):
    """Setup + expert run, recorded if rec. Same function for the dry run and the recording (= identical actions)."""
    bad = mtb_setup(env, s, pl)
    if bad:
        return {"bad": bad}
    if rec is not None:
        rec.reset_state()
    g, q_goal, cid = env.grip_closed, e["q"], s["cid"]
    q0 = env.get_joint_positions()
    acts, phs = [], []

    def do(a, ph):
        a6 = np.append(a, g)
        if rec is not None:
            rec.frame(a6, ph)
        env.step(a6)
        acts.append(np.asarray(a, float)); phs.append(ph)

    for _ in range(pl["n_pre"]):
        do(q0[:5].copy(), "pre_hold")
    conv, hit = None, None
    for t in range(env.steps(TIMEOUT_S)):
        a, ph = TB.feedback_action(env, env.get_joint_positions(), q_goal)
        do(a, ph)
        hit = TB.bad_contacts(env, cid)
        if hit:
            break
        if np.abs(q_goal - env.get_joint_positions()[:5]).max() < TB.CONV_TOL:
            conv = len(acts)
            break
    if not hit and conv is not None:
        for _ in range(pl["n_end"]):
            a, _ = TB.feedback_action(env, env.get_joint_positions(), q_goal)
            do(a, "end_hold")
            hit = hit or TB.bad_contacts(env, cid)
    arm = np.vstack([q0[:5]] + acts)
    jump = float(np.abs(np.diff(arm, axis=0)).max())
    err = float(np.linalg.norm(env.tcp_pose()[0] - e["tcp"]))
    bad = ("path contact" if hit else "no convergence" if conv is None else
           f"joint jump > {RD.MAX_JOINT_JUMP}" if jump > RD.MAX_JOINT_JUMP else
           "final TCP error" if err > MAX_TCP_ERR else "dropped" if not TB.held(env, cid) else None)
    return {"bad": bad, "conv": conv, "jump": jump, "err": err, "q_end": env.get_joint_positions(), "acts": acts,
            "phs": phs, "q0": q0}


def mtb_episode(env, finder, ds, seed, rng, P):
    why = {}
    kind = draw_kind(rng)                                 # drawn once: rejections must not skew the kind mix
    for tries in range(1, START_TRIES + 1):
        s = TB.sample_post_lift(env, finder, seed, rng, P)
        if "skip" in s:
            return s                                      # scene-level (target / bowl / grasp): next seed
        e = TB.end_pose(env, s["bowl_c"])
        if e is None:
            return {"skip": "no end pose IK"}
        pl = mtb_plan(env, s, e, rng, kind)
        if "bad" not in pl:
            break
        why[pl["bad"]] = why.get(pl["bad"], 0) + 1
    else:
        return {"skip": "no valid start"}
    rec = RD.EpisodeRecorder(env, ds, TASK["mv-to-bowl"], bowl_masks(env, s))
    rec.target_id = s["cid"]
    r = mtb_run(env, s, e, pl, rec)
    replay_dev = float(np.abs(r["q_end"] - pl["q_dry"]).max()) if r["bad"] is None else None
    ok = r["bad"] is None and replay_dev < 1e-4
    p0 = np.asarray(rec.start_tcp)
    return {"color": s["color"], "target_id": s["cid"], "success": ok, "variant": "mv-to-bowl",
            "start_kind": pl["kind"], "near_noise_rad": pl["s_near"],
            "start_q": np.round(r["q0"], 4).tolist(), "start_tcp": np.round(p0, 4).tolist(),
            "grip_offset_cm": np.round(s["grip_offset"] * 100, 2).tolist(),
            "grasp_noise_xy_cm": np.round(s["grasp_noise_xy"] * 100, 2).tolist(),
            "grasp_noise_yaw_deg": round(float(np.degrees(s["grasp_noise_yaw"])), 2),
            "end_q": np.round(e["q"], 4).tolist(), "end_tcp": np.round(e["tcp"], 4).tolist(),
            "pre_hold_frames": pl["n_pre"], "converged_frame": r["conv"], "end_hold_frames": pl["n_end"],
            "via_lift_frames": int(sum(p == "via_lift" for p in r["phs"])), "max_joint_jump_rad": r["jump"],
            "final_tcp_err_mm": r["err"] * 1000, "replay_dev_rad": replay_dev, "ik_ok": True,
            "bowl_xy_perceived": s["bowl_c"][:2].round(4).tolist(),
            "bowl_xy_err_cm": float(np.linalg.norm(s["bowl_c"][:2] - env.bowl_xy) * 100),
            "end_tcp_to_bowl_gt_cm": float(np.linalg.norm(env.tcp_pose()[0][:2] - env.bowl_xy) * 100),
            "end_cube_to_bowl_gt_cm": float(np.linalg.norm(env.cube_pose(s["cid"])["pos"][:2] - env.bowl_xy) * 100),
            "target_pos_perceived": s["xyz"].round(4).tolist(), "hover_q": np.round(s["q_hover"], 4).tolist(),
            "grasp_timing": s["timing"], "start_tries": tries, "start_rejects": why,
            **RD.scene_meta(env), "mask_source": "gt-seg (bowl, holes filled)", "mask_lost": rec.mask_lost,
            "n_frames": rec.n, "start_sim_state": rec.start_state, "reason": "ok" if ok else r["bad"]}


# ====================================================================== place v2
def place_start_pose(env, s, rng, inside: bool):
    """Arm joints putting the held cube at the sampled start offset (current grip offset, roll varied)."""
    p_rel = P2.release_tcp(env, s["bowl_c"][:2])
    if inside:
        r, a = INSIDE_R * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
        dxy, dz = r * np.array([np.cos(a), np.sin(a)]), rng.uniform(-INSIDE_DZ, INSIDE_DZ)
    else:
        dxy, dz = rng.uniform(-START_XY, START_XY, 2), rng.uniform(*START_DZ)
    p = p_rel.copy()
    p[:2] += dxy
    p[2] += dz
    roll = np.radians(rng.uniform(-START_ROLL_DEG, START_ROLL_DEG))
    r = env.ik(p)
    if not r.success:
        return None, {"dxy": dxy, "dz": dz, "roll": roll}
    q = np.array(r.q, float)[:5]
    q[4] = roll
    if np.linalg.norm(env.kin.fk(q)[0] - p) > 2e-3:
        return None, {"dxy": dxy, "dz": dz, "roll": roll}
    jn = rng.normal(0.0, START_JOINT_SIGMA, 5)
    lo, hi = env.model.actuator_ctrlrange[env.arm_act].T
    return np.clip(q + jn, lo, hi), {"dxy": dxy, "dz": dz, "roll": roll, "joint_noise": jn}


def place_setup(env, s, pl):
    TB.run_post_lift(env, s)
    conv, hit = drive(env, s["cid"], pl["q_start"], env.steps(TIMEOUT_S))
    if hit or not conv:
        return "start carry: contact" if hit else "start carry: no convergence"
    for _ in range(SETTLE_FRAMES):
        env.step(np.append(pl["q_start"], env.grip_closed))
    if not TB.held(env, s["cid"]):
        return "start: dropped"
    return None


def place_run(env, s, pl, rec):
    bad = place_setup(env, s, pl)
    if bad:
        return {"bad": bad}
    if rec is not None:
        rec.reset_state()
    cid, bowl_c = s["cid"], s["bowl_c"]
    dof = env.model.jnt_dofadr[env.model.joint(f"cube{cid}_joint").id]
    q0 = env.get_joint_positions()
    acts, n_max = [], env.steps(PLACE_TIMEOUT_S)
    dwell, opened, q_hold, still, first = 0, None, None, 0, None
    for t in range(n_max):
        q = env.get_joint_positions()
        if opened is None:
            a = P2.feedback_action(env, q, bowl_c)
            first = first or a
            dwell = dwell + 1 if a.at_goal else 0
            if dwell > P2.DWELL_FRAMES:
                opened, q_hold = t, q[:5].copy()
        if opened is None:
            a6, ph = np.append(a.q_target, env.grip_closed), ("align_over" if dwell == 0 else "pre_close")
        else:
            a6, ph = np.append(q_hold, env.grip_open), ("open" if t - opened < P2.OPEN_HOLD_MIN else "settle")
        if rec is not None:
            rec.frame(a6, ph)
        env.step(a6)
        acts.append(a6[:5])
        if opened is not None:
            v = np.linalg.norm(env.data.qvel[dof:dof + 3])
            still = still + 1 if v < RD.SETTLE_SPEED else 0
            if t - opened >= P2.OPEN_HOLD_MIN and still >= env.steps(RD.SETTLE_HOLD_S):
                break
    arm = np.vstack([q0[:5]] + acts)
    jump = float(np.abs(np.diff(arm, axis=0)).max())
    in_bowl = bool(env.cube_in_bowl(cid))
    bad = ("never at goal" if opened is None else f"joint jump > {RD.MAX_JOINT_JUMP}" if jump > RD.MAX_JOINT_JUMP
           else "cube not in bowl" if not in_bowl else None)
    return {"bad": bad, "opened": opened, "jump": jump, "q0": q0, "n": len(acts),
            "start_dist_cm": first.dist_xy * 100 if first else None, "start_dz_cm": first.dz * 100 if first else None,
            "settled": bool(still >= env.steps(RD.SETTLE_HOLD_S)),
            "center_err_gt_cm": float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - env.bowl_xy) * 100),
            "center_err_perc_cm": float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - bowl_c[:2]) * 100)}


def place2_episode(env, finder, ds, seed, rng, P):
    why = {}
    for tries in range(1, START_TRIES + 1):
        s = TB.sample_post_lift(env, finder, seed, rng, P)
        if "skip" in s:
            return s
        inside = bool(rng.random() < INSIDE_FRAC)
        q_start, smp = place_start_pose(env, s, rng, inside)
        if q_start is None:
            why["start IK"] = why.get("start IK", 0) + 1
            continue
        pl = {"q_start": q_start, "inside": inside, **smp}
        r = place_run(env, s, pl, None)
        pl["dry"] = r
        if r["bad"] is None:
            break
        why[r["bad"]] = why.get(r["bad"], 0) + 1
    else:
        return {"skip": "no valid start"}
    rec = RD.EpisodeRecorder(env, ds, TASK["place2"], bowl_masks(env, s))
    rec.target_id = s["cid"]
    r = place_run(env, s, pl, rec)
    same = r["n"] == pl["dry"]["n"] and r["opened"] == pl["dry"]["opened"]
    ok = r["bad"] is None and same
    return {"color": s["color"], "target_id": s["cid"], "success": ok, "variant": "place2",
            "start_kind": "inside" if inside else "around", "start_dxy_cm": np.round(pl["dxy"] * 100, 2).tolist(),
            "start_dz_cm": round(float(pl["dz"]) * 100, 2), "start_roll_deg": round(float(np.degrees(pl["roll"])), 1),
            "start_tcp_dist_cm": r["start_dist_cm"], "start_tcp_dz_cm": r["start_dz_cm"],
            "start_joint_noise_rad": np.round(pl["joint_noise"], 4).tolist(),
            "start_q": np.round(r["q0"], 4).tolist(), "grip_offset_cm": np.round(s["grip_offset"] * 100, 2).tolist(),
            "open_frame": r["opened"], "replay_same_as_dry": same, "max_joint_jump_rad": r["jump"], "settled": r["settled"], "ik_ok": True,
            "cube_center_err_cm": r["center_err_gt_cm"], "cube_center_err_perceived_cm": r["center_err_perc_cm"],
            "bowl_xy_perceived": s["bowl_c"][:2].round(4).tolist(),
            "bowl_xy_err_cm": float(np.linalg.norm(s["bowl_c"][:2] - env.bowl_xy) * 100),
            "target_pos_perceived": s["xyz"].round(4).tolist(), "grasp_timing": s["timing"],
            "start_tries": tries, "start_rejects": why,
            **RD.scene_meta(env), "mask_source": "gt-seg (bowl, holes filled)", "mask_lost": rec.mask_lost,
            "n_frames": rec.n, "start_sim_state": rec.start_state, "reason": "ok" if ok else r["bad"]}


# ====================================================================== main
def _reset_state(self):
    """EpisodeRecorder: (re)take the start state at the first recorded frame (after the unrecorded setup)."""
    d = self.env.data
    self.start_state = {"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ctrl": d.ctrl.tolist(),
                        "act": d.act.tolist(), "time": float(d.time)}
    self.start_tcp = self.env.tcp_pose()[0].copy()


RD.EpisodeRecorder.reset_state = _reset_state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--policy", choices=["mv-to-bowl", "place2"], required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mask-storage", choices=["video", "image"], default="video")
    args = ap.parse_args()
    lo, hi = (92000, 95000) if args.policy == "mv-to-bowl" else (95000, 98000)
    if not lo <= args.seed or args.seed + args.episodes * 2 > hi:
        sys.exit(f"--policy {args.policy}: seeds must stay in {lo}-{hi - 1} (episodes x 2 margin for skipped scenes)")
    variant = args.policy
    RD.TASKS["place"] = TASK[variant]
    RD.place_episode = mtb_episode if variant == "mv-to-bowl" else place2_episode
    args.policy, args.check = "place", None
    RD.record(args)
    info_p = Path(args.out) / "meta" / "air_pnp_info.json"
    info = json.loads(info_p.read_text())
    info.update(variant=variant, recorder="scripts/record_to_bowl.py", task=TASK[variant],
                start="planning.to_bowl.sample_post_lift (hover start -> scripted grasp cut at close-settle + "
                      f"{TB.POST_CLOSE_TAIL} -> post_close_lift)",
                expert="planning.to_bowl.feedback_action" if variant == "mv-to-bowl" else "planning.place2.feedback_action",
                masks="overview = static step-4 HSV bowl mask from the home pose (= runtime); wrist = GT bowl, "
                      "holes filled (runtime GT stub)",
                grasp_noise={"xy_sigma": TB.GRASP_XY_SIGMA, "xy_clip": TB.GRASP_XY_CLIP, "yaw_deg": TB.GRASP_YAW_DEG},
                params=({"near_frac": NEAR_FRAC, "random_frac": RANDOM_FRAC, "random_joint_frac": RANDOM_JOINT_FRAC,
                         "random_min_tcp_z": RANDOM_MIN_TCP_Z, "near_noise": NEAR_NOISE, "pre_hold": PRE_HOLD_FRAMES,
                         "end_hold": END_HOLD_FRAMES, "lead": TB.LEAD, "conv_tol": TB.CONV_TOL,
                         "end_pose": "env.bowl_place_pos(perceived bowl center), gripper down, roll 0"}
                        if variant == "mv-to-bowl" else
                        {"start_xy": START_XY, "start_joint_sigma": START_JOINT_SIGMA,
                         "nominal_offset": P2.NOMINAL_OFFSET.tolist(), "start_dz": START_DZ, "start_roll_deg": START_ROLL_DEG,
                         "inside_frac": INSIDE_FRAC, "inside_r": INSIDE_R, "inside_dz": INSIDE_DZ,
                         "open_tol_xy": P2.OPEN_TOL_XY, "open_tol_z": P2.OPEN_TOL_Z, "dwell": P2.DWELL_FRAMES,
                         "open_hold_min": P2.OPEN_HOLD_MIN, "speed": P2.SPEED, "max_joint_step": P2.MAX_JOINT_STEP}))
    info_p.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
