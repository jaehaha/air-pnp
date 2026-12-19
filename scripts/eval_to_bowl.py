"""Evaluate mv-to-bowl (learned carry) and place (v1 / v2) in isolation, from the chain's real start states.

    PY=~/miniconda3/envs/air-pnp-train/bin/python
    $PY scripts/eval_to_bowl.py --mode mtb --policy oracle --episodes 20 --out to_bowl_eval --tag mtb_oracle
    $PY scripts/eval_to_bowl.py --mode mtb --policy checkpoints/act/mv-to-bowl --masks runtime --out to_bowl_eval --tag mtb_rt
    $PY scripts/eval_to_bowl.py --mode place --policy checkpoints/act/place_v2 --start mtb-end [--latch] --out ... --tag ...
    (server, parallel: server/eval.sh -p 8 --wait -- scripts/eval_to_bowl.py ...)

Start (both modes): planning.to_bowl.sample_post_lift = hover start -> scripted grasp (cut at close-settle + 10, as
grasp_v4) -> scripted post_close_lift. Seeds default 100000.. (eval range; never in the datasets).
mtb: the policy (or --policy oracle = the to_bowl feedback expert) runs until the RUNTIME done check
     (planning.to_bowl.RuntimeDone: FK TCP within 1.5 cm xy / 1 cm z of the perceived place pose + arm still 0.2 s) or
     the timeout. Success = done AND the TCP within MTB_OK_CM of the GT end pose (place pose over the perceived bowl
     center; the place pose over the GT center is also reported) AND the cube still held AND no contact.
     false_done = done fired while the TCP was farther than MTB_OK_CM from the end pose (done check validation).
place: start --start mtb-end = the oracle carry to the fixed mv-to-bowl end pose + a 12-frame hold (= mv-to-bowl's end
     distribution), or --start wide = the place v2 recorder's "around" sampler (xy +-3 cm, z -1/+1.5 cm, roll +-15 deg).
     The policy runs with the pipeline's step-6 done (gripper commanded open + open for pipeline.place_settle_s) and
     timeout. Success = done AND cube in the bowl. Also: released (an open command), time to the first open command,
     cube-to-bowl-center distance (GT), re-close count. --latch: once the policy commands open for LATCH_STEPS steps,
     the gripper stays open (runtime open latch).
Masks: --masks gt = demo masks (GT bowl, holes filled); runtime = main/masks.MaskTracker in the bowl phase (overview =
     step-4 HSV bowl mask from the home view; wrist = its GT stub).
Output: outputs/eval/<out>/<tag>/{rows.jsonl, summary.json}.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "main")]
_spec = importlib.util.spec_from_file_location("record_to_bowl", ROOT / "scripts" / "record_to_bowl.py")
RTB = importlib.util.module_from_spec(_spec)
sys.modules["record_to_bowl"] = RTB
_spec.loader.exec_module(RTB)

import numpy as np

import run_pipeline as rp
from masks import MaskTracker
from perception import TargetFinder
from perception.segment import _fill_holes
from planning import to_bowl as TB
from sim import PickPlaceEnv, add_config_args, config_from_args

MTB_OK_CM = 2.5            # = to_bowl.DONE_XY (review #2 window)
SOFT_TIMEOUT_S = 6.0       # mtb: then the done window is relaxed to to_bowl.DONE_XY_SOFT
DISPLACED_MM = 5.0         # another cube moved more than this = displaced
FINAL_SEEDS = (110000, 110500)
MTB_POL = {}   # untouched block for the final chain number (--final to use it)
END_HOLD = 12
LATCH_STEPS = 2


class GTBowl:
    def __init__(self, env, size):
        self.env, (self.w, self.h) = env, size

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        e = self.env
        return _fill_holes(e.bowl_mask("overview", self.w, self.h)), _fill_holes(e.bowl_mask("wrist", self.w, self.h))


class Oracle:
    """to_bowl feedback expert as a policy (mtb)."""
    needs_images, finished = False, True

    def __init__(self, env, q_goal):
        self.env, self.q_goal = env, q_goal

    def reset(self, ctx):
        pass

    def act(self, obs):
        a, _ = TB.feedback_action(self.env, self.env.get_joint_positions(), self.q_goal)
        return np.append(a, self.env.grip_closed)


class OpenNow:
    """place arm 'mv-to-bowl -> open immediately': hold the arm, open the gripper (what place v2 adds over this)."""
    needs_images, finished = False, True

    def __init__(self, env):
        self.env, self.q = env, None

    def reset(self, ctx):
        self.q = self.env.get_joint_positions()[:5].copy()

    def act(self, obs):
        return np.append(self.q, self.env.grip_open)


class OpenLatch:
    """Runtime open latch: after LATCH_STEPS consecutive open commands (cmd < 0.1) the gripper stays open."""

    def __init__(self, env, inner, steps=LATCH_STEPS):
        self.env, self.inner, self.steps = env, inner, steps
        self.n, self.latched = 0, False

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def reset(self, ctx):
        self.n, self.latched = 0, False
        self.inner.reset(ctx)

    def act(self, obs):
        a = np.asarray(self.inner.act(obs), float).copy()
        if not self.latched:
            self.n = self.n + 1 if self.env.gripper_joint_to_cmd(a[5]) < 0.1 else 0
            self.latched = self.n >= self.steps
        if self.latched:
            a[5] = self.env.grip_open
        return a


def masks_for(env, s, mode, size):
    if mode == "gt":
        return GTBowl(env, size)
    t = MaskTracker(env, size)
    t.set_bowl(s["bowl_mask"], s["bowl_c"])
    t.switch_to_bowl()
    return t


def P2_release(env, bowl_c):
    from planning import place2 as P2
    return P2.release_tcp(env, bowl_c)


def size_of(pol, env):
    hw = getattr(pol, "image_hw", None)
    return (hw[1], hw[0]) if hw else (env.cfg.render.width, env.cfg.render.height)


# ====================================================================== mtb
def episode_mtb(env, finder, pol_or_oracle, seed, args):
    rng = np.random.default_rng(seed)
    s = TB.sample_post_lift(env, finder, seed, rng)
    if "skip" in s:
        return {"seed": seed, "skip": s["skip"]}
    e = TB.end_pose(env, s["bowl_c"])
    if e is None:
        return {"seed": seed, "skip": "no end pose IK"}
    pol = Oracle(env, e["q"]) if pol_or_oracle == "oracle" else pol_or_oracle
    pol.reset({})
    masks = masks_for(env, s, args.masks, size_of(pol, env)) if pol.needs_images else None
    done_chk = TB.RuntimeDone(env, s["bowl_c"])
    p_gt = env.bowl_place_pos(env.bowl_xy)
    cid, t0, done, hit, jump = s["cid"], time.perf_counter(), False, None, 0.0
    others0 = {c["id"]: c["pos"].copy() for c in env.cube_poses() if c["id"] != cid}
    relaxed, fallback = False, None
    for t in range(env.steps(args.timeout_s)):
        if not relaxed and t >= env.steps(SOFT_TIMEOUT_S):
            done_chk.relax()
            relaxed = True
        a = np.asarray(pol.act(rp.build_obs(env, pol, masks)), float)
        jump = max(jump, float(np.abs(a[:5] - env.get_joint_positions()[:5]).max()))
        env.step(a)
        hit = hit or (TB.bad_contacts(env, cid) or None)
        if done_chk.update(env.get_joint_positions()):
            done = True
            break
    if not done and args.fallback:                       # hard timeout -> scripted move_above_bowl (logged)
        seg = rp.M.move_above_bowl(env, env.get_joint_positions(), s["bowl_c"][:2], env.kin.yaw(env.get_joint_positions()), rp.P)
        rp.M.run_segment(env, seg)
        fallback = bool(seg.ik_ok)
    tcp = env.tcp_pose()[0]
    disp = [i for i, p in others0.items() if np.linalg.norm(env.cube_pose(i)["pos"] - p) * 1000 > DISPLACED_MM]
    from planning.mv import wrist_done
    wm = _fill_holes(env.bowl_mask("wrist", 320, 240))
    wd = wrist_done(wm, window=1.0)
    rel = tcp - P2_release(env, s["bowl_c"])
    in_support = bool(np.all(np.abs(rel[:2]) <= RTB.START_XY) and RTB.START_DZ[0] <= rel[2] <= RTB.START_DZ[1])
    err = float(np.linalg.norm(tcp - e["tcp"]) * 100)
    held = TB.held(env, cid)
    ok = bool(done and err <= MTB_OK_CM and held and not hit)
    cat = ("ok" if ok else "timeout" if not done else "dropped" if not held else "contact" if hit
           else "false done (far from the end pose)")
    return {"seed": seed, "color": s["color"], "ok": ok, "relaxed": relaxed and done,
            "fallback": fallback, "displaced_cubes": len(disp), "in_place2_support": in_support,
            "wrist_bowl_centroid": [wd["du"], wd["dv"]], "wrist_bowl_area_frac": wd["area_frac"], "category": cat, "done": done, "steps": t + 1, "sim_s": (t + 1) * env.control_dt,
            "wall_s": time.perf_counter() - t0, "false_done": bool(done and err > MTB_OK_CM),
            "end_err_cm": err, "end_xy_err_cm": float(np.linalg.norm(tcp[:2] - e["tcp"][:2]) * 100),
            "end_z_err_cm": float((tcp[2] - e["tcp"][2]) * 100),
            "tcp_to_gt_place_cm": float(np.linalg.norm(tcp - p_gt) * 100),
            "cube_to_bowl_gt_cm": float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - env.bowl_xy) * 100),
            "held": held, "contact": hit[:3] if hit else None, "max_step_rad": jump,
            "bowl_xy_err_cm": float(np.linalg.norm(s["bowl_c"][:2] - env.bowl_xy) * 100), "done_last": done_chk.last,
            "grip_offset_cm": np.round(s["grip_offset"] * 100, 2).tolist()}


# ====================================================================== place
def place_start(env, s, rng, kind, mtb_pol=None, args=None):
    if kind == "mtb-learned":            # the learned mv-to-bowl to its runtime done (+ scripted fallback), as the chain
        mtb_pol.reset({})
        masks = masks_for(env, s, "runtime", size_of(mtb_pol, env))
        d = TB.RuntimeDone(env, s["bowl_c"])
        for t in range(env.steps(10.0)):
            if t == env.steps(SOFT_TIMEOUT_S):
                d.relax()
            env.step(np.asarray(mtb_pol.act(rp.build_obs(env, mtb_pol, masks)), float))
            if d.update(env.get_joint_positions()):
                break
        else:
            q = env.get_joint_positions()
            rp.M.run_segment(env, rp.M.move_above_bowl(env, q, s["bowl_c"][:2], env.kin.yaw(q), rp.P))
            s["mtb_fallback"] = True
    elif kind == "mtb-end":
        e = TB.end_pose(env, s["bowl_c"])
        if e is None:
            return "no end pose IK"
        conv, hit = RTB.drive(env, s["cid"], e["q"], env.steps(RTB.TIMEOUT_S))
        if hit or not conv:
            return "oracle carry failed"
        for _ in range(END_HOLD):
            a, _ = TB.feedback_action(env, env.get_joint_positions(), e["q"])
            env.step(np.append(a, env.grip_closed))
    else:
        q, _ = RTB.place_start_pose(env, s, rng, inside=False)
        if q is None:
            return "no start IK"
        bad = RTB.place_setup(env, s, {"q_start": q})
        if bad:
            return bad
    return None if TB.held(env, s["cid"]) else "dropped at the start"


def episode_place(env, finder, pol, seed, args):
    rng = np.random.default_rng(seed)
    s = TB.sample_post_lift(env, finder, seed, rng)
    if "skip" in s:
        return {"seed": seed, "skip": s["skip"]}
    bad = place_start(env, s, rng, args.start, MTB_POL.get("pol"), args)
    if bad:
        return {"seed": seed, "skip": bad}
    cid = s["cid"]
    c0 = env.cube_pose(cid)["pos"]
    start_tcp_cm = float(np.linalg.norm(env.tcp_pose()[0][:2] - P2_release(env, s["bowl_c"])[:2]) * 100)
    start_dist = float(np.linalg.norm(c0[:2] - s["bowl_c"][:2]) * 100)
    pol.reset({})
    masks = masks_for(env, s, args.masks, size_of(pol, env)) if pol.needs_images else None
    need = env.steps(env.cfg.pipeline.place_settle_s)
    st = {"open_for": 0, "first_open": None, "reclose": 0, "was_open": False}

    def done(cmd):
        is_open = cmd < 0.1 and env.get_gripper_state()["closure"] < 0.5
        st["open_for"] = st["open_for"] + 1 if is_open else 0
        return st["open_for"] >= need

    t_step = {"t": 0}

    def on_step(cmd):
        t_step["t"] += 1
        if cmd < 0.1 and st["first_open"] is None:
            st["first_open"] = t_step["t"]
            st["cube_at_open_cm"] = float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - s["bowl_c"][:2]) * 100)
        if cmd < 0.1:
            st["was_open"] = True
        elif cmd > 0.5 and st["was_open"]:
            st["reclose"] += 1
            st["was_open"] = False

    t0 = time.perf_counter()
    out = rp.run_policy(env, pol, masks, done, env.steps(args.timeout_s), lambda: None, on_step=on_step)
    in_bowl = bool(env.cube_in_bowl(cid))
    ok = bool(out["done"] and in_bowl)
    cat = ("ok" if ok else "never opened" if st["first_open"] is None
           else "timeout (opened, done not met)" if not out["done"] else "cube not in bowl")
    return {"seed": seed, "color": s["color"], "ok": ok, "category": cat, "done": bool(out["done"]), "in_bowl": in_bowl,
            "grip_offset_cm": np.round(s["grip_offset"] * 100, 2).tolist(),
            "released": st["first_open"] is not None, "first_open_step": st["first_open"],
            "first_open_s": None if st["first_open"] is None else st["first_open"] * env.control_dt,
            "cube_at_open_cm": st.get("cube_at_open_cm"), "reclose": st["reclose"],
            "steps": out["steps"], "sim_s": out["steps"] * env.control_dt, "wall_s": time.perf_counter() - t0,
            "cube_center_err_cm": float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - env.bowl_xy) * 100),
            "start_cube_dist_cm": start_dist, "gripper_open_end": bool(env.get_gripper_state()["closure"] < 0.5),
            "latched": bool(getattr(pol, "latched", False)), "mtb_fallback": bool(s.get("mtb_fallback", False)),
            "start_tcp_to_target_cm": start_tcp_cm,
            "bowl_xy_err_cm": float(np.linalg.norm(s["bowl_c"][:2] - env.bowl_xy) * 100)}


# ====================================================================== summary / main
def summarize(rows: list[dict]) -> dict:
    run = [r for r in rows if "skip" not in r]
    n = len(run)
    if not n:
        return {"episodes": 0}
    cats = {}
    for r in run:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    med = lambda k: float(np.median([r[k] for r in run if r.get(k) is not None])) if any(
        r.get(k) is not None for r in run) else None
    skips = {}
    for r in rows:
        if "skip" in r:
            skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    by_color = {}
    for r in run:
        c = by_color.setdefault(r.get("color", "?"), [0, 0])
        c[0] += int(r["ok"]); c[1] += 1
    out = {"episodes": n, "skipped": len(rows) - n, "skip_reasons": skips,
           "by_color": {k: f"{a}/{b}" for k, (a, b) in sorted(by_color.items())}, "success": sum(r["ok"] for r in run),
           "success_rate": sum(r["ok"] for r in run) / n, "categories": cats, "median_sim_s": med("sim_s")}
    if "false_done" in run[0]:
        out.update(done_rate=sum(r["done"] for r in run) / n, false_done=sum(r["false_done"] for r in run),
                   median_end_err_cm=med("end_err_cm"), median_tcp_to_gt_place_cm=med("tcp_to_gt_place_cm"),
                   dropped=sum(not r["held"] for r in run), contact=sum(r["contact"] is not None for r in run),
                   max_step_rad=float(max(r["max_step_rad"] for r in run)),
                   relaxed_done=sum(r["relaxed"] for r in run), fallback=sum(r["fallback"] is not None for r in run),
                   displaced_cube_eps=sum(r["displaced_cubes"] > 0 for r in run),
                   in_place2_support=sum(r["in_place2_support"] for r in run))
    else:
        out.update(released=sum(r["released"] for r in run), in_bowl=sum(r["in_bowl"] for r in run),
                   median_first_open_s=med("first_open_s"), median_center_err_cm=med("cube_center_err_cm"),
                   median_cube_at_open_cm=med("cube_at_open_cm"), reclosed=sum(r["reclose"] > 0 for r in run))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--mode", choices=["mtb", "place"], required=True)
    ap.add_argument("--policy", required=True, help="checkpoint dir, 'oracle' (mtb) or 'open-now' (place)")
    ap.add_argument("--fallback", action="store_true", help="mtb: hard timeout -> scripted move_above_bowl (logged)")
    ap.add_argument("--final", action="store_true", help=f"allow the final-number seed block {FINAL_SEEDS}")
    ap.add_argument("--start", choices=["mtb-end", "mtb-learned", "wide"], default="mtb-end",
                    help="place start: oracle mv-to-bowl end / the learned mv-to-bowl (--mtb-ckpt) / wide sampler")
    ap.add_argument("--mtb-ckpt", default=str(ROOT / "checkpoints/act/mv-to-bowl"))
    ap.add_argument("--latch", action="store_true", help="place: runtime open latch")
    ap.add_argument("--masks", choices=["gt", "runtime"], default="gt")
    ap.add_argument("--replan-every", type=int, default=0, help="0 = LeRobot queue (n_action_steps)")
    ap.add_argument("--blend-steps", type=int, default=0)
    ap.add_argument("--timeout-s", type=float, default=None, help="default: mtb 10 s, place pipeline.place_timeout_s")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=120000, help="selection block 120000+ (100000-100199 = tuning)")
    ap.add_argument("--allow-train-seeds", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="to_bowl_eval")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.seed0 < 100000 and not args.allow_train_seeds:
        sys.exit("--seed0 < 100000 overlaps the demo seeds; pass --allow-train-seeds to do it anyway")
    if args.seed0 < FINAL_SEEDS[1] and args.seed0 + args.episodes > FINAL_SEEDS[0] and not args.final:
        sys.exit(f"seeds overlap the final block {FINAL_SEEDS}; pass --final only for the final chain number")
    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    if args.timeout_s is None:
        args.timeout_s = 10.0 if args.mode == "mtb" else float(env.cfg.pipeline.place_timeout_s)
    if args.policy == "oracle":
        if args.mode != "mtb":
            sys.exit("--policy oracle is for --mode mtb")
        pol = "oracle"
    elif args.policy == "open-now":
        if args.mode != "place":
            sys.exit("--policy open-now is for --mode place")
        pol = OpenLatch(env, OpenNow(env)) if args.latch else OpenNow(env)
    else:
        from policies import ACTPolicyRunner
        pol = ACTPolicyRunner(args.policy, device=args.device, replan_every=args.replan_every or None,
                              blend_steps=args.blend_steps)
        if args.latch:
            pol = OpenLatch(env, pol)
    if args.mode == "place" and args.start == "mtb-learned":
        from policies import ACTPolicyRunner
        MTB_POL["pol"] = ACTPolicyRunner(args.mtb_ckpt, device=args.device)
    out = ROOT / "outputs" / "eval" / args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fn = episode_mtb if args.mode == "mtb" else episode_place
    with open(out / "rows.jsonl", "w") as fh:
        for seed in range(args.seed0, args.seed0 + args.episodes):
            r = fn(env, finder, pol, seed, args)
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"seed {seed}: " + (f"skip ({r['skip']})" if "skip" in r else f"{r['category']}"), flush=True)
    s = summarize(rows)
    s.update(mode=args.mode, policy=args.policy, start=args.start if args.mode == "place" else "post_lift",
             latch=args.latch, masks=args.masks, mtb_ckpt=args.mtb_ckpt if args.start == "mtb-learned" else None, replan_every=args.replan_every, blend_steps=args.blend_steps,
             timeout_s=args.timeout_s)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
