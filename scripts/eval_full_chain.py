"""Full pick-and-place chain: mv-to-cube -> grasp (+ scripted lift) -> mv-to-bowl -> place, with per-stage arms.

    PY=~/miniconda3/envs/air-pnp-train/bin/python
    $PY scripts/eval_full_chain.py --masks runtime --seed0 120000 --episodes 200 --out full_chain --tag dev_full
    (server, parallel: server/eval.sh -p 8 --wait -- scripts/eval_full_chain.py ...)

Stages (each one learned by default; --X-oracle swaps in the scripted/expert arm = leave-one-out):
  1 mv-to-cube   eval_chain/eval_mv: --mv-ckpt (default mv-to-cube_v2/best) to the runtime wrist done + settle/latch;
                 --mv-oracle = the v2 feedback expert.
  2 grasp        eval_chain.run_grasp: --grasp-ckpt (default grasp_v3/best) + PostCloseLift (scripted lift after the
                 close; failed-grip exit -> re-run mv + grasp, up to --max-regrasps). --grasp-oracle = scripted
                 grasp_from_hover at the GT cube xy/yaw + post_close_lift.
  3 mv-to-bowl   --mtb-ckpt (default mv-to-bowl/best) to planning.to_bowl.RuntimeDone (relaxed after 6 s); hard
                 timeout 10 s -> scripted move_above_bowl (counted as a fallback). --mtb-oracle = the to_bowl expert.
  4 place        --place-ckpt (default place_v2/best, no latch) with the pipeline's step-6 done; --place-open-now =
                 hold the arm and open (baseline arm). --latch = runtime open latch.
Bowl perception = pipeline step 4: finder.find_bowl on the overview image with the arm at home (before the mv start).
Success = place done AND the target cube in the bowl. Also: first-attempt success (no regrasp, no mtb fallback),
per-stage categories, GT cube-to-bowl-center error, displaced cubes.
Seeds: 110000-110499 is the reserved final block (refused without --final). Output outputs/eval/<out>/<tag>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "main", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import numpy as np

import eval_chain as EC
import eval_mv as EM
import eval_to_bowl as ETB
import run_pipeline as rp
from perception import TargetFinder
from planning import motions as M
from planning import to_bowl as TB
from sim import PickPlaceEnv, add_config_args, config_from_args

FINAL_SEEDS = ETB.FINAL_SEEDS
J = lambda o: o.item() if hasattr(o, "item") else o.tolist() if hasattr(o, "tolist") else str(o)
MTB_TIMEOUT_S = 10.0


# ---------------------------------------------------------------------- place open-gate (runtime, no GT)
GATE_R = 0.01          # perceived cube xy within this of the perceived bowl center
GATE_VEL = 0.05        # and max |arm joint velocity| below this [rad/s]
GATE_TIMEOUT_S = 3.0   # then fall back to open-now (hold the arm, open)
GRIP_DZ = -0.008       # nominal held-cube center below the TCP (place v2 data median)


def held_cube_xy(env, finder, color):
    """Held cube xy from the wrist camera: largest blob of the target colour, centroid ray at the nominal cube-center
    height (FK TCP z + GRIP_DZ). Wrist pose = FK. Error vs GT at the place start: median 0.17 cm, p90 0.55 cm."""
    import cv2
    from perception.select import ray_plane_z
    rgb = env.render("wrist")
    m = finder.seg.color_mask(rgb, color).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    K = env.camera_intrinsics("wrist", rgb.shape[1], rgb.shape[0])
    p = ray_plane_z(cen[k], K, env.camera_extrinsics("wrist"), env.tcp_pose()[0][2] + GRIP_DZ)
    return None if p is None else p[:2]


class OpenGate:
    """Wraps the place policy: the gripper stays commanded closed until the perceived held-cube xy is within GATE_R
    of the perceived bowl center and the arm is still; then open (latched). After GATE_TIMEOUT_S: open-now fallback."""

    def __init__(self, env, finder, inner):
        self.env, self.finder, self.inner = env, finder, inner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def setup(self, color, bowl_c):
        self.color, self.bowl_xy = color, np.asarray(bowl_c, float)[:2]

    def reset(self, ctx):
        self.inner.reset(ctx)
        self.t, self.state, self.q_hold, self.log = 0, "gated", None, {}

    def act(self, obs):
        e = self.env
        a = np.asarray(self.inner.act(obs), float).copy()
        self.t += 1
        if self.state == "open":
            a[5] = e.grip_open
            return a
        if self.state == "timeout":
            return np.append(self.q_hold, e.grip_open)
        xy = held_cube_xy(e, self.finder, self.color)
        d = None if xy is None else float(np.linalg.norm(xy - self.bowl_xy))
        still = float(np.abs(e.get_joint_velocities()[:5]).max()) < GATE_VEL
        if d is not None and d <= GATE_R and still:
            self.state, self.log = "open", {"gate": "passed", "gate_t_s": self.t * e.control_dt, "gate_d_cm": d * 100}
            a[5] = e.grip_open
        elif self.t >= e.steps(GATE_TIMEOUT_S):
            self.q_hold = e.get_joint_positions()[:5].copy()
            self.state, self.log = "timeout", {"gate": "timeout", "gate_t_s": self.t * e.control_dt,
                                               "gate_d_cm": None if d is None else d * 100}
            return np.append(self.q_hold, e.grip_open)
        else:
            a[5] = e.grip_closed
        return a


# ---------------------------------------------------------------------- stage 2 oracle
def grasp_oracle(env, ctx):
    """Scripted grasp from the current (mv end) pose at the GT cube xy/yaw + post_close_lift."""
    P, gt, cid = rp.P, ctx["gt"], ctx["cid"]
    q0 = env.get_joint_positions()
    seg = M.grasp_from_hover(env, q0, np.asarray(gt["pos"][:2], float), float(gt["yaw"]), P,
                             p_start=env.tcp_pose()[0])
    if not seg.ik_ok:
        return {"grasp_ok": False, "grasp_category": "grasp: oracle IK failure", "grasp_steps": 0}
    i_close, settled, n = dict(seg.phases)["close"], None, 0
    for n, a in enumerate(seg.actions):
        env.step(a)
        if settled is None and n + 1 >= i_close + TB.SETTLE_MIN_FRAMES \
                and abs(env.get_gripper_state()["velocity"]) < TB.SETTLE_MAX_VEL:
            settled = n + 1
        if settled is not None and n + 1 >= settled + TB.POST_CLOSE_TAIL:
            break
    lift = M.post_close_lift(env, P).actions
    for a in lift:
        env.step(a)
    ok = TB.held(env, cid)
    return {"grasp_ok": ok, "grasp_category": "ok" if ok else "grasp: oracle not held",
            "grasp_steps": n + 1 + len(lift)}


# ---------------------------------------------------------------------- stage 3
def run_mtb(env, pol, bres, cid, timeout_s):
    """pol = ACTPolicyRunner or 'oracle'. Returns a row dict; leaves the arm at the place start."""
    bowl_c = np.asarray(bres["center"], float)
    e = TB.end_pose(env, bowl_c)
    if pol == "oracle":
        if e is None:
            return {"mtb_ok": False, "mtb_category": "mtb: no end pose IK", "mtb_steps": 0}
        pol = ETB.Oracle(env, e["q"])
    pol.reset({})
    s = {"bowl_mask": bres["mask"], "bowl_c": bowl_c}
    masks = ETB.masks_for(env, s, "runtime", ETB.size_of(pol, env)) if pol.needs_images else None
    d = TB.RuntimeDone(env, bowl_c)
    done, relaxed, hit, t = False, False, None, 0
    for t in range(env.steps(timeout_s)):
        if not relaxed and t >= env.steps(ETB.SOFT_TIMEOUT_S):
            d.relax()
            relaxed = True
        env.step(np.asarray(pol.act(rp.build_obs(env, pol, masks)), float))
        hit = hit or (TB.bad_contacts(env, cid) or None)
        if d.update(env.get_joint_positions()):
            done = True
            break
    fallback = None
    if not done:
        q = env.get_joint_positions()
        seg = M.move_above_bowl(env, q, bowl_c[:2], env.kin.yaw(q), rp.P)
        M.run_segment(env, seg)
        fallback = bool(seg.ik_ok)
    held = TB.held(env, cid)
    tcp = env.tcp_pose()[0]
    err = None if e is None else float(np.linalg.norm(tcp - e["tcp"]) * 100)
    cat = "ok" if held else "mtb: dropped"
    return {"mtb_ok": held, "mtb_category": cat, "mtb_done": done, "mtb_relaxed": relaxed and done,
            "mtb_fallback": fallback, "mtb_steps": t + 1, "mtb_end_err_cm": err,
            "mtb_contact": hit[:3] if hit else None}


# ---------------------------------------------------------------------- place diagnosis (--diag; GT, analysis only)
POST_ROLL_S = 1.0       # after the place ends: hold the last arm target, gripper open (where does the cube end up)


def cube_contacts(env, cid):
    """Which bodies the cube touches now: {'robot', 'bowl', 'table', 'cube'}."""
    import mujoco
    m, d = env.model, env.data
    cb = m.geom_bodyid[env.cube_geom[cid]]
    bowl = m.body("bowl").id
    cubes = {m.geom_bodyid[g] for g in env.cube_geom}
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if cb not in (b1, b2):
            continue
        o = b2 if b1 == cb else b1
        out.add("robot" if o in env._robot_bodies else "bowl" if o == bowl else "cube" if o in cubes else "table")
    return out


class PlaceTrace:
    def __init__(self, env, cid, video):
        self.env, self.cid, self.video, self.rows, self.frames = env, cid, video, [], []

    def __call__(self, cmd):
        e = self.env
        cv = e.data.qvel[e.model.jnt_dofadr[e.model.body_jntadr[e.model.geom_bodyid[e.cube_geom[self.cid]]]]:][:3]
        self.rows.append({"v": float(np.linalg.norm(cv)), "cmd": float(cmd), "closure": float(e.get_gripper_state()["closure"]),
                          "tcp": e.tcp_pose()[0].copy(), "cube": e.cube_pose(self.cid)["pos"].copy(),
                          "qd": float(np.abs(e.get_joint_velocities()[:5]).max()), "c": cube_contacts(e, self.cid)})
        if self.video:
            self.frames.append(np.concatenate([e.render("overview", 320, 240), e.render("wrist", 320, 240)], 1))

    def analyse(self, bowl_c):
        e, R = self.env, self.rows
        dt, top_r, half = e.control_dt, e.bowl_top_radius(), e.cfg.cubes.size / 2
        bxy = np.asarray(bowl_c, float)[:2]
        gt_xy = np.asarray(e.bowl_xy, float)
        i_cmd = next((i for i, r in enumerate(R) if r["cmd"] < 0.1), None)
        i_rel = next((i for i, r in enumerate(R) if i_cmd is not None and i >= i_cmd and "robot" not in r["c"]), None)
        out = {"diag_open_step": i_cmd, "diag_release_step": i_rel}
        if i_cmd is None:
            return dict(out, diag_class="never opened")
        r0 = R[i_cmd]
        off = r0["cube"][:2] - gt_xy
        out.update(diag_cube_off_at_open_cm=float(np.linalg.norm(off) * 100),
                   diag_cube_off_at_open_perc_cm=float(np.linalg.norm(r0["cube"][:2] - bxy) * 100),
                   diag_tcp_off_at_open_cm=float(np.linalg.norm(r0["tcp"][:2] - gt_xy) * 100),
                   diag_cube_z_at_open_cm=float(r0["cube"][2] * 100), diag_qd_at_open=r0["qd"])
        if i_cmd > 0:
            out["diag_tcp_speed_at_open_cms"] = float(np.linalg.norm(R[i_cmd]["tcp"] - R[i_cmd - 1]["tcp"]) / dt * 100)
        post = R[i_cmd:i_cmd + e.steps(1.0)]
        tr = np.array([r["tcp"] for r in post])
        out.update(diag_tcp_travel_after_open_cm=float(np.linalg.norm(np.diff(tr, axis=0), axis=1).sum() * 100),
                   diag_tcp_disp_after_open_cm=float(np.linalg.norm(tr[-1] - tr[0]) * 100),
                   diag_tcp_maxspeed_after_open_cms=float(np.linalg.norm(np.diff(tr, axis=0), axis=1).max() / dt * 100)
                   if len(tr) > 1 else 0.0)
        # first landing: cube touches bowl/table after the open command
        i_land = next((i for i in range(i_cmd, len(R)) if R[i]["c"] & {"bowl", "table"}), None)
        regrip = None                                     # robot contact again after a contact-free gap or after landing
        gap = 0
        for i in range(i_cmd, len(R)):
            if "robot" in R[i]["c"]:
                if gap >= 3 or (i_land is not None and i > i_land + 2):
                    regrip = i
                    break
                gap = 0
            else:
                gap += 1
        land_r = None if i_land is None else float(np.linalg.norm(R[i_land]["cube"][:2] - gt_xy) * 100)
        out.update(diag_land_step=i_land, diag_land_r_cm=land_r, diag_knock_step=regrip,
                   diag_land_on_table=bool(i_land is not None and "table" in R[i_land]["c"] and "bowl" not in R[i_land]["c"]))
        if regrip is not None:
            cls = "knocked by the fingers after opening"
        elif np.linalg.norm(off) > top_r - half * 0.5:
            cls = "opened too early off-center (cube over/outside the rim)"
        else:
            cls = "tumbled off the rim"
        return dict(out, diag_class=cls)


# ---------------------------------------------------------------------- stage 4
def run_place(env, pol, bres, cid, timeout_s, color=None, trace=None):
    bowl_c = np.asarray(bres["center"], float)
    if isinstance(pol, OpenGate):
        pol.setup(color, bowl_c)
    pol.reset({})
    s = {"bowl_mask": bres["mask"], "bowl_c": bowl_c}
    masks = ETB.masks_for(env, s, "runtime", ETB.size_of(pol, env)) if pol.needs_images else None
    need = env.steps(env.cfg.pipeline.place_settle_s)
    st = {"open_for": 0, "first_open": None, "t": 0}

    def done(cmd):
        is_open = cmd < 0.1 and env.get_gripper_state()["closure"] < 0.5
        st["open_for"] = st["open_for"] + 1 if is_open else 0
        return st["open_for"] >= need

    def on_step(cmd):
        if trace is not None:
            trace(cmd)
        st["t"] += 1
        if cmd < 0.1 and st["first_open"] is None:
            st["first_open"] = st["t"]

    out = rp.run_policy(env, pol, masks, done, env.steps(timeout_s), lambda: None, on_step=on_step)
    in_bowl = bool(env.cube_in_bowl(cid))
    ok = bool(out["done"] and in_bowl)
    extra = {}
    if trace is not None:                                 # analysis only: the success check above is unchanged
        q = env.get_joint_positions()[:5].copy()
        for _ in range(env.steps(POST_ROLL_S)):
            env.step(np.append(q, env.grip_open))
            trace(0.0)
        extra = trace.analyse(bowl_c)
        extra["diag_in_bowl_after_roll"] = bool(env.cube_in_bowl(cid))
        extra["diag_final_r_cm"] = float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - env.bowl_xy) * 100)
        if not ok:                                        # compact per-step dump of the failure
            gxy = np.asarray(env.bowl_xy, float)
            extra["diag_steps"] = [[round(r["cube"][2] * 100, 2), round(float(np.linalg.norm(r["cube"][:2] - gxy)) * 100, 2),
                                    round(r["v"], 3), round(r["closure"], 2), round(r["cmd"], 2), "".join(sorted(x[0] for x in r["c"]))]
                                   for r in trace.rows]
    cat = ("ok" if ok else "place: never opened" if st["first_open"] is None
           else "place: timeout (opened, done not met)" if not out["done"] else "place: cube not in bowl")
    return {"place_ok": ok, "place_category": cat, "place_done": bool(out["done"]), "in_bowl": in_bowl,
            "place_steps": out["steps"],
            "first_open_s": None if st["first_open"] is None else st["first_open"] * env.control_dt,
            **(pol.log if isinstance(pol, OpenGate) else {}), **extra}


# ---------------------------------------------------------------------- summary
STAGES = ["mv", "grasp", "mtb", "place"]


def stage_of(cat):
    return "ok" if cat == "ok" else cat.split(":")[0].replace("regrasp", "grasp")


def summarize(rows):
    ep = [r for r in rows if "skip" not in r]
    n = max(len(ep), 1)
    cats, skips, fail_stage = {}, {}, {k: 0 for k in STAGES}
    for r in ep:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
        st = stage_of(r["category"])
        if st != "ok":
            fail_stage[st] = fail_stage.get(st, 0) + 1
    for r in rows:
        if "skip" in r:
            skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    # conditional per-stage table: entered -> passed
    reach = {"mv": len(ep)}
    reach["grasp"] = sum("grasp_ok" in r for r in ep)
    reach["mtb"] = sum(r.get("grasp_ok", False) for r in ep)
    reach["place"] = sum(r.get("mtb_ok", False) for r in ep)
    table = {}
    nxt = {"mv": "grasp", "grasp": "mtb", "mtb": "place"}
    for k in STAGES:
        passed = reach[nxt[k]] if k in nxt else sum(r["ok"] for r in ep)
        table[k] = f"{passed}/{reach[k]} = {passed / max(reach[k], 1):.1%}"
    by_color = {}
    for r in ep:
        c = by_color.setdefault(r.get("color", "?"), [0, 0])
        c[0] += int(r["ok"]); c[1] += 1
    first = sum(r["ok"] and not r.get("regrasps") and not r.get("mtb_fallback") for r in ep)
    ce = [r["cube_center_err_cm"] for r in ep if r["ok"]]
    return {"episodes": len(ep), "skipped": len(rows) - len(ep), "skip_reasons": skips,
            "success": sum(r["ok"] for r in ep), "success_rate": sum(r["ok"] for r in ep) / n,
            "first_attempt_success": first, "first_attempt_rate": first / n,
            "within_2_retries_success": sum(r["ok"] for r in ep),
            "fail_by_stage": fail_stage, "stage_table": table, "categories": cats,
            "by_color": {k: f"{a}/{b}" for k, (a, b) in sorted(by_color.items())},
            "episodes_with_regrasp": sum(bool(r.get("regrasps")) for r in ep),
            "ok_after_regrasp": sum(bool(r.get("regrasps")) and r["ok"] for r in ep),
            "mtb_fallbacks": sum(r.get("mtb_fallback") is not None for r in ep),
            "mtb_relaxed": sum(bool(r.get("mtb_relaxed")) for r in ep),
            "displaced_cube_eps": sum(r.get("displaced_cubes", 0) > 0 for r in ep),
            "gate": {k: sum(r.get("gate") == k for r in ep) for k in ("passed", "timeout")},
            "median_center_err_cm": float(np.median(ce)) if ce else None,
            "median_total_s_ok": float(np.median([r["total_s"] for r in ep if r["ok"]])) if any(r["ok"] for r in ep) else None,
            "wall_s_per_ep": float(np.mean([r["wall_s"] for r in ep])) if ep else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--mv-ckpt", default=J(ROOT / "checkpoints/act/mv-to-cube_v2/best"))
    ap.add_argument("--grasp-ckpt", default=J(ROOT / "checkpoints/act/grasp_v3/best"))
    ap.add_argument("--mtb-ckpt", default=J(ROOT / "checkpoints/act/mv-to-bowl/best"))
    ap.add_argument("--place-ckpt", default=J(ROOT / "checkpoints/act/place_v2/best"))
    EM.add_policy_args(ap, "mv-")
    EM.add_policy_args(ap, "grasp-")
    ap.add_argument("--mv-oracle", action="store_true")
    ap.add_argument("--grasp-oracle", action="store_true")
    ap.add_argument("--mtb-oracle", action="store_true")
    ap.add_argument("--place-open-now", action="store_true")
    ap.add_argument("--latch", action="store_true", help="place: runtime open latch")
    ap.add_argument("--diag", action="store_true", help="place diagnosis: per-step trace, post-roll, classes, "
                    "videos of place failures (GT; analysis only)")
    ap.add_argument("--gate", action="store_true", help="place: runtime open-gate (OpenGate; open-now fallback)")
    ap.add_argument("--post-close-lift", nargs="?", const="on", default="on", choices=["auto", "on", "off"])
    ap.add_argument("--max-regrasps", type=int, default=2)
    ap.add_argument("--masks", choices=["runtime", "gt"], default="runtime")
    ap.add_argument("--mv-timeout-s", type=float, default=10.0)
    ap.add_argument("--grasp-timeout-s", type=float, default=8.0)
    ap.add_argument("--place-timeout-s", type=float, default=None)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=120000)
    ap.add_argument("--final", action="store_true", help=f"allow the reserved final block {FINAL_SEEDS}")
    ap.add_argument("--out", default="full_chain")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.seed0 < 100000:
        sys.exit("eval seeds must be >= 100000")
    if args.seed0 < FINAL_SEEDS[1] and args.seed0 + args.episodes > FINAL_SEEDS[0] and not args.final:
        sys.exit(f"seeds overlap the reserved final block {FINAL_SEEDS}; pass --final only for the final number")
    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    from policies import ACTPolicyRunner, PostCloseLift, post_close_lift_mode
    place_timeout = args.place_timeout_s or float(env.cfg.pipeline.place_timeout_s)

    def runner(ckpt, pre):
        g = lambda k: getattr(args, f"{pre}_{k}")
        pol = ACTPolicyRunner(ckpt, replan_every=g("replan_every") or None,
                              blend_steps=g("blend_steps") if g("replan_every") else 0)
        if g("n_action_steps") is not None:
            pol.policy.config.n_action_steps = g("n_action_steps")
        return pol

    mpol = EM.OracleArm(env) if args.mv_oracle else runner(args.mv_ckpt, "mv")
    gpol, pcl = None, None
    if not args.grasp_oracle:
        gpol = runner(args.grasp_ckpt, "grasp")
        pcl = post_close_lift_mode(args.post_close_lift, args.grasp_ckpt)
        if pcl is not None:
            gpol = PostCloseLift(gpol, env, params=pcl)
    tpol = "oracle" if args.mtb_oracle else ACTPolicyRunner(args.mtb_ckpt)
    ppol = ETB.OpenNow(env) if args.place_open_now else ACTPolicyRunner(args.place_ckpt)
    if args.latch:
        ppol = ETB.OpenLatch(env, ppol)
    if args.gate:
        ppol = OpenGate(env, finder, ppol)
    size = lambda p: (p.image_hw[1], p.image_hw[0]) if getattr(p, "image_hw", None) else None
    g_size = size(gpol) if gpol is not None else (320, 240)
    m_size = size(mpol) or g_size
    out = ROOT / "outputs" / "eval" / args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def mv_once(ctx):
        mv, _ = EM.run_mv(env, mpol, ctx, args.masks, m_size, args.mv_timeout_s, False, hold_frames=0,
                          settle=True, speed_gate=True)
        return mv

    with open(out / "rows.jsonl", "w") as fh:
        for seed in range(args.seed0, args.seed0 + args.episodes):
            env.reset(seed=seed)                         # step 4 bowl perception with the arm at home
            bres = finder.find_bowl(env.render("overview"))
            ctx, skip = EM.setup(env, finder, seed)
            if ctx is None or bres["center"] is None:
                row = {"seed": seed, "skip": skip or "bowl not found"}
                rows.append(row); fh.write(json.dumps(row, default=J) + "\n"); fh.flush()
                print(f"seed {seed}: skip ({row['skip']})", flush=True)
                continue
            t0 = time.perf_counter()
            cid = ctx["cid"]
            others0 = {c["id"]: c["pos"].copy() for c in env.cube_poses() if c["id"] != cid}
            mv = mv_once(ctx)
            row = {"seed": seed, "color": ctx["color"], "start_kind": mv["start_kind"], "mv_done": bool(mv["latched"]),
                   "mv_steps": mv["steps"], "bowl_xy_err_cm": float(np.linalg.norm(np.asarray(bres["center"])[:2] - env.bowl_xy) * 100)}
            steps = mv["steps"]
            if not mv["latched"]:
                row.update(ok=False, category="mv: timeout")
            elif mv["target_moved_mm"] >= 5:
                row.update(ok=False, category="mv: moved the target")
            else:
                if args.grasp_oracle:
                    g = grasp_oracle(env, ctx)
                    regrasps = []
                else:
                    g = EC.run_grasp(env, gpol, ctx, args.masks, g_size, args.grasp_timeout_s)
                    regrasps = []
                    while g.get("failed_grip") is not None and len(regrasps) < args.max_regrasps:
                        m2 = mv_once(ctx)
                        regrasps.append({"failed_grip": g["failed_grip"], "grasp_steps": g["grasp_steps"],
                                         "mv_done": bool(m2["latched"]), "mv_steps": m2["steps"]})
                        steps += g["grasp_steps"] + m2["steps"]
                        if not m2["latched"]:
                            g = dict(g, grasp_ok=False, grasp_category="regrasp: mv timeout")
                            break
                        g = EC.run_grasp(env, gpol, ctx, args.masks, g_size, args.grasp_timeout_s)
                    if not g["grasp_ok"] and not g["grasp_category"].startswith(("grasp", "regrasp")):
                        g["grasp_category"] = "grasp: " + g["grasp_category"]
                steps += g["grasp_steps"]
                row.update(grasp_ok=g["grasp_ok"], grasp_category=g["grasp_category"], regrasps=regrasps,
                           grasp_close=g.get("grasp_close"))
                if not g["grasp_ok"]:
                    row.update(ok=False, category=g["grasp_category"])
                else:
                    t = run_mtb(env, tpol, bres, cid, MTB_TIMEOUT_S)
                    steps += t["mtb_steps"]
                    row.update(t)
                    if not t["mtb_ok"]:
                        row.update(ok=False, category=t["mtb_category"])
                    else:
                        trace = PlaceTrace(env, cid, video=True) if args.diag else None
                        p = run_place(env, ppol, bres, cid, place_timeout, ctx["color"], trace)
                        if trace is not None and not p["place_ok"]:
                            import imageio.v2 as imageio
                            imageio.mimsave(out / f"place_fail_seed{seed}.mp4", trace.frames, fps=15, codec="libx264",
                                            quality=7, macro_block_size=8, pixelformat="yuv420p")
                        steps += p["place_steps"]
                        row.update(p, ok=p["place_ok"], category=p["place_category"])
            row["cube_center_err_cm"] = float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - env.bowl_xy) * 100)
            row["displaced_cubes"] = sum(np.linalg.norm(env.cube_pose(i)["pos"] - p) * 1000 > ETB.DISPLACED_MM
                                         for i, p in others0.items())
            row["total_s"] = steps / env.control_hz
            row["wall_s"] = time.perf_counter() - t0
            rows.append(row); fh.write(json.dumps(row, default=J) + "\n"); fh.flush()
            print(f"seed {seed}: {row['category']}  regrasps {len(row.get('regrasps', []))} "
                  f"mtb_fallback {row.get('mtb_fallback')}", flush=True)
    s = summarize(rows)
    s.update(arms={"mv": "oracle" if args.mv_oracle else args.mv_ckpt,
                   "grasp": "oracle" if args.grasp_oracle else args.grasp_ckpt,
                   "mtb": "oracle" if args.mtb_oracle else args.mtb_ckpt,
                   "place": "open-now" if args.place_open_now else args.place_ckpt},
             latch=args.latch, gate=args.gate and dict(r_cm=GATE_R * 100, vel=GATE_VEL, timeout_s=GATE_TIMEOUT_S), masks=args.masks, post_close_lift=None if pcl is None else pcl.__dict__,
             seeds=[args.seed0, args.seed0 + args.episodes - 1],
             grasp_runner={k: getattr(args, f"grasp_{k}") for k in ("n_action_steps", "replan_every", "blend_steps")})
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=J))
    print(json.dumps(s, indent=1, default=J))


if __name__ == "__main__":
    main()
