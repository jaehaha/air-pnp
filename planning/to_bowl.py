"""mv-to-bowl (learned carry, replaces the scripted pipeline step 5) + the place v2 start: shared start sampler, fixed
end pose and stateless feedback expert. Shared by scripts/record_to_bowl.py (--policy mv-to-bowl | place2) and
scripts/eval_place.py, so mv-to-bowl's start = the grasp end (+ scripted lift) and place v2's start distribution is
built around mv-to-bowl's end pose (like planning/mv.py for mv-to-cube -> grasp_v3).

    s = sample_post_lift(env, finder, seed, rng)      # dict (replayable params) or {"skip": why}; env left post-lift
    run_post_lift(env, s)                             # deterministic re-setup from the params (same sim state)
    e = end_pose(env, s["bowl_c"])                    # fixed place pose over the PERCEIVED bowl center, neutral roll
    a, phase = feedback_action(env, q, e["q"])        # next arm target from the measured joints only

Post-lift start = the chain's state when mv-to-bowl takes over: hover start (planning.mv.sample_mv_end_pose, the
grasp_v3 start sampler) -> scripted motions.grasp_from_hover with randomized timing (record_grasp_hover.TIMING), cut
when the gripper has settled on the close + POST_CLOSE_TAIL frames (= grasp_v4's episode end) -> motions.post_close_lift
(= the runtime PostCloseLift). The grip offset (cube vs TCP) is whatever this realistic grasp produced.

End pose: TCP at env.bowl_place_pos(perceived bowl center) (rim + bowl.place_height; higher is unreachable gripper-down
for most bowl positions: rim + 7 cm IK-feasible in 139/300 scenes, + 8 cm in 0/300), gripper down, wrist roll exactly
0 (neutral). Deterministic: nothing unobservable is randomized.
"""
from __future__ import annotations

from .lazy_mujoco import mujoco          # imported on first use (sim only)
import numpy as np

from . import motions as M
from . import mv as MV

LEAD = 0.06                 # feedback: action = q + LEAD * (g - q) / max|g - q| (~1.8 rad/s peak joint), = g when closer
CONV_TOL = 0.015            # converged when max|q_goal - q| < this [rad] (servo sag ~0.01, as mv v2)
LIFT_DZ = 0.015             # lift-first: TCP more than this below the end height ...
LIFT_R = 0.06               # ... and farther than this (xy) from the end TCP -> rise vertically first
POST_CLOSE_TAIL = 10        # frames after the close has settled (grasp_v4: --end-after-close 10)
SETTLE_MIN_FRAMES = 3       # record_grasp_hover: earliest settle check after the close command
SETTLE_MAX_VEL = 0.05       # gripper |velocity| below this = settled
GRASP_XY_SIGMA = 0.006     # setup grasp noise (review #2: match learned-grasp grips, 0.9 cm / 3.3 deg): xy N(0, s) ...
GRASP_XY_CLIP = 0.012      # ... clipped at this radius [m]
GRASP_YAW_DEG = 8.0        # ... and yaw U(+-this)
HELD_MAX_DIST = 0.03        # cube center within this of the TCP = still held [m]
TIMING = {                  # = scripts/record_grasp_hover.TIMING (grasp_v3/v4 timing ranges)
    "pre_hold_s": (0.0, 0.3), "descend_s": (0.8, 1.3), "descend_final_s": (0.4, 0.7), "pre_close_s": (0.1, 0.4),
    "close_s": (0.7, 1.0), "lift_s": (0.6, 1.0), "lift_hold_s": (0.2, 0.6)}


# ====================================================================== start (post-lift)
def pick_target(env, finder, rng):
    """= scripts/record_demos.pick_target: a color with a reachable cube -> perceived target (overview, as pipeline
    step 1). Returns (color, perceived xyz, GT cube dict) or None."""
    colors = sorted({c["color"] for c in env.cube_poses() if env.cube_reachable(c["id"])})
    rng.shuffle(colors)
    for color in colors:
        res = finder.find(env.render("overview"), color)
        if res["xyz"] is None:
            continue
        same = [c for c in env.cube_poses() if c["color"] == color]
        gt = min(same, key=lambda c: np.linalg.norm(c["pos"][:2] - res["xyz"][:2]))
        return color, np.asarray(res["xyz"], float), gt
    return None


def sample_post_lift(env, finder, seed: int, rng, P: M.MotionParams | None = None, start_tries: int = 10) -> dict:
    """Reset the scene, perceive target + bowl (overview, arm at home, as pipeline step 1), sample the hover start,
    run the scripted grasp + lift. Returns replayable params (+ diagnostics), or {"skip": reason}."""
    P = P or M.MotionParams()
    env.reset(seed=seed)
    tgt = pick_target(env, finder, rng)
    if tgt is None:
        return {"skip": "no reachable target"}
    color, xyz, gt = tgt
    bres = finder.find_bowl(env.render("overview"))
    if bres["center"] is None:
        return {"skip": "bowl not found"}
    for _ in range(start_tries):
        e = MV.sample_mv_end_pose(env, xyz, rng)
        if e is None:
            continue
        env.reset(seed=seed, q_arm=np.asarray(e["q"], float))
        if MV.wrist_done(env.cube_mask(gt["id"], "wrist"))["done"]:
            break
    else:
        return {"skip": "no hover start"}
    T = {k: float(rng.uniform(*v)) for k, v in TIMING.items()}
    gxy = rng.normal(0.0, GRASP_XY_SIGMA, 2)
    if np.linalg.norm(gxy) > GRASP_XY_CLIP:
        gxy *= GRASP_XY_CLIP / np.linalg.norm(gxy)
    gyaw = float(np.radians(rng.uniform(-GRASP_YAW_DEG, GRASP_YAW_DEG)))
    s = {"grasp_noise_xy": gxy, "grasp_noise_yaw": gyaw, "seed": int(seed), "color": color, "cid": int(gt["id"]), "xyz": np.asarray(xyz, float),
         "yaw_gt": float(gt["yaw"]), "bowl_c": np.asarray(bres["center"], float), "bowl_mask": bres["mask"],
         "bowl_fit_iou": float(bres["fit_iou"]), "q_hover": np.asarray(e["q"], float),
         "timing": T, "P": P}
    r = run_post_lift(env, s)
    s.update(r)
    return s if r["ok"] else {"skip": r["why"]}


def run_post_lift(env, s: dict) -> dict:
    """Deterministic: reset(seed, arm at q_hover) -> scripted grasp (cut at settle + tail) -> post_close_lift."""
    env.reset(seed=s["seed"], q_arm=s["q_hover"])
    q0 = env.get_joint_positions()
    seg = M.grasp_from_hover(env, q0, s["xyz"][:2] + s.get("grasp_noise_xy", 0.0),
                             s["yaw_gt"] + s.get("grasp_noise_yaw", 0.0), s["P"], p_start=env.tcp_pose()[0],
                             T=M.GraspTiming(**s["timing"]))
    if not seg.ik_ok:
        return {"ok": False, "why": "grasp IK failure"}
    i_close = dict(seg.phases)["close"]
    settled = None
    for n, a in enumerate(seg.actions):
        env.step(a)
        if settled is None and n + 1 >= i_close + SETTLE_MIN_FRAMES \
                and abs(env.get_gripper_state()["velocity"]) < SETTLE_MAX_VEL:
            settled = n + 1
        if settled is not None and n + 1 >= settled + POST_CLOSE_TAIL:
            break
    if settled is None:
        return {"ok": False, "why": "close never settled"}
    for a in M.post_close_lift(env, s["P"]).actions:
        env.step(a)
    if not held(env, s["cid"]):
        return {"ok": False, "why": "cube not held after the lift"}
    return {"ok": True, "grip_offset": grip_offset(env, s["cid"]).round(4), "q_post_lift": env.get_joint_positions()}


def held(env, cid: int) -> bool:
    c = env.cube_pose(cid)["pos"]
    return bool(c[2] > env.cfg.cubes.size / 2 + 0.02 and np.linalg.norm(c - env.tcp_pose()[0]) < HELD_MAX_DIST
                and env.grasp_check())


def grip_offset(env, cid: int) -> np.ndarray:
    """Held cube center minus TCP (world xyz) [m]."""
    return env.cube_pose(cid)["pos"] - env.tcp_pose()[0]


# ====================================================================== end pose + expert
def end_pose(env, bowl_c) -> dict | None:
    """Fixed mv-to-bowl end: TCP at the place pose over the perceived bowl center, gripper down, roll 0."""
    p = env.bowl_place_pos(np.asarray(bowl_c, float)[:2])
    r = env.ik(p)
    if not r.success:
        return None
    q = np.array(r.q, float)[:5]
    q[4] = 0.0
    err = float(np.linalg.norm(env.kin.fk(q)[0] - p))
    return None if err > 2e-3 else {"q": q, "tcp": p}


def feedback_action(env, q, q_goal, lead: float = LEAD) -> tuple[np.ndarray, str]:
    """Stateless expert (mv v2 form): lead-capped step toward q_goal; lift-first while low and far."""
    q, g = np.asarray(q, float)[:5], np.asarray(q_goal, float)
    tcp, p_goal = env.kin.fk(q)[0], env.kin.fk(g)[0]
    phase = "move"
    if tcp[2] < p_goal[2] - LIFT_DZ and np.linalg.norm(tcp[:2] - p_goal[:2]) > LIFT_R:
        r = env.ik(np.r_[tcp[:2], p_goal[2]], yaw=env.kin.yaw(q), q_init=q)
        if r.success:
            g, phase = np.asarray(r.q, float)[:5], "via_lift"
    e = g - q
    E = float(np.abs(e).max())
    return (g.copy() if E <= lead else q + e * (lead / E)), phase


def bad_contacts(env, cid: int) -> list:
    """Contacts of the robot (moving links) or the held cube with anything but each other / the robot's own links:
    table, bowl, other cubes. (The base body excluded.)"""
    m, d = env.model, env.data
    root = m.body(env.robot.root_body).id
    cube_b = m.geom_bodyid[env.cube_geom[cid]]
    mover = lambda b: (b in env._robot_bodies and b != root) or b == cube_b
    out = []
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if not (mover(b1) or mover(b2)):
            continue
        if (b1 in env._robot_bodies or b1 == cube_b) and (b2 in env._robot_bodies or b2 == cube_b):
            continue                                    # gripper-cube (the grasp) and robot self/adjacent contacts
        out.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)))
    return out


# ====================================================================== runtime done check (no GT)
DONE_XY = 0.025             # FK TCP xy within this of the perceived place pose [m] (review #2: ~p95 of mv-to-cube
                            # v2's TCP error at done, 2.66 cm; its p99 4.6 cm exceeds the bowl tolerance ~3.5 cm)
DONE_XY_SOFT = 0.03         # after the soft timeout (eval/pipeline): relaxed window
DONE_Z = 0.01               # FK TCP z within this of the place height [m]
DONE_SPEED = 0.005          # max per-step joint change [rad] (0.15 rad/s) ...
DONE_FRAMES = 6             # ... for this many consecutive steps (0.2 s = pipeline.done_hold_s)


class RuntimeDone:
    """mv-to-bowl done, observable only: measured joints (FK) + the step-4 perceived bowl center. Arrived = TCP near the
    place pose over the perceived center AND the arm still (speed gate, as mv-to-cube v2) for DONE_FRAMES steps.

        d = RuntimeDone(env, bowl_c); ... every control step: if d.update(env.get_joint_positions()): done"""

    def __init__(self, env, bowl_c):
        self.env, self.p = env, env.bowl_place_pos(np.asarray(bowl_c, float)[:2])
        self.prev, self.n = None, 0
        self.last = {}

    def relax(self, xy: float = DONE_XY_SOFT):
        self.xy = xy

    xy = DONE_XY

    def update(self, q) -> bool:
        q = np.asarray(q, float)[:5]
        tcp = self.env.kin.fk(q)[0]
        dxy, dz = float(np.linalg.norm(tcp[:2] - self.p[:2])), float(tcp[2] - self.p[2])
        speed = float(np.abs(q - self.prev).max()) if self.prev is not None else np.inf
        self.prev = q
        ok = dxy <= self.xy and abs(dz) <= DONE_Z and speed <= DONE_SPEED
        self.n = self.n + 1 if ok else 0
        self.last = {"dxy": dxy, "dz": dz, "speed": speed}
        return self.n >= DONE_FRAMES
