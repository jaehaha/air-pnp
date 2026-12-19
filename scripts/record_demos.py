"""Record ACT demonstration datasets (LeRobot v0.5.1 format) with the scripted expert in MuJoCo.

    ~/miniconda3/envs/air-pnp-train/bin/python scripts/record_demos.py --policy grasp --episodes 10 --out data/grasp_test
    ~/miniconda3/envs/air-pnp-train/bin/python scripts/record_demos.py --policy place --episodes 10 --out data/place_test
    ~/miniconda3/envs/air-pnp-train/bin/python scripts/record_demos.py --check data/grasp_test   # load + replay ep 0

Runs in the air-pnp-train env (lerobot + mujoco). fps = env control rate (sim.control_hz, 30), 640x480.

Features per frame (obs before the step, action = the command sent at that step):
  observation.images.overview / .wrist             RGB, stored as video
  observation.images.overview_mask / .wrist_mask   0/255 mask repeated to 3 channels, stored as lossless PNG images
  observation.state   (6) 5 arm joints [rad] + gripper joint (1.0 open .. 0.0 closed)
  action              (6) 5 arm joint targets [rad] + gripper joint target (same units as the state)
  debug.*             privileged sim values for analysis only (not policy inputs)
Masks come from MuJoCo GT segmentation (env.render_segmentation, multisampling off, aligned with the RGB).

Datasets:
  grasp: the arm starts at the pre-grasp pose above the target cube + random offset (xy +-2 cm, z +-1 cm), wrist roll
         neutral (no yaw alignment). Recorded: descend -> align yaw -> descend -> close -> lift -> hold.
         Masks: target cube in both cameras for the whole episode. Success: grasp_check and the cube is lifted.
  place: the cube is grasped and carried above the bowl unrecorded; the arm starts at the place pose (TCP
         bowl.place_height above the rim over the PERCEIVED bowl center) + random xy offset (+-3 cm). Recorded:
         align over the perceived bowl center -> open -> wait until the cube has settled.
         Masks: bowl in both cameras, holes filled (the held/dropped cube does not cut a hole; the wrist mask
         may be empty). Success: the cube is in the bowl.
Failed episodes are saved too, with success=False in meta/air_pnp_episodes.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from perception import TargetFinder
from perception.segment import _fill_holes      # bowl masks hole-filled like the HSV bowl mask (cube inside)
from planning import motions as M
from planning.mv import MvEndRanges, sample_mv_end_pose, wrist_done
from planning import mv as MV
from sim import PickPlaceEnv, add_config_args, config_from_args

FPS = 30                     # = sim.control_hz (asserted at start)
GRASP_TIMEOUT_S = 6.0
MAX_JOINT_JUMP = 0.1          # rad per frame; a larger arm-joint step in the expert = IK branch flip -> episode re-sampled
PLACE_TIMEOUT_S = 6.0
SETTLE_SPEED = 0.01          # cube speed [m/s] below which it counts as settled
SETTLE_HOLD_S = 0.1          # ... for this long (after the gripper has been open RELEASE_OPEN_S)
PLACE_ALIGN_S = 1.0
TASKS = {"grasp": "grasp the masked cube", "place": "place into the masked bowl",     # docs/act_data_spec.md
         "mv": "move above the masked cube"}
PHASES = ["descend", "align", "descend_final", "pre_close", "close", "lift", "lift_hold",   # grasp
          "align_over", "open", "settle",                                                   # place
          "pre_hold", "move", "end_hold",                                                   # mv (appended: old indices kept)
          "via_lift"]                                                                       # mv v2 lift-first
# mv-to-cube: random start pose -> hover (pre-grasp) above the masked cube
MV_JOINT_FRAC = 0.9          # start joints sampled uniformly within this fraction of the actuator ranges
MV_MIN_TCP_Z = 0.05          # start TCP at least this high [m]
MV_VISIBLE_FRAC = 0.95       # target cube pixels (overview) with the arm at the start >= this x at home
MV_SPEED = (0.6, 1.2)        # max-joint speed [rad/s] of the min-jerk move (peak per-frame step 1.875 v / fps)
MV_MIN_MOVE_S = 0.8
MV_PRE_HOLD_S = (0.0, 0.3)
MV_END_HOLD_S = (0.3, 1.0)
MV_MAX_TCP_ERR = 0.005       # final TCP vs hover pose [m]
MV_START_TRIES = 200
# mv v2: deterministic end pose (planning.mv.mv_end_pose_fixed), stateless feedback expert (planning.mv.mv_feedback_action)
MV2_NEAR_FRAC = 0.25         # fraction of near-target starts: end pose + per-joint U(+-s), s ~ U(MV2_NEAR_NOISE)
MV2_NEAR_NOISE = (0.1, 0.4)  # [rad]
MV2_NEAR_VISIBLE_FRAC = 0.5  # near-target starts hover over the cube: overview visibility relaxed to 50 % of home
MV2_PRE_HOLD_FRAMES = (0, 3) # inclusive
MV2_END_HOLD_FRAMES = (10, 15)
MV2_TIMEOUT_S = 12.0
STATE_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def features(h: int, w: int, mask_storage: str = "image", mv: bool = False) -> dict:
    img = lambda dtype: {"dtype": dtype, "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    vec = lambda names: {"dtype": "float32", "shape": (len(names),), "names": names}
    return {
        "observation.images.overview": img("video"),
        "observation.images.wrist": img("video"),
        "observation.images.overview_mask": img(mask_storage),   # "image" = lossless PNG; "video" = AV1 (threshold >127)
        "observation.images.wrist_mask": img(mask_storage),
        "observation.state": vec(STATE_NAMES),
        "action": vec(STATE_NAMES),
        "debug.target_pos": vec(["x", "y", "z"]),            # GT target cube position
        "debug.tcp_pos": vec(["x", "y", "z"]),
        "debug.gripper_effort": vec(["effort"]),
        "debug.wrist_T": vec([f"T{i}{j}" for i in range(4) for j in range(4)]),   # world->wrist cam (OpenCV), row-major
        "debug.bowl_pos": vec(["x", "y", "z"]),              # GT bowl center (rim height)
        "debug.phase": vec(["phase_index"]),                 # index into PHASES (meta/air_pnp_info.json)
        **({"debug.done": vec(["done"]),                      # mv: wrist GT target mask centered (planning.mv.wrist_done)
            "debug.wrist_centroid_offset": vec(["du", "dv"])}  # mv: centroid - center, fraction of W/H (0,0 if empty)
           if mv else {}),
    }


def mask3(m: np.ndarray) -> np.ndarray:
    return np.repeat((m.astype(np.uint8) * 255)[..., None], 3, axis=2)


class EpisodeRecorder:
    """Builds LeRobot frames: observation before each env.step, action = the command of that step."""

    def __init__(self, env, ds, task: str, mask_fn):
        self.env, self.ds, self.task, self.mask_fn = env, ds, task, mask_fn
        self.n = 0
        self.target_id = None
        d = env.data                                         # full sim state at the first recorded frame (replay)
        self.start_state = {"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ctrl": d.ctrl.tolist(),
                            "act": d.act.tolist(), "time": float(d.time)}
        self.mask_lost = {"overview": 0, "wrist": 0}         # frames with an empty mask
        self.done_log = None                                 # mv: per-frame wrist_done results
        self.done_window = MV.DONE_WINDOW                    # mv v2: MV.DONE_WINDOW_RUNTIME

    def frame(self, action, phase: str):
        env = self.env
        ov, wr = env.render("overview"), env.render("wrist")
        seg_ov, seg_wr = env.render_segmentation("overview"), env.render_segmentation("wrist")
        m_ov, m_wr = self.mask_fn(seg_ov, seg_wr)
        self.mask_lost["overview"] += int(not m_ov.any())
        self.mask_lost["wrist"] += int(not m_wr.any())
        g = env.get_gripper_state()
        tgt = env.cube_pose(self.target_id)["pos"] if self.target_id is not None else np.zeros(3)
        f = {
            "observation.images.overview": ov, "observation.images.wrist": wr,
            "observation.images.overview_mask": mask3(m_ov), "observation.images.wrist_mask": mask3(m_wr),
            "observation.state": np.append(env.get_joint_positions(), g["position"]).astype(np.float32),
            "action": env.clip_action(action).astype(np.float32),       # what env.step applies
            "debug.target_pos": np.asarray(tgt, np.float32),
            "debug.tcp_pos": env.tcp_pose()[0].astype(np.float32),
            "debug.gripper_effort": np.array([g["effort"]], np.float32),
            "debug.wrist_T": env.camera_extrinsics("wrist").reshape(-1).astype(np.float32),
            "debug.bowl_pos": np.array([*env.bowl_xy, env.cfg.bowl.height], np.float32),
            "debug.phase": np.array([PHASES.index(phase)], np.float32),
            **self._done_fields(m_wr),
            "task": self.task,
        }
        self.ds.add_frame(f)
        self.n += 1

    def _done_fields(self, m_wr) -> dict:
        if self.done_log is None:
            return {}
        d = wrist_done(m_wr, self.done_window)
        self.done_log.append(d)
        return {"debug.done": np.array([float(d["done"])], np.float32),
                "debug.wrist_centroid_offset": np.array([d["du"] or 0.0, d["dv"] or 0.0], np.float32)}

    def run(self, seg: M.Segment, phase_map=None, stop_fn=None, max_frames=None) -> bool:
        """Record + execute a segment. Returns False if max_frames was hit."""
        bounds = seg.phases + [(None, len(seg.actions))]
        for (name, a0), (_, a1) in zip(bounds[:-1], bounds[1:]):
            name = (phase_map or {}).get(name, name)
            for a in seg.actions[a0:a1]:
                if max_frames is not None and self.n >= max_frames:
                    return False
                self.frame(a, name)
                self.env.step(a)
                if stop_fn is not None and stop_fn():
                    return True
        return True


def pick_target(env, finder, rng):
    """Color with a reachable cube -> perceived target (smallest mask area among reachable), as in the pipeline.
    Returns (color, perceived xyz, GT cube dict) or None."""
    colors = sorted({c["color"] for c in env.cube_poses() if env.cube_reachable(c["id"])})
    rng.shuffle(colors)
    for color in colors:
        res = finder.find(env.render("overview"), color)
        if res["xyz"] is None:
            continue                                   # e.g. reach-boundary flip: try another color
        same = [c for c in env.cube_poses() if c["color"] == color]
        gt = min(same, key=lambda c: np.linalg.norm(c["pos"][:2] - res["xyz"][:2]))
        return color, np.asarray(res["xyz"], float), gt
    return None


def scene_meta(env) -> dict:
    """GT poses of all cubes + bowl at the episode start."""
    return {"cubes_gt": [{"id": c["id"], "color": c["color"], "pos": np.round(c["pos"], 4).tolist(),
                          "yaw": round(float(c["yaw"]), 4)} for c in env.cube_poses()],
            "bowl_xy_gt": np.round(env.bowl_xy, 4).tolist()}


def gripper_meta(env) -> dict:
    g = env.get_gripper_state()
    return {k: round(float(g[k]), 4) for k in ("position", "velocity", "closure", "effort")}


def teleport_arm(env, seed: int, q):
    """Same scene (seed), arm placed at q (not recorded)."""
    env.reset(seed=seed, q_arm=q)


# ====================================================================== grasp episodes
def grasp_episode(env, finder, ds, seed: int, rng, P: M.MotionParams) -> dict | None:
    env.reset(seed=seed)
    tgt = pick_target(env, finder, rng)
    if tgt is None:
        return None
    color, xyz, gt = tgt
    off = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(-0.01, 0.01)])
    p_start = M.pregrasp_pos(env, xyz[:2], P) + off
    q_n = M.neutral_q(env, p_start)
    yaw0 = env.kin.yaw(q_n)
    r = env.ik(p_start, yaw=yaw0, q_init=q_n)            # seeded at roll 0: no start on the roll ~ pi IK branch
    if not r.success:
        return {"skip": "no IK for the offset start pose"}
    teleport_arm(env, seed, r.q)
    scene = scene_meta(env)
    q0 = env.get_joint_positions()
    cid = gt["id"]
    rec = EpisodeRecorder(env, ds, TASKS["grasp"],
                          lambda so, sw: (env.cube_mask(cid, seg=so), env.cube_mask(cid, "wrist", seg=sw)))
    rec.target_id = cid
    seg = M.grasp(env, q0, xyz[:2], gt["yaw"], P, p_start=env.tcp_pose()[0], yaw_start=env.kin.yaw(q0))
    arm = np.vstack([q0[:5], np.asarray(seg.actions)[:, :5]])
    jump = float(np.abs(np.diff(arm, axis=0)).max())
    if jump > MAX_JOINT_JUMP:                              # IK branch flip in the expert: re-sample (next seed)
        return {"skip": f"expert joint jump > {MAX_JOINT_JUMP} rad"}
    finished = rec.run(seg, max_frames=env.steps(GRASP_TIMEOUT_S))
    lifted = bool(env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.03)
    check = env.grasp_check()
    ok = bool(finished and lifted and check)
    return {"color": color, "target_id": int(cid), "success": ok, "grasp_check": bool(check), "lifted_gt": lifted,
            "final_gripper": gripper_meta(env), "start_offset": off.round(4).tolist(), "start_yaw": float(yaw0),
            "ik_ok": bool(seg.ik_ok), "max_joint_jump_rad": jump,
            "target_yaw_aligned_roll_deg": float(np.degrees(arm[-1, 4] - q0[4])) if len(arm) else None,
            "target_pos_perceived": xyz.round(4).tolist(), "target_pos_gt": gt["pos"].round(4).tolist(),
            "target_xy_err_cm": float(np.linalg.norm(xyz[:2] - gt["pos"][:2]) * 100),
            "target_yaw_gt": float(gt["yaw"]), "target_yaw_used": float(gt["yaw"]), "yaw_source": "gt (privileged expert)",
            **scene, "mask_source": "gt-seg", "mask_lost": rec.mask_lost, "n_frames": rec.n,
            "start_sim_state": rec.start_state,
            "reason": "ok" if ok else ("timeout" if not finished else "not lifted" if not lifted else "grasp_check failed")}


# ====================================================================== mv-to-cube episodes
def _robot_contacts(env) -> list:
    """Contacts involving a moving robot geom (the base body excluded): robot-table/cube/bowl and self-contacts."""
    m, d = env.model, env.data
    root = m.body(env.robot.root_body).id if hasattr(env.robot, "root_body") else None
    out = []
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        r1, r2 = b1 in env._robot_bodies and b1 != root, b2 in env._robot_bodies and b2 != root
        if not (r1 or r2):
            continue
        if b1 in env._robot_bodies and b2 in env._robot_bodies and (m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1
                                                                    or b1 == b2):
            continue
        out.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)))
    return out


def _mv_plan(env, q0, q_hover, rng):
    """Expert actions: pre-hold at q0, min-jerk (randomized speed) to q_hover, end hold. Gripper at pre-grasp opening."""
    from planning.trajectory import min_jerk
    dist = float(np.abs(q_hover - q0).max())
    v = float(rng.uniform(*MV_SPEED))
    move_s = max(MV_MIN_MOVE_S, dist / v)
    pre_s, end_s = float(rng.uniform(*MV_PRE_HOLD_S)), float(rng.uniform(*MV_END_HOLD_S))
    seg = M.Segment("mv")
    g = env.grip_pregrasp
    seg.hold("pre_hold", q0, g, pre_s, env.control_dt)
    seg.add("move", min_jerk(q0, q_hover, env.steps(move_s)), g)
    seg.hold("end_hold", q_hover, g, end_s, env.control_dt)
    return seg, {"joint_dist_rad": dist, "speed_rad_s": v, "move_s": move_s, "pre_hold_s": pre_s, "end_hold_s": end_s}


def mv_episode(env, finder, ds, seed: int, rng, P: M.MotionParams, yaw_mode: str = "random") -> dict | None:
    env.reset(seed=seed)
    tgt = pick_target(env, finder, rng)
    if tgt is None:
        return None
    color, xyz, gt = tgt
    cid = gt["id"]
    px_home = int(env.cube_mask(cid, "overview", 320, 240).sum())
    # end pose (= grasp v3 start): shared sampler, target centered in the wrist cam, randomized height/offset/roll
    endp = sample_mv_end_pose(env, xyz, rng, MvEndRanges(roll_deg=0.0) if yaw_mode == "neutral_exact" else None)
    if endp is None:
        return {"skip": "no end pose"}
    q_hover, p_hover = np.asarray(endp["q"], float), np.asarray(endp["tcp"], float)
    yaw_h, yaw_n = endp["yaw"], endp["neutral_yaw"]
    lo, hi = env.model.actuator_ctrlrange[env.arm_act].T
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * MV_JOINT_FRAC
    why = {}
    for tries in range(1, MV_START_TRIES + 1):
        q_sample = rng.uniform(mid - half, mid + half)
        teleport_arm(env, seed, q_sample)
        bad = None
        if _robot_contacts(env):
            bad = "start in contact"
        elif env.tcp_pose()[0][2] < MV_MIN_TCP_Z:
            bad = "start TCP too low"
        elif env.cube_mask(cid, "overview", 320, 240).sum() < MV_VISIBLE_FRAC * px_home:
            bad = "start occludes the cube"
        if bad is None:
            q0 = env.get_joint_positions()           # after the reset settle
            seg, timing = _mv_plan(env, q0, q_hover, rng)
            arm = np.vstack([q0, np.asarray(seg.actions)[:, :5]])
            jump = float(np.abs(np.diff(arm, axis=0)).max())
            hit = []
            for a in seg.actions:                    # dry run (no rendering): contacts along the path
                env.step(a)
                hit = _robot_contacts(env)
                if hit:
                    break
            err = float(np.linalg.norm(env.tcp_pose()[0] - p_hover))
            if hit:
                bad = "path contact"
            elif jump > MAX_JOINT_JUMP:
                bad = f"joint jump > {MAX_JOINT_JUMP}"
            elif err > MV_MAX_TCP_ERR:
                bad = "final TCP error"
            elif not wrist_done(env.cube_mask(cid, "wrist"))["done"]:
                bad = "end not done (wrist mask)"
            elif env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.002 or \
                    np.linalg.norm(env.cube_pose(cid)["pos"][:2] - gt["pos"][:2]) > 0.002:
                bad = "target cube disturbed"
        if bad is None:
            break
        why[bad] = why.get(bad, 0) + 1
    else:
        return {"skip": "no valid start pose"}
    # record: same sampled start (deterministic reset + settle) -> the accepted dry run is reproduced exactly
    teleport_arm(env, seed, q_sample)
    scene = scene_meta(env)
    p_start = env.tcp_pose()[0]
    rec = EpisodeRecorder(env, ds, TASKS["mv"],
                          lambda so, sw: (env.cube_mask(cid, seg=so), env.cube_mask(cid, "wrist", seg=sw)))
    rec.target_id = cid
    rec.done_log = []
    rec.run(seg)
    p_end = env.tcp_pose()[0]
    d_end = wrist_done(env.cube_mask(cid, "wrist"))
    dl = rec.done_log
    first_done = next((i for i, d in enumerate(dl) if d["done"]), None)
    err = float(np.linalg.norm(p_end - p_hover))
    yaw_err = float(np.degrees(abs(((env.kin.yaw(env.get_joint_positions()) - yaw_h) + np.pi) % (2 * np.pi) - np.pi)))
    ok = bool(err <= MV_MAX_TCP_ERR and d_end["done"] and not _robot_contacts(env))
    lo, hi = env.model.actuator_ctrlrange[env.arm_act].T
    return {"color": color, "target_id": int(cid), "success": ok, "ik_ok": True, "max_joint_jump_rad": jump,
            "start_q": np.round(q0, 4).tolist(), "start_tcp": np.round(p_start, 4).tolist(),
            "start_q_norm": np.round((q0 - (lo + hi) / 2) / ((hi - lo) / 2), 3).tolist(),
            "hover_q": np.round(q_hover, 4).tolist(), "hover_pos": np.round(p_hover, 4).tolist(),
            "hover_yaw": float(yaw_h), "neutral_yaw": float(yaw_n),
            "end_pose": {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in endp.items()},
            "end_done": d_end, "first_done_frame": first_done, "done_frames": int(sum(d["done"] for d in dl)),
            "final_tcp_err_mm": err * 1000, "final_yaw_err_deg": yaw_err,
            "start_tries": tries, "start_rejects": why, **timing,
            "target_pos_perceived": xyz.round(4).tolist(), "target_pos_gt": gt["pos"].round(4).tolist(),
            "target_xy_err_cm": float(np.linalg.norm(xyz[:2] - gt["pos"][:2]) * 100),
            "target_yaw_gt": float(gt["yaw"]), "yaw_source": "gt (privileged expert)",
            **scene, "mask_source": "gt-seg", "mask_lost": rec.mask_lost, "n_frames": rec.n,
            "start_sim_state": rec.start_state, "reason": "ok" if ok else "final TCP error / not done / contact"}


def mv2_plan(env, seed: int, rng, cid: int, gt: dict, xyz, q_goal, p_goal, px_home: int) -> dict | None:
    """mv v2 start sampling + rejection + closed-loop expert dry run (shared by the recorder and scripts/eval_mv.py).
    Returns None if no valid start was found in MV_START_TRIES."""
    lo, hi = env.model.actuator_ctrlrange[env.arm_act].T
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * MV_JOINT_FRAC
    near = bool(rng.random() < MV2_NEAR_FRAC)
    n_pre = int(rng.integers(MV2_PRE_HOLD_FRAMES[0], MV2_PRE_HOLD_FRAMES[1] + 1))
    n_end = int(rng.integers(MV2_END_HOLD_FRAMES[0], MV2_END_HOLD_FRAMES[1] + 1))
    t_max = env.steps(MV2_TIMEOUT_S)
    why = {}
    for tries in range(1, MV_START_TRIES + 1):
        if near:
            s_near = float(rng.uniform(*MV2_NEAR_NOISE))
            q_sample = np.clip(q_goal + rng.uniform(-s_near, s_near, size=5), lo, hi)
        else:
            q_sample = rng.uniform(mid - half, mid + half)
        teleport_arm(env, seed, q_sample)
        bad = None
        if _robot_contacts(env):
            bad = "start in contact"
        elif env.tcp_pose()[0][2] < MV_MIN_TCP_Z:
            bad = "start TCP too low"
        elif env.cube_mask(cid, "overview", 320, 240).sum() < (MV2_NEAR_VISIBLE_FRAC if near else MV_VISIBLE_FRAC) * px_home:
            bad = "start occludes the cube"
        if bad is None:                              # closed-loop dry run (no rendering)
            q0 = env.get_joint_positions()
            g = env.grip_pregrasp
            acts, phs = [q0.copy()] * n_pre, ["pre_hold"] * n_pre
            for a in acts:
                env.step(np.append(a, g))
            conv, hit = None, []
            for t in range(t_max):
                a, ph = MV.mv_feedback_action(env, env.get_joint_positions(), q_goal, xyz)
                acts.append(a); phs.append(ph)
                env.step(np.append(a, g))
                hit = _robot_contacts(env)
                if hit:
                    break
                if np.abs(q_goal - env.get_joint_positions()).max() < MV.MV2_CONV_TOL:
                    conv = len(acts)
                    break
            if not hit and conv is not None:
                for _ in range(n_end):               # end hold: the same stateless expert (outputs q_goal there)
                    a, _ = MV.mv_feedback_action(env, env.get_joint_positions(), q_goal, xyz)
                    acts.append(a); phs.append("end_hold")
                    env.step(np.append(a, g))
                    hit = hit or _robot_contacts(env)
            arm = np.vstack([q0] + acts)
            jump = float(np.abs(np.diff(arm, axis=0)).max())
            err = float(np.linalg.norm(env.tcp_pose()[0] - p_goal))
            if hit:
                bad = "path contact"
            elif conv is None:
                bad = "no convergence"
            elif jump > MAX_JOINT_JUMP:
                bad = f"joint jump > {MAX_JOINT_JUMP}"
            elif err > MV_MAX_TCP_ERR:
                bad = "final TCP error"
            elif not wrist_done(env.cube_mask(cid, "wrist"))["done"]:
                bad = "end not done (wrist mask)"
            elif env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.002 or \
                    np.linalg.norm(env.cube_pose(cid)["pos"][:2] - gt["pos"][:2]) > 0.002:
                bad = "target cube disturbed"
            q_dry = env.get_joint_positions()
        if bad is None:
            break
        why[bad] = why.get(bad, 0) + 1
    else:
        return None
    return {"near": near, "s_near": s_near if near else None, "n_pre": n_pre, "n_end": n_end, "q_sample": q_sample,
            "q0": q0, "acts": acts, "phs": phs, "conv": conv, "jump": jump, "tries": tries, "why": why, "q_dry": q_dry,
            "grip": g}


def mv2_episode(env, finder, ds, seed: int, rng, P: M.MotionParams) -> dict | None:
    """mv-to-cube v2: random or near-target start -> feedback expert to the fixed centered end pose -> short hold."""
    env.reset(seed=seed)
    tgt = pick_target(env, finder, rng)
    if tgt is None:
        return None
    color, xyz, gt = tgt
    cid = gt["id"]
    px_home = int(env.cube_mask(cid, "overview", 320, 240).sum())
    endp = MV.mv_end_pose_fixed(env, xyz)
    if endp is None:
        return {"skip": "no end pose"}
    q_goal, p_goal = np.asarray(endp["q"], float), np.asarray(endp["tcp"], float)
    pl = mv2_plan(env, seed, rng, cid, gt, xyz, q_goal, p_goal, px_home)
    if pl is None:
        return {"skip": "no valid start pose"}
    near, s_near, n_pre, n_end, q_sample, q0, acts, phs, conv, jump, tries, why, q_dry, g = (pl[k] for k in (
        "near", "s_near", "n_pre", "n_end", "q_sample", "q0", "acts", "phs", "conv", "jump", "tries", "why", "q_dry",
        "grip"))
    lo, hi = env.model.actuator_ctrlrange[env.arm_act].T
    mid = (lo + hi) / 2
    seg = M.Segment("mv2")
    # build the segment from the closed-loop actions; replay is exact (deterministic sim, rendering has no effect)
    for i, (a, ph) in enumerate(zip(acts, phs)):
        if i == 0 or ph != phs[i - 1]:
            seg.phases.append((ph, i))
        seg.actions.append(np.append(a, g))
    teleport_arm(env, seed, q_sample)
    scene = scene_meta(env)
    p_start = env.tcp_pose()[0]
    rec = EpisodeRecorder(env, ds, TASKS["mv"],
                          lambda so, sw: (env.cube_mask(cid, seg=so), env.cube_mask(cid, "wrist", seg=sw)))
    rec.target_id = cid
    rec.done_log, rec.done_window = [], MV.DONE_WINDOW_RUNTIME
    rec.run(seg)
    replay_dev = float(np.abs(env.get_joint_positions() - q_dry).max())
    p_end = env.tcp_pose()[0]
    d_end = wrist_done(env.cube_mask(cid, "wrist"), MV.DONE_WINDOW_RUNTIME)
    d_end_strict = wrist_done(env.cube_mask(cid, "wrist"))
    dl = rec.done_log
    first_done = next((i for i, d in enumerate(dl) if d["done"]), None)
    err = float(np.linalg.norm(p_end - p_goal))
    ok = bool(err <= MV_MAX_TCP_ERR and d_end_strict["done"] and replay_dev < 1e-4 and not _robot_contacts(env))
    return {"color": color, "target_id": int(cid), "success": ok, "ik_ok": True, "mv_version": 2,
            "max_joint_jump_rad": jump, "start_kind": "near" if near else "random",
            "near_noise_rad": s_near if near else None,
            "start_q": np.round(q0, 4).tolist(), "start_tcp": np.round(p_start, 4).tolist(),
            "start_q_norm": np.round((q0 - mid) / ((hi - lo) / 2), 3).tolist(),
            "joint_dist_rad": float(np.abs(q_goal - q0).max()),
            "hover_q": np.round(q_goal, 4).tolist(), "hover_pos": np.round(p_goal, 4).tolist(),
            "end_pose": {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in endp.items()},
            "pre_hold_frames": n_pre, "converged_frame": conv, "converge_s": (conv - n_pre) / FPS,
            "end_hold_frames": n_end, "via_lift_frames": int(sum(p == "via_lift" for p in phs)),
            "end_done": d_end, "end_done_strict": d_end_strict, "done_window": MV.DONE_WINDOW_RUNTIME,
            "first_done_frame": first_done, "done_frames": int(sum(d["done"] for d in dl)),
            "final_tcp_err_mm": err * 1000, "replay_dev_rad": replay_dev,
            "end_overview_visible_frac": float(env.cube_mask(cid, "overview", 320, 240).sum() / max(px_home, 1)),
            "start_tries": tries, "start_rejects": why,
            "target_pos_perceived": xyz.round(4).tolist(), "target_pos_gt": gt["pos"].round(4).tolist(),
            "target_xy_err_cm": float(np.linalg.norm(xyz[:2] - gt["pos"][:2]) * 100),
            "target_yaw_gt": float(gt["yaw"]),
            **scene, "mask_source": "gt-seg", "mask_lost": rec.mask_lost, "n_frames": rec.n,
            "start_sim_state": rec.start_state, "reason": "ok" if ok else "final TCP error / not done / replay / contact"}


# ====================================================================== place episodes
def place_episode(env, finder, ds, seed: int, rng, P: M.MotionParams) -> dict | None:
    env.reset(seed=seed)
    scene = scene_meta(env)
    tgt = pick_target(env, finder, rng)
    if tgt is None:
        return None
    color, xyz, gt = tgt
    cid = gt["id"]
    bres = finder.find_bowl(env.render("overview"))
    if bres["center"] is None:
        return {"skip": "bowl not found"}
    bowl_c = bres["center"]
    # unrecorded: approach, grasp (yaw aligned), lift
    s1 = M.approach(env, env.get_joint_positions(), xyz[:2], gt["yaw"], P)
    M.run_segment(env, s1)
    s2 = M.grasp(env, s1.q_end, xyz[:2], gt["yaw"], P)
    M.run_segment(env, s2)
    if env.cube_pose(cid)["pos"][2] < env.cfg.cubes.size / 2 + 0.03:
        return {"skip": "setup grasp failed"}
    grasp_ok = env.grasp_check()
    # unrecorded: carry to the place pose over the perceived bowl center + xy offset
    off = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.0])
    p_place = env.bowl_place_pos(bowl_c[:2])
    s3 = M.move_above_bowl(env, env.get_joint_positions(), bowl_c[:2], gt["yaw"], P, p_target=p_place + off)
    M.run_segment(env, s3)
    if not s3.ik_ok:
        return {"skip": "no IK for the offset place start"}
    if env.cube_pose(cid)["pos"][2] < env.cfg.cubes.size / 2 + 0.03:
        return {"skip": "cube dropped while carrying"}
    rec = EpisodeRecorder(env, ds, TASKS["place"],
                          lambda so, sw: (_fill_holes(env.bowl_mask(seg=so)), _fill_holes(env.bowl_mask("wrist", seg=sw))))
    rec.target_id = cid
    max_frames = env.steps(PLACE_TIMEOUT_S)
    # recorded: align over the perceived bowl center (fixed roll), open, wait for the cube to settle
    q = env.get_joint_positions()
    seg = M.align_over(env, q, env.tcp_pose()[0], p_place, P, seconds=PLACE_ALIGN_S)
    seg_ok = seg.ik_ok
    rec.run(seg, phase_map={"align": "align_over"}, max_frames=max_frames)
    seg = M.release(env, seg.q_end, P)
    rec.run(seg, max_frames=max_frames)
    # settle: hold open until the cube is still for SETTLE_HOLD_S (GT, termination only) or timeout
    still = {"n": 0}
    dof = env.model.jnt_dofadr[env.model.joint(f"cube{cid}_joint").id]

    def settled():
        v = np.linalg.norm(env.data.qvel[dof:dof + 3])            # GT linear speed (termination only)
        still["n"] = still["n"] + 1 if v < SETTLE_SPEED else 0
        return still["n"] >= env.steps(SETTLE_HOLD_S)

    hold = M.Segment("settle")
    hold.hold("settle", seg.q_end, env.grip_open, PLACE_TIMEOUT_S, env.control_dt)
    finished = rec.run(hold, stop_fn=settled, max_frames=max_frames)
    ok = bool(env.cube_in_bowl(cid))
    return {"color": color, "target_id": int(cid), "success": ok, "grasp_check": bool(grasp_ok),
            "final_gripper": gripper_meta(env), "start_offset": off.round(4).tolist(), "ik_ok": bool(s3.ik_ok and seg_ok),
            "target_pos_perceived": xyz.round(4).tolist(), "target_pos_gt": gt["pos"].round(4).tolist(),
            "target_xy_err_cm": float(np.linalg.norm(xyz[:2] - gt["pos"][:2]) * 100), "target_yaw_gt": float(gt["yaw"]),
            "bowl_xy_perceived": bowl_c[:2].round(4).tolist(), "bowl_fit_iou": float(bres["fit_iou"]),
            "bowl_xy_err_cm": float(np.linalg.norm(bowl_c[:2] - env.bowl_xy) * 100),
            "settled": bool(still["n"] >= env.steps(SETTLE_HOLD_S)),
            **scene, "mask_source": "gt-seg", "mask_lost": rec.mask_lost, "n_frames": rec.n,
            "start_sim_state": rec.start_state,
            "reason": "ok" if ok else ("timeout" if not finished else "cube not in bowl")}


# ====================================================================== main
def record(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    assert env.control_hz == FPS and abs(env.n_substeps * env.model.opt.timestep - 1 / FPS) < 1e-12, \
        f"control rate {env.control_hz} Hz != dataset fps {FPS}"
    finder = TargetFinder(env)
    out = Path(args.out)
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists; pass --overwrite to replace it")
        shutil.rmtree(out)
    ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=FPS, root=out, robot_type="omx_follower_sim",
                               features=features(cfg.render.height, cfg.render.width, args.mask_storage, mv=args.policy == "mv"), use_videos=True,
                               image_writer_threads=4)
    P = M.MotionParams()
    if args.policy == "mv":
        fn = mv2_episode if args.mv_version == 2 else (lambda *x: mv_episode(*x, yaw_mode=args.mv_yaw))
    else:
        fn = grasp_episode if args.policy == "grasp" else place_episode
    rng = np.random.default_rng(args.seed)
    metas, skips, seed, t0 = [], {}, args.seed, time.time()
    while len(metas) < args.episodes:
        meta = fn(env, finder, ds, seed, rng, P)
        if meta is None or "skip" in meta:
            why = "no reachable target" if meta is None else meta["skip"]
            skips[why] = skips.get(why, 0) + 1
            if ds.has_pending_frames():
                ds.clear_episode_buffer()
            seed += 1
            continue
        ds.save_episode()
        meta.update(episode_index=len(metas), policy=args.policy, seed=seed, task=TASKS[args.policy])
        metas.append(meta)
        print(f"ep {meta['episode_index']:3d} seed {seed}: {meta['color']:6s} {meta['n_frames']} frames "
              f"-> success={meta['success']} ({meta['reason']})", flush=True)
        seed += 1
    ds.finalize()
    img = out / "images"                                 # LeRobot's temp PNG dir (emptied after encoding)
    if img.exists():
        left = [f for f in img.rglob("*") if f.is_file()]
        if left:
            print(f"warning: {len(left)} temp files left in {img}")
        else:
            shutil.rmtree(img)
    (out / "meta" / "air_pnp_episodes.jsonl").write_text("".join(json.dumps(m) + "\n" for m in metas))
    cfg_text = Path(args.config).read_text()
    (out / "meta" / "air_pnp_env.yaml").write_text(cfg_text)
    (out / "meta" / "air_pnp_info.json").write_text(json.dumps({
        "env_yaml": Path(args.config).name, "env_yaml_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
        "config_overrides": args.set, "mask_storage": args.mask_storage,
        "overview_K": env.camera_intrinsics("overview").round(4).tolist(),
        "overview_T_world_to_cam": env.camera_extrinsics("overview").round(6).tolist(),
        "wrist_K": env.camera_intrinsics("wrist").round(4).tolist(),
        "policy": args.policy, "fps": FPS, **({"mv_version": args.mv_version} if args.policy == "mv" else {}), "phases": PHASES, "tasks": TASKS, "gripper": "joint value, 1.0 open .. 0.0 closed",
        "masks": "MuJoCo GT segmentation", "skipped_setups": skips, "seed0": args.seed,
        "motion_params": M.MotionParams().__dict__}, indent=1))
    n_ok = sum(m["success"] for m in metas)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"\n{args.policy}: {len(metas)} episodes, success {n_ok}/{len(metas)}, frames {sum(m['n_frames'] for m in metas)}, "
          f"skipped setups {skips}, {size / 1e6:.1f} MB, {time.time() - t0:.0f} s -> {out}")


def check(args):
    """Load with LeRobotDataset, write episode 0 to a video, and replay its actions open-loop in the sim."""
    import imageio.v2 as imageio
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = Path(args.check)
    ds = LeRobotDataset(repo_id=f"local/{out.name}", root=out, video_backend="pyav")   # torchcodec .so fails to load here
    metas = [json.loads(l) for l in (out / "meta" / "air_pnp_episodes.jsonl").read_text().splitlines()]
    info = json.loads((out / "meta" / "air_pnp_info.json").read_text())
    print(f"loaded {out}: {ds.num_episodes} episodes, {ds.num_frames} frames, fps {ds.fps}, features {sorted(ds.features)}")
    # consistency: LeRobot metadata vs our side file vs the recorder's feature spec
    want = set(features(480, 640, mv=info["policy"] == "mv")) | {"timestamp", "frame_index", "episode_index", "index", "task_index"}
    eps = ds.meta.episodes
    problems = []
    if set(ds.features) != want:
        problems.append(f"features differ: missing {want - set(ds.features)}, extra {set(ds.features) - want}")
    if ds.num_episodes != len(metas):
        problems.append(f"{ds.num_episodes} episodes vs {len(metas)} side-file rows")
    if [m["episode_index"] for m in metas] != list(range(len(metas))):
        problems.append("side-file episode_index is not 0..N-1")
    if sum(m["n_frames"] for m in metas) != ds.num_frames:
        problems.append(f"side-file frames {sum(m['n_frames'] for m in metas)} != {ds.num_frames}")
    lens = [int(eps[i]["length"]) for i in range(ds.num_episodes)]
    if lens != [m["n_frames"] for m in metas[:len(lens)]]:
        problems.append("per-episode lengths differ between LeRobot and the side file")
    if len({m["seed"] for m in metas}) != len(metas):
        problems.append("duplicate scene seeds")
    n_ok = sum(m["success"] for m in metas)
    print(f"  consistency: {'OK' if not problems else 'PROBLEMS: ' + '; '.join(problems)}  "
          f"(success {n_ok}/{len(metas)}, seeds {min(m['seed'] for m in metas)}..{max(m['seed'] for m in metas)})")
    ep = int(args.episode)
    a0, a1 = int(eps[ep]["dataset_from_index"]), int(eps[ep]["dataset_to_index"])
    idx = list(range(a0, a1))
    assert all(int(ds.hf_dataset[i]["episode_index"]) == ep for i in (a0, a1 - 1))
    frames, states, actions = [], [], []
    for i in idx:
        it = ds[i]
        im = lambda k: (it[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        top = np.concatenate([im("observation.images.overview"), im("observation.images.wrist")], 1)
        bot = np.concatenate([im("observation.images.overview_mask"), im("observation.images.wrist_mask")], 1)
        frames.append(np.concatenate([top, bot], 0)[::2, ::2])
        states.append(it["observation.state"].numpy())
        actions.append(it["action"].numpy())
    vid = out / f"episode{ep}_check.mp4"     # (outside meta/ and data/: not part of the dataset)
    imageio.mimsave(vid, frames, fps=ds.fps, quality=7, macro_block_size=8)
    print(f"episode {ep}: {len(idx)} frames -> {vid}")
    m0 = ds[idx[0]]["observation.images.overview_mask"].numpy() * 255
    print(f"  overview mask frame 0: {int((m0[0] > 127).sum())} px on; values in (15, 240): {int(((m0 > 15) & (m0 < 240)).sum())}")

    # open-loop replay: same scene + start state, same actions -> the recorded states should be reproduced
    m = metas[ep]
    print(f"  episode {ep}: seed {m['seed']}" + (f", from shard {m['shard']} episode {m['shard_episode_index']}" if "shard" in m else ""))
    cfg = config_from_args(argparse.Namespace(config=args.config, set=args.set))
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    env.reset(seed=m["seed"])                               # scene incl. bowl pose
    st = m["start_sim_state"]                               # exact sim state at the first recorded frame
    for k in ("qpos", "qvel", "ctrl", "act"):
        getattr(env.data, k)[:] = st[k]
    env.data.time = st["time"]
    mujoco.mj_forward(env.model, env.data)
    err = []
    for s, a in zip(states, actions):
        err.append(np.abs(np.append(env.get_joint_positions(), env.get_gripper_state()["position"]) - s).max())
        env.step(a)
    print(f"  replay: max |state - recorded state| over the episode: {max(err):.2e} (first frame {err[0]:.2e})")
    print(f"  replay outcome: cube_in_bowl={env.cube_in_bowl(m['target_id'])}") if info["policy"] == "place" else None
    if info["policy"] == "mv":
        e = np.linalg.norm(env.tcp_pose()[0] - np.array(m["hover_pos"])) * 1000
        print(f"  replay outcome: final TCP-to-hover error {e:.2f} mm (recorded {m['final_tcp_err_mm']:.2f} mm)")
    if info["policy"] == "grasp":
        lifted = bool(env.cube_pose(m["target_id"])["pos"][2] > env.cfg.cubes.size / 2 + 0.03)
        print(f"  replay outcome: lifted={lifted}, grasp_check={env.grasp_check()}  (recorded success={m['success']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--policy", choices=["grasp", "place", "mv"], help="mv = mv-to-cube (random start -> hover above the cube)")
    ap.add_argument("--mv-yaw", choices=["random", "neutral_exact"], default="random",
                    help="mv v1 end wrist roll: neutral +- 15 deg (default, planning.mv.MvEndRanges) or exactly neutral")
    ap.add_argument("--mv-version", type=int, choices=[1, 2], default=1,
                    help="mv: 1 = random end pose + min-jerk (act_mv_to_cube); 2 = fixed centered end + feedback expert")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--out", help="dataset dir, e.g. data/grasp_v1")
    ap.add_argument("--seed", type=int, default=0, help="first scene seed")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mask-storage", choices=["video", "image"], default="video",
                    help="masks as AV1 video (spec default; threshold >127 at load) or lossless PNG images")
    ap.add_argument("--check", metavar="DATASET_DIR", help="load a recorded dataset, write a video, replay")
    ap.add_argument("--episode", default=0)
    args = ap.parse_args()
    if args.check:
        check(args)
    elif args.policy and args.out:
        record(args)
    else:
        ap.error("need --policy and --out (record) or --check DIR")


if __name__ == "__main__":
    main()
