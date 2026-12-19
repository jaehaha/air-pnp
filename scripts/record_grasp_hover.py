"""Record the ACT-grasp dataset starting from the mv-to-cube END pose (act_grasp_v3).

    ~/miniconda3/envs/air-pnp-train/bin/python scripts/record_grasp_hover.py --episodes 10 --seed 90000 --out data/grasp_v3_test
    ~/miniconda3/envs/air-pnp-train/bin/python scripts/record_demos.py --check data/grasp_v3_test

Same features / storage / recorder as `record_demos.py --policy grasp` (act_grasp_v2): this script only swaps the
episode function and then reuses record_demos.record() unchanged (policy name "grasp", task "grasp the masked cube").

Episode:
  start  = planning.mv.sample_mv_end_pose(env, perceived target xyz, rng) -- the SAME sampler the mv-to-cube recorder
           uses, so the grasp start distribution = the mv-to-cube end distribution (height above the cube, wrist roll
           neutral +- 15 deg, cube center at a random offset in the wrist image). The arm is teleported there (not
           recorded) and the rendered GT wrist mask must pass planning.mv.wrist_done (else re-sampled).
  expert = planning.motions.grasp_from_hover: optional hold -> descend to hover_dz above the grasp pose while rotating
           the wrist to the cube yaw (square-equivalent closest to the start yaw, <= 45 deg) -> descend the rest ->
           close -> lift -> hold. Phase durations sampled per episode (TIMING) -> episode lengths vary.
  Kept from v2: neutral-seeded IK (sampler), square_yaw, MAX_JOINT_JUMP guard (episode re-sampled on a larger step),
           tight IK tolerances in cartesian_line. New guard: an expert with an IK failure is re-sampled too.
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
from planning import mv as MV
from sim import add_config_args

TIMING = {                       # uniform ranges [s] per phase (GraspTiming fields)
    "pre_hold_s": (0.0, 0.3),
    "descend_s": (0.8, 1.3),
    "descend_final_s": (0.4, 0.7),
    "pre_close_s": (0.1, 0.4),
    "close_s": (0.7, 1.0),
    "lift_s": (0.6, 1.0),
    "lift_hold_s": (0.2, 0.6),
}
START_TRIES = 10                 # sampler calls until the rendered wrist mask passes the start check
MIN_START_DZ = 0.02              # with joint noise: start TCP at least this far above the cube top [m]
CFG = {"ranges": MV.MvEndRanges(), "joint_noise": 0.0, "start_check": "done",  # set from the CLI in main()
       "end_tail": None}
SETTLE_MIN_FRAMES = 3            # --end-after-close: earliest settle check this many frames after the close command
SETTLE_MAX_VEL = 0.05            # ... gripper |velocity| below this = settled (= the pipeline done / PostCloseLift gate)


def start_ok(mask, mode: str) -> tuple[bool, dict]:
    """done = planning.mv.wrist_done (mv done window); visible = cube fully in the wrist image (area + border only)."""
    d = MV.wrist_done(mask)
    if mode == "done":
        return d["done"], d
    return bool(d["area_frac"] >= MV.DONE_MIN_AREA_FRAC and d["clipped"] is False), d


def grasp_hover_episode(env, finder, ds, seed: int, rng, P: M.MotionParams) -> dict | None:
    env.reset(seed=seed)
    tgt = RD.pick_target(env, finder, rng)
    if tgt is None:
        return None
    color, xyz, gt = tgt
    cid = gt["id"]
    e, d = None, None
    for tries in range(1, START_TRIES + 1):
        e = MV.sample_mv_end_pose(env, xyz, rng, CFG["ranges"])
        if e is None:
            continue
        q = np.asarray(e["q"], float).copy()
        if CFG["joint_noise"] > 0:
            q = q + rng.normal(0.0, CFG["joint_noise"], size=q.shape)
        RD.teleport_arm(env, seed, q)
        if env.tcp_pose()[0][2] < env.cfg.cubes.size + MIN_START_DZ:
            continue
        good, d = start_ok(env.cube_mask(cid, "wrist"), CFG["start_check"])
        if good:
            break
    else:
        return {"skip": f"no mv end pose passing the wrist {CFG['start_check']} check"}
    scene = RD.scene_meta(env)
    q0 = env.get_joint_positions()
    p0 = env.tcp_pose()[0]
    T = M.GraspTiming(**{k: float(rng.uniform(*v)) for k, v in TIMING.items()})
    seg = M.grasp_from_hover(env, q0, xyz[:2], gt["yaw"], P, p_start=p0, T=T)
    if not seg.ik_ok:
        return {"skip": "expert IK failure"}
    arm = np.vstack([q0[:5], np.asarray(seg.actions)[:, :5]])
    jump = float(np.abs(np.diff(arm, axis=0)).max())
    if jump > RD.MAX_JOINT_JUMP:
        return {"skip": f"expert joint jump > {RD.MAX_JOINT_JUMP} rad"}
    rec = RD.EpisodeRecorder(env, ds, RD.TASKS["grasp"],
                             lambda so, sw: (env.cube_mask(cid, seg=so), env.cube_mask(cid, "wrist", seg=sw)))
    rec.target_id = cid
    trim = None
    if CFG["end_tail"] is None:
        finished = rec.run(seg, max_frames=env.steps(RD.GRASP_TIMEOUT_S))
    else:
        # grasp_v4: the episode ends end_tail frames after the gripper has settled on the close (no lift recorded).
        # The expert plan (and its rng draws) is the v3 one, so the same seeds give v3's episodes cut short.
        i_close, i_lift = dict(seg.phases)["close"], dict(seg.phases)["lift"]
        st = {"settled": None}

        def stop():
            if st["settled"] is None and rec.n >= i_close + SETTLE_MIN_FRAMES \
                    and abs(env.get_gripper_state()["velocity"]) < SETTLE_MAX_VEL:
                st["settled"] = rec.n
            if CFG["end_tail"] == "close":               # the whole close phase (closed hold), up to the lift
                return rec.n >= i_lift
            return st["settled"] is not None and rec.n >= st["settled"] + CFG["end_tail"]

        stopped = rec.run(seg, stop_fn=stop, max_frames=env.steps(RD.GRASP_TIMEOUT_S))
        finished = bool(stopped and st["settled"] is not None)
        check_end = bool(env.grasp_check())
        g_end = float(env.get_gripper_state()["position"])
        lift = M.post_close_lift(env, P)               # NOT recorded: does the recorded close hold the cube?
        for a in lift.actions:
            env.step(a)
        trim = {"close_frame": int(i_close), "settled_frame": st["settled"], "tail": CFG["end_tail"],
                "closed_frames": int(rec.n - i_close),
                "grasp_check_at_end": check_end, "gripper_pos_at_end": g_end,
                "v3_frames": int(len(seg.actions))}
    lifted = bool(env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.03)
    check = env.grasp_check()
    ok = bool(finished and lifted and check)
    pg = M.grasp_pos(env, xyz[:2], P)
    return {"color": color, "target_id": int(cid), "success": ok, "grasp_check": bool(check), "lifted_gt": lifted,
            "final_gripper": RD.gripper_meta(env), "start": "mv_end_pose",
            "start_q": np.round(q0, 4).tolist(), "start_tcp": np.round(p0, 4).tolist(),
            "start_height_m": e["height"], "start_roll_offset_deg": e["roll_offset_deg"],
            "start_px_offset": np.round(e["px_offset"], 4).tolist(), "start_sampler_tries": e["tries"],
            "start_tries": tries, "start_wrist_done": {k: d[k] for k in ("done", "du", "dv", "area_frac")},
            "start_xy_to_grasp_cm": float(np.linalg.norm(p0[:2] - pg[:2]) * 100),
            "start_yaw": float(env.kin.yaw(q0)), "timing": T.__dict__,
            "ik_ok": bool(seg.ik_ok), "max_joint_jump_rad": jump,
            "target_yaw_aligned_roll_deg": float(np.degrees(arm[-1, 4] - q0[4])),
            "target_pos_perceived": xyz.round(4).tolist(), "target_pos_gt": gt["pos"].round(4).tolist(),
            "target_xy_err_cm": float(np.linalg.norm(xyz[:2] - gt["pos"][:2]) * 100),
            "target_yaw_gt": float(gt["yaw"]), "target_yaw_used": float(gt["yaw"]), "yaw_source": "gt (privileged expert)",
            **scene, "mask_source": "gt-seg", "mask_lost": rec.mask_lost, "n_frames": rec.n,
            "start_sim_state": rec.start_state, "trim": trim,
            "success_note": None if trim is None else "lifted / grasp_check after the unrecorded scripted post_close_lift",
            "reason": "ok" if ok else ("timeout" if not finished else "not lifted" if not lifted else "grasp_check failed")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True, help="first scene seed (v3: 90000..; not mv 40000-47999, not >= 100000)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mask-storage", choices=["video", "image"], default="video")
    ap.add_argument("--offset", type=float, default=MV.MvEndRanges.offset, help="cube-center pixel offset, +- frac of W,H")
    ap.add_argument("--height", type=float, nargs=2, default=MV.MvEndRanges.height, help="TCP above the cube top [m]")
    ap.add_argument("--roll", type=float, default=MV.MvEndRanges.roll_deg, help="wrist roll = neutral +- this [deg]")
    ap.add_argument("--joint-noise", type=float, default=0.0, help="Gaussian sigma [rad] added to the 5 start joints")
    ap.add_argument("--start-check", choices=["done", "visible"],
                    help="done = mv done window (default if offset <= 0.10), visible = fully in the wrist image")
    for k, (lo, hi) in TIMING.items():
        ap.add_argument("--" + k[:-2].replace("_", "-"), type=float, nargs=2, default=(lo, hi), metavar=("LO", "HI"),
                        help=f"{k} range [s] (default {lo} {hi})")
    ap.add_argument("--end-after-close", metavar="TAIL", default=None,
                    help="grasp_v4: end the episode before the lift (no lift recorded; success checked with an "
                         "unrecorded scripted post_close_lift). TAIL = 'close': after the whole close phase (closed "
                         "hold, 21-30 frames), or N: N frames after the gripper settles. Default: v3 (full episode)")
    args = ap.parse_args()
    t = args.end_after_close
    CFG["end_tail"] = None if t is None else ("close" if t == "close" else int(t))
    CFG["ranges"] = MV.MvEndRanges(height=tuple(args.height), roll_deg=args.roll, offset=args.offset)
    CFG["joint_noise"] = args.joint_noise
    CFG["start_check"] = args.start_check or ("done" if args.offset <= MV.DONE_WINDOW else "visible")
    for k in TIMING:
        TIMING[k] = tuple(getattr(args, k[:-2]))
    if 40000 <= args.seed < 48000 or args.seed + args.episodes * 3 >= 100000:
        sys.exit(f"seed {args.seed}: overlaps the mv-to-cube seeds (40000-47999) or the eval seeds (>= 100000)")
    args.policy, args.mv_yaw, args.check = "grasp", None, None
    RD.grasp_episode = grasp_hover_episode            # record() dispatches policy "grasp" to this name
    RD.record(args)
    info_p = Path(args.out) / "meta" / "air_pnp_info.json"
    info = json.loads(info_p.read_text())
    info.update(grasp_start="mv_end_pose (planning.mv.sample_mv_end_pose)", mv_end_ranges=CFG["ranges"].__dict__,
                start_joint_noise_rad=CFG["joint_noise"], start_check=CFG["start_check"],
                mv_done={"window": MV.DONE_WINDOW, "min_area_frac": MV.DONE_MIN_AREA_FRAC, "border_px": MV.DONE_BORDER_PX},
                grasp_timing_ranges=TIMING, expert="planning.motions.grasp_from_hover", recorder="scripts/record_grasp_hover.py",
                grasp_end="full (close -> lift -> hold)" if CFG["end_tail"] is None else
                ("whole close phase, up to the lift" if CFG["end_tail"] == "close" else
                 f"close settled + {CFG['end_tail']} frames") + " (no lift; use the scripted post_close_lift at runtime)",
                lift_recorded=CFG["end_tail"] is None,
                settle={"min_frames": SETTLE_MIN_FRAMES, "max_vel": SETTLE_MAX_VEL} if CFG["end_tail"] is not None else None)
    info_p.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
