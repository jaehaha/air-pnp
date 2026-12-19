"""Scripted pick: color prompt -> target cube (farthest reachable) -> IK -> grasp -> lift -> above bowl -> release.

Target selection (--target):
  perception (default): overview RGB -> HSV color mask -> mask->3D -> reach filter -> farthest (smallest mask area);
                        bowl mask -> bowl center (silhouette fit). The perceived cube xy is used for the grasp and the
                        perceived bowl center for the place pose; the cube yaw (wrist roll) is still taken from GT.
  gt:                   ground-truth farthest reachable cube of that color and GT bowl position.

    .venv/bin/python scripts/scripted_pick.py --episodes 20
    .venv/bin/python scripts/scripted_pick.py --target gt --color red --episodes 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import numpy as np

from perception import TargetFinder
from planning import motions as M
from planning.motions import MotionParams
from sim import PickPlaceEnv, add_config_args, config_from_args

P = MotionParams()                                   # all motion timings/heights: planning/motions.py
PREGRASP_HEIGHT, GRASP_DZ, LIFT_HEIGHT = P.pregrasp_height, P.grasp_dz, P.lift_height   # (kept for main/)


class Recorder:
    def __init__(self, env, enabled, every=2, size=(320, 240)):
        self.env, self.enabled, self.every, self.size, self.frames, self.k = env, enabled, every, size, [], 0

    def __call__(self):
        if not self.enabled:
            return
        self.k += 1
        if self.k % self.every:
            return
        w, h = self.size
        self.frames.append(np.concatenate([self.env.render("overview", w, h), self.env.render("wrist", w, h)], 1))


def scripted_pick(env: PickPlaceEnv, target: dict, rec, bowl_xy=None) -> dict:
    """IK pick of `target` (dict with pos/yaw/id) and release above the bowl at bowl_xy (default: GT bowl),
    built from the shared motion generators. Returns per-phase info."""
    yaw = target["yaw"]          # gripper closing axis aligned with a cube face (wrist roll)
    xy = target["pos"][:2]
    step = lambda a: rec()
    info = {"ik_ok": True}

    # 1) pre-grasp above the cube (gripper partly open)
    seg = M.approach(env, env.get_joint_positions(), xy, yaw, P)
    M.run_segment(env, seg, step)
    info["ik_ok"] &= seg.ik_ok
    info["pregrasp_err"] = float(np.linalg.norm(env.tcp_pose()[0] - seg.p_end))

    # 2) descend (Cartesian straight line), close, lift
    seg = M.grasp(env, seg.q_end, xy, yaw, P)
    M.run_segment(env, seg, step)
    info["ik_ok"] &= seg.ik_ok

    # 3) grasp check (gripper value): stalled on the cube = not fully closed + effort
    h = env.cfg.cubes.size / 2
    info["gripper"] = env.get_gripper_state()
    info["grasp_gt"] = bool(env.cube_pose(target["id"])["pos"][2] > h + 0.03)
    info["grasp_check"] = env.grasp_check()

    # 4) coarse move above the bowl (TCP bowl.place_height above the rim), release
    seg = M.move_above_bowl(env, env.get_joint_positions(), env.bowl_xy if bowl_xy is None else bowl_xy, yaw, P)
    M.run_segment(env, seg, step)
    info["ik_ok"] &= seg.ik_ok
    M.run_segment(env, M.release(env, seg.q_end, P), step)
    # retreat to home
    M.run_segment(env, M.go_home(env, env.get_joint_positions(), P), step)
    info["success"] = env.cube_in_bowl(target["id"])
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--color", default=None, help="color prompt (default: random color that has a reachable cube)")
    ap.add_argument("--target", choices=["perception", "gt"], default="perception",
                    help="perception: overview RGB -> color mask -> farthest reachable (no GT); "
                         "gt: ground-truth farthest reachable cube")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=str(ROOT / "outputs" / "scripted_pick.mp4"))
    ap.add_argument("--frames-dir", default=str(ROOT / "outputs" / "scripted_pick_frames"))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    results = []
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        if args.color:
            color = args.color
        else:   # a color the robot can actually pick in this scene (GT only chooses the prompt, not the cube)
            ok = sorted({c["color"] for c in env.cube_poses() if env.cube_reachable(c["id"])})
            color = ok[env.rng.integers(len(ok))]
        gt = env.farthest_reachable_cube(color)
        bowl_xy, bowl_err_cm = None, 0.0
        if args.target == "gt":
            target = gt
        else:
            bres = finder.find_bowl(env.render("overview"))
            if bres["center"] is None:
                print(f"ep {ep:2d} no bowl found -> skipped", flush=True)
                results.append(dict(ep=ep, color=color, skipped=True, gt_none=False))
                continue
            bowl_xy = bres["center"][:2]
            bowl_err_cm = float(np.linalg.norm(bowl_xy - env.bowl_xy) * 100)
            res = finder.find(env.render("overview"), color)
            if res["xyz"] is None:
                target = None
            else:   # perceived position; yaw is not estimated yet -> taken from the nearest same-color cube
                same = [c for c in env.cube_poses() if c["color"] == color]
                near = min(same, key=lambda c: np.linalg.norm(c["pos"][:2] - res["xyz"][:2]))
                target = dict(near, pos=np.array([*res["xyz"][:2], cfg.cubes.size / 2]))
        if target is None:
            print(f"ep {ep:2d} {color:6s} no reachable {color} cube "
                  f"({'GT agrees' if gt is None else 'GT has one'}) -> skipped", flush=True)
            results.append(dict(ep=ep, color=color, skipped=True, gt_none=gt is None))
            continue
        picked_gt = gt is not None and target["id"] == gt["id"]
        target_ok = target["color"] == color and env.cube_reachable(target["id"])
        pos_err_cm = float(np.linalg.norm(target["pos"][:2] - env.cube_pose(target["id"])["pos"][:2]) * 100)
        rec = Recorder(env, enabled=(ep == 0 and not args.no_video))
        info = scripted_pick(env, target, rec, bowl_xy=bowl_xy)
        r_base = float(np.linalg.norm(target["pos"][:2] - env.base_pos[:2]))
        info.update(ep=ep, color=color, cube_xy=target["pos"][:2].round(3).tolist(), r=r_base, skipped=False,
                    target_ok=target_ok, target_is_gt=picked_gt, pos_err_cm=pos_err_cm, bowl_err_cm=bowl_err_cm)
        results.append(info)
        g = info["gripper"]
        print(f"ep {ep:2d} {color:6s} [{args.target}: reachable {color}={target_ok}, GT-farthest={picked_gt}, xy err {pos_err_cm:.2f}cm, bowl err {bowl_err_cm:.2f}cm] "
              f"xy={info['cube_xy']} r={r_base:.3f} yaw={np.rad2deg(target['yaw']):+5.1f}deg "
              f"ik_ok={info['ik_ok']} grasped={info['grasp_gt']} check={info['grasp_check']} "
              f"grip_pos={g['position']:+.3f} effort={g['effort']:+.3f} -> success={info['success']}", flush=True)
        if ep == 0 and rec.frames:
            Path(args.video).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(args.video, rec.frames, fps=round(1 / (env.control_dt * rec.every)), quality=7, macro_block_size=8)
            fd = Path(args.frames_dir)
            fd.mkdir(parents=True, exist_ok=True)
            for k in range(0, len(rec.frames), 10):
                imageio.imwrite(fd / f"frame_{k:04d}.png", rec.frames[k])
            print(f"saved video {args.video} ({len(rec.frames)} frames) and frames in {fd}")

    run = [r for r in results if not r["skipped"]]
    sk = [r for r in results if r["skipped"]]
    mean = lambda k: np.mean([r[k] for r in run]) if run else float("nan")
    print(f"\nrobot={cfg.robot.name}  target={args.target}  episodes={len(results)}  picked={len(run)}  "
          f"skipped(no reachable cube)={len(sk)} (GT agrees {sum(r['gt_none'] for r in sk)}/{len(sk)})")
    print(f"  cube_in_bowl={mean('success'):.0%}  grasp(lifted)={mean('grasp_gt'):.0%}  "
          f"gripper-check agreement={np.mean([r['grasp_gt'] == r['grasp_check'] for r in run]):.0%}  ik_ok={mean('ik_ok'):.0%}")
    print(f"  target is a reachable cube of the prompted color: {mean('target_ok'):.0%}   "
          f"(secondary: = GT farthest reachable {mean('target_is_gt'):.0%})   "
          f"target xy error: mean {mean('pos_err_cm'):.2f} cm, max {max((r['pos_err_cm'] for r in run), default=0):.2f} cm")
    print(f"  bowl center error (perceived, used for the place pose): mean {mean('bowl_err_cm'):.2f} cm, "
          f"max {max((r['bowl_err_cm'] for r in run), default=0):.2f} cm")


if __name__ == "__main__":
    main()
