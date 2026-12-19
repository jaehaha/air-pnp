"""Isolated ACT-grasp evaluation with diagnostics (stage-1 eval; complements main/eval_policies.py --modes grasp).

    TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python scripts/eval_act_grasp.py \
        --ckpt checkpoints/act/grasp --episodes 50 --masks runtime --n-action-steps 30 --tag rt_n30

Setup = main/eval_policies.eval_grasp (= the demo start distribution): perceived target (record_demos.pick_target with
rng(seed)), arm teleported to pre-grasp + offset (xy +-2 cm, z +-1 cm; --xy-scale / --z-shift widen it), neutral roll.
--start hover: instead the grasp_v3 start distribution (= the mv-to-cube hand-off): planning.mv.sample_mv_end_pose
(cube pixel offset +-0.20, TCP 3..11 cm above the cube top, roll neutral +-25 deg) + N(0, 0.02) joint noise, the target
fully visible in the wrist camera (as scripts/record_grasp_hover.py).
Done / success = the pipeline's step-3 done condition (TCP lifted, gripper commanded closed and still for
pipeline.done_hold_s), then GT lifted + env.grasp_check().

--masks runtime  what run_pipeline feeds the policy (main/masks.MaskTracker): before the close the step-1 HSV overview
                 mask (taken at the home pose) + the wrist GT stub; after the close (cmd > 0.9) the overview FK
                 projection (method A) and the wrist HSV tracker. Per-frame IoU vs GT is logged (mask mismatch).
--masks gt       GT segmentation of the target in both cameras (= the demos).

Per episode: success, category, steps, close step (first cmd > 0.75; pre-grasp = 0.5), TCP at the close relative to the GT grasp pose
(dz, dxy) and the yaw error, start offset, mask IoU (runtime). Output: outputs/eval/<--out>/<tag>/rows.jsonl +
summary.json + H.264 videos (overview | wrist over overview_mask | wrist_mask, 15 fps).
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "main"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import record_demos as RD
import run_pipeline as rp
from masks import MaskTracker
from perception import TargetFinder
from planning import motions as M
from planning import mv as MV
from policies import ACTPolicyRunner, PostCloseLift, post_close_lift_mode
from sim import PickPlaceEnv, add_config_args, config_from_args


HOVER_TRIES = 10              # = record_grasp_hover.START_TRIES
HOVER_MIN_DZ = 0.02           # = record_grasp_hover.MIN_START_DZ


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


class GTMasks:
    def __init__(self, env, cid, size):
        self.env, self.cid, (self.w, self.h) = env, cid, size

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        e = self.env
        return e.cube_mask(self.cid, "overview", self.w, self.h), e.cube_mask(self.cid, "wrist", self.w, self.h)


class Measured:
    """Wraps a mask source; logs IoU of its masks vs GT per frame and keeps the last masks for videos."""

    def __init__(self, inner, env, cid, size, measure: bool):
        self.inner, self.gt, self.measure = inner, GTMasks(env, cid, size), measure
        self.log = []          # (closed, iou_ov, iou_wr)
        self.closed = False
        self.last = None

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        ov, wr = self.inner.update(rgb_overview, rgb_wrist, T_wrist)
        if self.measure:
            g_ov, g_wr = self.gt.update(rgb_overview, rgb_wrist, T_wrist)
            self.log.append((self.closed, iou(ov, g_ov), iou(wr, g_wr)))
        self.last = (rgb_overview, rgb_wrist, ov, wr)
        return ov, wr


class HiresObs:
    """Training-path images: render at the recorded 640x480 and resize like policy/train_act.Prep
    (RGB: antialiased bilinear; masks: area then > 0.5). Masks are produced at 640x480 by the mask source."""

    def __init__(self, env, hw):
        import torch
        import torch.nn.functional as F
        self.env, self.hw, self.torch, self.F = env, hw, torch, F

    def _rgb(self, x):
        t = self.torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255
        t = self.F.interpolate(t, size=self.hw, mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)
        return (t[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

    def _mask(self, m):
        t = self.torch.from_numpy(m.astype(np.float32))[None, None]
        return (self.F.interpolate(t, size=self.hw, mode="area")[0, 0] > 0.5).numpy()

    def __call__(self, env, policy, masks):
        ov, wr = env.render("overview"), env.render("wrist")
        mo, mw = masks.update(ov, wr, env.camera_extrinsics("wrist"))
        ov, wr, mo, mw = self._rgb(ov), self._rgb(wr), self._mask(mo), self._mask(mw)
        masks.last = (ov, wr, mo, mw)
        to3 = lambda x: np.repeat((x.astype(np.uint8) * 255)[..., None], 3, 2)
        return {"observation.state": rp.state6(env), "observation.images.overview": ov,
                "observation.images.wrist": wr, "observation.images.overview_mask": to3(mo),
                "observation.images.wrist_mask": to3(mw)}


def frame_of(m: Measured):
    ov, wr, mo, mw = m.last
    to3 = lambda x: np.repeat((x.astype(np.uint8) * 255)[..., None], 3, 2)
    return np.concatenate([np.concatenate([ov, wr], 1), np.concatenate([to3(mo), to3(mw)], 1)], 0)


def episode(env, finder, pol, seed, args, want_video):
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    tgt = RD.pick_target(env, finder, rng)
    if tgt is None:
        return {"seed": seed, "skip": "no reachable target"}, None
    color, xyz, gt = tgt
    res = finder.find(env.render("overview"), color)          # step-1 HSV mask at the home pose (runtime source)
    P = rp.P
    cid = gt["id"]
    hover = None
    if args.start == "hover":                       # = grasp_v3 / mv-to-cube hand-off start (record_grasp_hover.py)
        R = MV.MvEndRanges(height=tuple(args.hover_height), roll_deg=args.hover_roll, offset=args.hover_offset)
        for _ in range(HOVER_TRIES):
            e = MV.sample_mv_end_pose(env, xyz, rng, R)
            if e is None:
                continue
            q = np.asarray(e["q"], float) + rng.normal(0.0, args.hover_joint_noise, size=5)
            RD.teleport_arm(env, seed, q)
            if env.tcp_pose()[0][2] < env.cfg.cubes.size + HOVER_MIN_DZ:
                continue
            d = MV.wrist_done(env.cube_mask(cid, "wrist"))
            if d["area_frac"] >= MV.DONE_MIN_AREA_FRAC and d["clipped"] is False:
                hover = {"height_cm": e["height"] * 100, "roll_offset_deg": e["roll_offset_deg"],
                         "px_offset": np.round(e["px_offset"], 4).tolist(), "wrist_du": d["du"], "wrist_dv": d["dv"],
                         "in_done_window": bool(abs(d["du"]) <= MV.DONE_WINDOW_RUNTIME and abs(d["dv"]) <= MV.DONE_WINDOW_RUNTIME)}
                break
        else:
            return {"seed": seed, "skip": "no hover start passing the wrist visibility check"}, None
        off = env.tcp_pose()[0] - M.pregrasp_pos(env, xyz[:2], P)
    else:
        off = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(-0.01, 0.01)])
        off[:2] *= args.xy_scale
        off[2] += args.z_shift
        p_start = M.pregrasp_pos(env, xyz[:2], P) + off
        q_n = M.neutral_q(env, p_start)                 # = record_demos (v2) / eval_policies: IK seeded at roll 0
        r = env.ik(p_start, yaw=env.kin.yaw(q_n), q_init=q_n)    # (no start on the roll ~ pi IK branch)
        if not r.success:
            return {"seed": seed, "skip": "no IK for the offset start pose"}, None
        RD.teleport_arm(env, seed, r.q)
    size = (env.cfg.render.width, env.cfg.render.height) if args.hires else rp._size(pol)
    build = HiresObs(env, pol.image_hw) if args.hires else (lambda e, p, m: rp.build_obs(e, p, m))
    if args.masks == "runtime":
        inner = MaskTracker(env, size)
        inner.set_cube(res["mask"], res["xyz"], float(gt["yaw"]), cid, color)
    else:
        inner = GTMasks(env, cid, size)
    masks = Measured(inner, env, cid, size, measure=(args.masks == "runtime"))
    pol.policy.config.n_action_steps = args.n_action_steps
    pol.reset({})
    z_grasp_plan = M.grasp_pos(env, xyz[:2], P)[2]
    z_lifted = z_grasp_plan + 0.8 * P.lift_height
    p_cube = gt["pos"]                                         # GT cube center at the start
    z_grasp_gt = p_cube[2] + P.grasp_dz

    frames, close, streak, done = [], None, 0, False
    acts = []
    r_ref = env.ik(M.grasp_pos(env, p_cube[:2], P), yaw=float(gt["yaw"]))      # scripted reference grasp joints
    pan_ref = float(r_ref.q[0])
    max_steps = env.steps(args.timeout_s)
    t0 = time.perf_counter()
    for t in range(max_steps):
        a = np.asarray(pol.act(build(env, pol, masks)), float)
        acts.append(a)
        env.step(a)
        cmd = env.gripper_joint_to_cmd(a[5])
        if cmd > 0.9 and args.masks == "runtime":
            inner.on_close()
            masks.closed = True
        if close is None and cmd > 0.75:              # pre-grasp opening is cmd 0.5; closed = 1.0
            tcp = env.tcp_pose()[0]
            yaw_err = np.degrees(abs(((env.kin.yaw(env.get_joint_positions()) - gt["yaw"]) + np.pi / 4) % (np.pi / 2) - np.pi / 4))
            close = {"step": t, "dz_cm": float((tcp[2] - z_grasp_gt) * 100),
                     "pan_err_deg": float(np.degrees(abs(env.get_joint_positions()[0] - pan_ref))),
                     "dxy_cm": float(np.linalg.norm(tcp[:2] - p_cube[:2]) * 100), "yaw_err_deg": float(yaw_err)}
        if want_video and t % 2 == 0:
            frames.append(frame_of(masks))
        ok_now = (env.tcp_pose()[0][2] > z_lifted and cmd > 0.9 and abs(env.get_gripper_state()["velocity"]) < 0.05)
        streak = streak + 1 if ok_now else 0
        if streak >= env.steps(env.cfg.pipeline.done_hold_s):
            done = True
            break
        if getattr(pol, "exit", None) and pol.finished:     # PostCloseLift failed-grip exit: a failure here (no retry)
            break
    A = np.array(acts)
    jump = np.abs(np.diff(A[:, :5], axis=0)).max(1) if len(A) > 1 else np.zeros(0)   # per-step max arm-joint change [rad]
    period = pol.replan_every or pol.policy.config.n_action_steps
    at_replan = np.array([t % period == 0 for t in range(1, len(A))], bool)          # jump INTO step t
    lifted = bool(env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.03)
    check = bool(env.grasp_check())
    ok = bool(done and lifted and check)
    if ok:
        cat = "ok"
    elif getattr(pol, "exit", None) == "failed_grip":
        cat = "failed grip exit (opened, rose)"
    elif close is None:
        cat = "never closed"
    elif not lifted:
        cat = "closed, not lifted (missed / dropped)"
    elif not done:
        cat = "lifted, done condition not met (timeout)"
    else:
        cat = "grasp_check failed"
    row = {"seed": seed, "color": color, "ok": ok, "category": cat, "steps": t + 1, "done": done, "lifted_gt": lifted,
           "grasp_check": check, "start_offset_cm": (off * 100).round(2).tolist(), "close": close,
           "start": args.start, "hover": hover,
           "xy_err_cm_perceived": float(np.linalg.norm(xyz[:2] - p_cube[:2]) * 100),
           "wall_s": time.perf_counter() - t0,
           "jump_max_rad": float(jump.max()) if len(jump) else 0.0,
           "jump_max_step": int(jump.argmax()) + 1 if len(jump) else None,
           "jump_replan_max_rad": float(jump[at_replan].max()) if at_replan.any() else 0.0,
           "jump_replan_mean_rad": float(jump[at_replan].mean()) if at_replan.any() else 0.0,
           "jump_other_max_rad": float(jump[~at_replan].max()) if (~at_replan).any() else 0.0}
    if isinstance(pol, PostCloseLift):
        h = pol.handoff
        row.update(handoff_step=None if h is None else h["step"], handoff_gripper_pos=None if h is None else h["gripper_pos"],
                   handoff_ik_ok=None if h is None else h["ik_ok"])
        f = pol.failed_grip
        row.update(failed_grip_step=None if f is None else f["step"], failed_grip_pos=None if f is None else f["gripper_pos"])
    if masks.log:
        L = np.array(masks.log, float)
        for name, sel in (("pre", L[:, 0] == 0), ("post", L[:, 0] == 1)):
            if sel.any():
                row[f"iou_ov_{name}"] = float(L[sel, 1].mean())
                row[f"iou_wr_{name}"] = float(L[sel, 2].mean())
    return row, frames


def summarize(rows):
    ep = [r for r in rows if "skip" not in r]
    cats = {}
    for r in ep:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    cl = [r["close"] for r in ep if r["close"]]
    s = {"episodes": len(ep), "skipped": len(rows) - len(ep), "success": sum(r["ok"] for r in ep),
         "success_rate": sum(r["ok"] for r in ep) / max(len(ep), 1), "categories": cats,
         "close_step_mean": float(np.mean([c["step"] for c in cl])) if cl else None,
         "close_step_std": float(np.std([c["step"] for c in cl])) if cl else None,
         "close_dz_cm_mean": float(np.mean([c["dz_cm"] for c in cl])) if cl else None,
         "close_dxy_cm_mean": float(np.mean([c["dxy_cm"] for c in cl])) if cl else None,
         "close_yaw_err_deg_mean": float(np.mean([c["yaw_err_deg"] for c in cl])) if cl else None,
         "close_pan_err_deg_mean": float(np.mean([c["pan_err_deg"] for c in cl])) if cl else None,
         "never_closed": sum(r["close"] is None for r in ep),
         "jump_max_rad_mean": float(np.mean([r["jump_max_rad"] for r in ep])) if ep else None,
         "jump_replan_mean_rad": float(np.mean([r["jump_replan_mean_rad"] for r in ep])) if ep else None,
         "jump_replan_max_rad_mean": float(np.mean([r["jump_replan_max_rad"] for r in ep])) if ep else None,
         "jump_other_max_rad_mean": float(np.mean([r["jump_other_max_rad"] for r in ep])) if ep else None,
         "wall_s_per_ep": float(np.mean([r["wall_s"] for r in ep])) if ep else None}
    for k in ("iou_ov_pre", "iou_wr_pre", "iou_ov_post", "iou_wr_post"):
        v = [r[k] for r in ep if k in r]
        if v:
            s[k] = float(np.mean(v))
    if any("handoff_step" in r for r in ep):        # --post-close-lift (here, not in main: server/eval_par merges rows)
        s["handoffs"] = sum(r["handoff_step"] is not None for r in ep)
        s["handoffs_ok"] = sum(r["handoff_step"] is not None and r["ok"] for r in ep)
        s["failed_grip_exits"] = sum(r.get("failed_grip_step") is not None for r in ep)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/act/grasp"))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--masks", choices=["runtime", "gt"], default="runtime")
    ap.add_argument("--n-action-steps", type=int, default=None, help="default: the checkpoint's (plain LeRobot queue)")
    ap.add_argument("--replan-every", type=int, default=0, help="cross-fade: new chunk every K steps (0 = off)")
    ap.add_argument("--blend-steps", type=int, default=0, help="cross-fade: blend the first W actions")
    ap.add_argument("--xy-scale", type=float, default=1.0, help="scale the xy start offset range (OOD test)")
    ap.add_argument("--z-shift", type=float, default=0.0, help="add to the z start offset [m] (OOD test)")
    ap.add_argument("--timeout-s", type=float, default=8.0)
    ap.add_argument("--start", choices=["neutral", "hover"], default="neutral",
                    help="neutral: pre-grasp + small offset, neutral roll (v1/v2 demos; default). hover: the grasp_v3 / "
                         "mv-to-cube hand-off distribution (planning.mv.sample_mv_end_pose with the --hover-* ranges)")
    ap.add_argument("--hover-offset", type=float, default=0.20, help="hover: cube pixel offset +- frac (grasp_v3: 0.20)")
    ap.add_argument("--hover-height", type=float, nargs=2, default=(0.03, 0.11), help="hover: TCP above the cube top [m]")
    ap.add_argument("--hover-roll", type=float, default=25.0, help="hover: wrist roll = neutral +- deg")
    ap.add_argument("--hover-joint-noise", type=float, default=0.02, help="hover: N(0, s) joint noise [rad]")
    ap.add_argument("--hires", action="store_true", help="render 640x480 + resize as in training (else: render at the policy size)")
    ap.add_argument("--allow-train-seeds", action="store_true", help="diagnostic only: run on demo scene seeds")
    ap.add_argument("--videos", type=int, default=2, help="max success and max failure videos each")
    ap.add_argument("--out", default="stage1_grasp")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--post-close-lift", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
                    help="scripted lift after the grasp policy's close (main/policies.PostCloseLift). auto (default) = "
                         "on only for a close-only checkpoint (grasp_v4+), off for v1-v3; bare flag = on")
    args = ap.parse_args()
    if args.seed0 < 100000 and not args.allow_train_seeds:
        sys.exit("eval seeds must be >= 100000 (demos use < 100000)")

    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    pol = ACTPolicyRunner(args.ckpt, replan_every=args.replan_every or None,
                          blend_steps=args.blend_steps if args.replan_every else 0)
    if args.n_action_steps is None:
        args.n_action_steps = pol.policy.config.n_action_steps
    pcl = post_close_lift_mode(args.post_close_lift, args.ckpt)
    if pcl is not None:
        pol = PostCloseLift(pol, env, params=pcl)
    out = ROOT / "outputs" / "eval" / args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows, nvid = [], {"ok": 0, "fail": 0}
    import imageio.v2 as imageio
    with open(out / "rows.jsonl", "w") as fh:
        for seed in range(args.seed0, args.seed0 + args.episodes):
            want = min(nvid.values()) < args.videos
            row, frames = episode(env, finder, pol, seed, args, want)
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if "skip" in row:
                print(f"seed {seed}: skip ({row['skip']})", flush=True)
                continue
            kind = "ok" if row["ok"] else "fail"
            if frames and nvid[kind] < args.videos:
                imageio.mimsave(out / f"{kind}_seed{seed}.mp4", frames, fps=15, codec="libx264", quality=7,
                                macro_block_size=8, pixelformat="yuv420p")
                nvid[kind] += 1
            c = row["close"] or {}
            print(f"seed {seed}: {row['category']:40s} steps {row['steps']:3d} close@{c.get('step')} "
                  f"dz {c.get('dz_cm', float('nan')):+.2f} dxy {c.get('dxy_cm', float('nan')):.2f} "
                  f"yaw {c.get('yaw_err_deg', float('nan')):.1f} off {row['start_offset_cm']}", flush=True)
    s = summarize(rows)
    s.update(ckpt=args.ckpt, masks=args.masks, hires=args.hires, replan_every=args.replan_every,
             blend_steps=args.blend_steps, n_action_steps=args.n_action_steps, xy_scale=args.xy_scale,
             z_shift=args.z_shift, start=args.start, post_close_lift=None if pcl is None else pcl.__dict__,
             post_close_lift_flag=args.post_close_lift,
             hover_ranges=None if args.start != "hover" else {"offset": args.hover_offset, "height": args.hover_height,
                                                              "roll_deg": args.hover_roll, "joint_noise": args.hover_joint_noise},
             seeds=[args.seed0, args.seed0 + args.episodes - 1])
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
