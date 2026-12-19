"""Chain evaluation: mv-to-cube (ACT or the oracle feedback arm) -> on the runtime wrist done -> ACT grasp.

    MUJOCO_GL=egl TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python scripts/eval_chain.py \
        --mv-ckpt checkpoints/act/mv-to-cube --grasp-ckpt checkpoints/act/grasp_v3 --masks gt \
        --seed0 100000 --episodes 200 --out chain_eval --tag mv1_g3_gt
    --mv-oracle   the v2 feedback expert to the IK end pose (target centered in the wrist cam) instead of an mv checkpoint

Setup = scripts/eval_mv.py (the same seeds -> the same scenes, targets and random/near-target starts).
mv phase (default, settle on): trigger = runtime done (0.15 window) on 3 consecutive frames AND max arm joint speed
< 0.15 rad/s (speed gate dropped after a 4 s soft timeout); then flush the mv queue, hold the measured q for 5 frames,
re-check the runtime done with a 0.20 window -> latch and hand off (fail -> resume mv). Hard timeout --mv-timeout-s
(10 s) = fail "mv timeout". --no-settle: hand off right on the 3-frame trigger (no speed gate / settle).
The grasp policy starts with a fresh ACT queue.
grasp phase: as scripts/eval_act_grasp.py (success = pipeline step-3 done condition within --grasp-timeout-s, then GT
lifted + env.grasp_check()). --masks runtime: grasp gets main/masks.MaskTracker (step-1 HSV overview mask, wrist GT stub
before the close, FK projection + wrist HSV tracker after), mv gets the eval_mv runtime masks.
Categories: mv timeout / mv moved the target / grasp: never closed / closed, not lifted / lifted, done not met /
grasp_check failed / ok. Output: outputs/eval/<out>/<tag>/{rows.jsonl, summary.json, videos}.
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

import eval_mv as EM
import run_pipeline as rp
from masks import MaskTracker
from perception import TargetFinder
from planning import motions as M
from sim import PickPlaceEnv, add_config_args, config_from_args


class GTMasks:
    def __init__(self, env, cid, size):
        self.env, self.cid, (self.w, self.h) = env, cid, size
        self.last = None

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        e = self.env
        ov, wr = e.cube_mask(self.cid, "overview", self.w, self.h), e.cube_mask(self.cid, "wrist", self.w, self.h)
        self.last = (rgb_overview, rgb_wrist, ov, wr)
        return ov, wr


class Keep:
    """Keeps the last images/masks of a mask source (videos)."""

    def __init__(self, inner):
        self.inner, self.last = inner, None

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        ov, wr = self.inner.update(rgb_overview, rgb_wrist, T_wrist)
        self.last = (rgb_overview, rgb_wrist, ov, wr)
        return ov, wr


def run_grasp(env, pol, ctx, masks_mode, size, timeout_s, frames=None):
    gt, cid, xyz, color = ctx["gt"], ctx["cid"], ctx["xyz"], ctx["color"]
    P = rp.P
    if masks_mode == "runtime":
        inner = MaskTracker(env, size)
        inner.set_cube(ctx["ov_mask_home"], xyz, float(gt["yaw"]), cid, color)
        masks = Keep(inner)
    else:
        inner, masks = None, GTMasks(env, cid, size)
    pol.reset({})
    z_lifted = M.grasp_pos(env, xyz[:2], P)[2] + 0.8 * P.lift_height
    p_cube = gt["pos"]
    close, streak, done, t = None, 0, False, 0
    for t in range(env.steps(timeout_s)):
        a = np.asarray(pol.act(rp.build_obs(env, pol, masks)), float)
        env.step(a)
        cmd = env.gripper_joint_to_cmd(a[5])
        if cmd > 0.9 and inner is not None:
            inner.on_close()
        if close is None and cmd > 0.75:
            tcp = env.tcp_pose()[0]
            close = {"step": t, "dz_cm": float((tcp[2] - (p_cube[2] + P.grasp_dz)) * 100),
                     "dxy_cm": float(np.linalg.norm(tcp[:2] - p_cube[:2]) * 100)}
        if frames is not None and t % 2 == 0:
            ov, wr, mo, mw = masks.last
            frames.append(np.concatenate([np.concatenate([ov, wr], 1), np.concatenate([EM.to3(mo), EM.to3(mw)], 1)], 0))
        ok_now = env.tcp_pose()[0][2] > z_lifted and cmd > 0.9 and abs(env.get_gripper_state()["velocity"]) < 0.05
        streak = streak + 1 if ok_now else 0
        if streak >= env.steps(env.cfg.pipeline.done_hold_s):
            done = True
            break
        if getattr(pol, "exit", None) and pol.finished:     # PostCloseLift failed-grip exit -> main re-runs mv
            break
    lifted = bool(env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.03)
    check = bool(env.grasp_check())
    ok = bool(done and lifted and check)
    cat = ("ok" if ok else "grasp: failed grip exit" if getattr(pol, "exit", None) == "failed_grip"
           else "grasp: never closed" if close is None else "grasp: closed, not lifted" if not lifted
           else "grasp: lifted, done not met" if not done else "grasp: grasp_check failed")
    row = {"grasp_ok": ok, "grasp_category": cat, "grasp_steps": t + 1, "grasp_close": close, "grasp_done": done,
           "lifted_gt": lifted, "grasp_check": check}
    if hasattr(pol, "handoff"):                # PostCloseLift (--post-close-lift)
        h = pol.handoff
        row.update(handoff_step=None if h is None else h["step"], handoff_gripper_pos=None if h is None else h["gripper_pos"],
                   handoff_ik_ok=None if h is None else h["ik_ok"], failed_grip=pol.failed_grip)
    return row


def summarize(rows):
    ep = [r for r in rows if "skip" not in r]
    n = max(len(ep), 1)
    cats = {}
    for r in ep:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    mv_ok = [r for r in ep if r["mv_done"]]
    mean = lambda v: float(np.mean(v)) if len(v) else None
    return {"episodes": len(ep), "skipped": len(rows) - len(ep), "success": sum(r["ok"] for r in ep),
            "success_rate": sum(r["ok"] for r in ep) / n, "categories": cats,
            "mv_done": len(mv_ok), "mv_gate_dropped": sum(r["mv"]["gate_dropped"] for r in ep),
            "mv_resettles": sum(r["mv"]["resettles"] for r in ep), "grasp_success_given_mv_done": sum(r["ok"] for r in mv_ok) / max(len(mv_ok), 1),
            "success_near": sum(r["ok"] for r in ep if r["start_kind"] == "near"),
            "episodes_near": sum(r["start_kind"] == "near" for r in ep),
            "mv_time_to_done_s_mean": mean([r["mv"]["time_to_done_s"] for r in mv_ok]),
            "handoff_in_v3_support": sum(r["mv"]["end_in_v3_support"] for r in mv_ok),
            "success_given_handoff_in_support": sum(r["ok"] for r in mv_ok if r["mv"]["end_in_v3_support"]) /
            max(sum(r["mv"]["end_in_v3_support"] for r in mv_ok), 1),
            "total_s_mean": mean([r["total_s"] for r in ep if r["ok"]]),
            "wall_s_per_ep": mean([r["wall_s"] for r in ep]),
            "failed_grip_exits": sum(len(r.get("regrasps", [])) for r in ep),
            "episodes_with_regrasp": sum(bool(r.get("regrasps")) for r in ep),
            "ok_after_regrasp": sum(bool(r.get("regrasps")) and r["ok"] for r in ep),
            **({"handoffs": sum(r.get("handoff_step") is not None for r in ep),
                "handoffs_ok": sum(r.get("handoff_step") is not None and r["ok"] for r in ep)}
               if any("handoff_step" in r for r in ep) else {})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--mv-ckpt", default=str(ROOT / "checkpoints/act/mv-to-cube"))
    ap.add_argument("--mv-oracle", action="store_true", help="mv phase = the v2 feedback expert (IK end pose)")
    ap.add_argument("--grasp-ckpt", default=str(ROOT / "checkpoints/act/grasp_v3"))
    EM.add_policy_args(ap, "mv-")
    EM.add_policy_args(ap, "grasp-")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--masks", choices=["runtime", "gt"], default="gt")
    ap.add_argument("--mv-timeout-s", type=float, default=10.0, help="hard timeout of the mv phase (fail)")
    ap.add_argument("--no-settle", action="store_true",
                    help="old hand-off: on 3 runtime-done frames, no speed gate, no settle/latch")
    ap.add_argument("--grasp-timeout-s", type=float, default=8.0)
    ap.add_argument("--max-regrasps", type=int, default=2,
                    help="after a PostCloseLift failed-grip exit: re-run mv-to-cube + grasp up to N times")
    ap.add_argument("--allow-train-seeds", action="store_true")
    ap.add_argument("--videos", type=int, default=2)
    ap.add_argument("--out", default="chain_eval")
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
    from policies import ACTPolicyRunner

    def runner(ckpt, pre):
        g = lambda k: getattr(args, f"{pre}_{k}")
        pol = ACTPolicyRunner(ckpt, replan_every=g("replan_every") or None,
                              blend_steps=g("blend_steps") if g("replan_every") else 0)
        if g("n_action_steps") is not None:
            pol.policy.config.n_action_steps = g("n_action_steps")
        return pol

    gpol = runner(args.grasp_ckpt, "grasp")
    from policies import PostCloseLift, post_close_lift_mode
    pcl = post_close_lift_mode(args.post_close_lift, args.grasp_ckpt)
    if pcl is not None:
        gpol = PostCloseLift(gpol, env, params=pcl)
    mpol = EM.OracleArm(env) if args.mv_oracle else runner(args.mv_ckpt, "mv")
    size_of = lambda p: (p.image_hw[1], p.image_hw[0]) if getattr(p, "image_hw", None) else None
    g_size = size_of(gpol)
    m_size = size_of(mpol) or g_size
    out = ROOT / "outputs" / "eval" / args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    rows, nvid = [], {"ok": 0, "fail": 0}
    with open(out / "rows.jsonl", "w") as fh:
        for seed in range(args.seed0, args.seed0 + args.episodes):
            ctx, skip = EM.setup(env, finder, seed)
            if ctx is None:
                row = {"seed": seed, "skip": skip}
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                print(f"seed {seed}: skip ({skip})", flush=True)
                continue
            want = min(nvid.values()) < args.videos
            t0 = time.perf_counter()
            mv, frames = EM.run_mv(env, mpol, ctx, args.masks, m_size, args.mv_timeout_s, want, hold_frames=0,
                                   settle=not args.no_settle, speed_gate=not args.no_settle)
            mv_done = mv["latched"] if not args.no_settle else mv["time_to_done_s"] is not None
            row = {"seed": seed, "color": ctx["color"], "start_kind": mv["start_kind"], "mv_done": mv_done, "mv": mv}
            if not mv_done:
                row.update(ok=False, category="mv timeout")
            elif mv["target_moved_mm"] >= 5:
                row.update(ok=False, category="mv moved the target")
            else:
                g = run_grasp(env, gpol, ctx, args.masks, g_size, args.grasp_timeout_s, frames if want else None)
                regrasps, extra_steps = [], 0
                while g.get("failed_grip") is not None and len(regrasps) < args.max_regrasps:
                    m2, _ = EM.run_mv(env, mpol, ctx, args.masks, m_size, args.mv_timeout_s, False, hold_frames=0,
                                      settle=not args.no_settle, speed_gate=not args.no_settle)
                    d2 = m2["latched"] if not args.no_settle else m2["time_to_done_s"] is not None
                    regrasps.append({"failed_grip": g["failed_grip"], "grasp_steps": g["grasp_steps"],
                                     "mv_done": bool(d2), "mv_steps": m2["steps"]})
                    extra_steps += g["grasp_steps"] + m2["steps"]
                    if not d2:
                        g = dict(g, grasp_ok=False, grasp_category="regrasp: mv timeout")
                        break
                    g = run_grasp(env, gpol, ctx, args.masks, g_size, args.grasp_timeout_s, frames if want else None)
                row.update(g, ok=g["grasp_ok"], category=g["grasp_category"], regrasps=regrasps,
                           regrasp_steps=extra_steps)
            row["total_s"] = (mv["steps"] + row.get("grasp_steps", 0) + row.get("regrasp_steps", 0)) / env.control_hz
            row["wall_s"] = time.perf_counter() - t0
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            kind = "ok" if row["ok"] else "fail"
            if want and frames and nvid[kind] < args.videos:
                imageio.mimsave(out / f"{kind}_seed{seed}.mp4", frames, fps=15, codec="libx264", quality=7,
                                macro_block_size=8, pixelformat="yuv420p")
                nvid[kind] += 1
            print(f"seed {seed}: {row['category']:30s} {row['start_kind']:6s} mv done@{mv['time_to_done_s']} "
                  f"hand-off du {mv['end_du']} dv {mv['end_dv']} h {mv['end_height_cm']:.1f}cm "
                  f"v3 {mv['end_in_v3_support']}", flush=True)
    s = summarize(rows)
    s.update(mv_ckpt=None if args.mv_oracle else args.mv_ckpt, mv_oracle=args.mv_oracle, grasp_ckpt=args.grasp_ckpt,
             masks=args.masks, settle=not args.no_settle, post_close_lift=None if pcl is None else pcl.__dict__,
             post_close_lift_flag=args.post_close_lift, seeds=[args.seed0, args.seed0 + args.episodes - 1],
             mv_runner={k: getattr(args, f"mv_{k}") for k in ("n_action_steps", "replan_every", "blend_steps")},
             grasp_runner={k: getattr(args, f"grasp_{k}") for k in ("n_action_steps", "replan_every", "blend_steps")})
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
