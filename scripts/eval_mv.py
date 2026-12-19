"""Isolated mv-to-cube evaluation (random start -> the policy moves until the target is centered in the wrist camera).

    MUJOCO_GL=egl TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python scripts/eval_mv.py \
        --ckpt checkpoints/act/mv-to-cube --masks gt --seed0 100000 --episodes 200 --out mv_eval --tag v1_gt
    ... --oracle            (no checkpoint: the v2 feedback expert drives the arm; sanity check of the eval itself)

Setup per seed (identical for every checkpoint): env.reset(seed), target = record_demos.pick_target(rng(seed)),
start = record_demos.mv2_plan (the v2 recorder's sampler + rejection: 25 % near-target starts, the rest random in 90 %
of the joint ranges; contact / TCP-height / overview-occlusion checks; the expert must reach the end without contact).
The gripper stays at the pre-grasp opening (state input as in the demos).

Policy inputs: --masks gt       GT target masks in both cameras (= the demos)
               --masks runtime  overview: the step-1 HSV mask taken at the home pose (static, as run_pipeline before the
                                close); wrist: planning.mv.WristTargetMask (HSV blob nearest the projected perceived target)
Done (always the RUNTIME check, as deployed): wrist_done_runtime with the 0.15 window on DONE_FRAMES consecutive frames
AND max arm joint speed < 0.15 rad/s (gate dropped after 4 s; --no-speed-gate: off). Hard timeout --timeout-s = fail.
Success: done within --timeout-s, then the policy keeps running HOLD_FRAMES more frames and the runtime check still
passes on the last one (no overshoot), and the target cube has not moved (> 5 mm).
Per episode: time-to-done, end centroid offset (GT), end TCP height above the cube top, end roll vs neutral, whether the
end lies in grasp_v3's start support (|du|,|dv| <= 0.20, height 3..11 cm, |roll| <= 25 deg), per-frame agreement of the
runtime done vs the GT done (false done / missed done). Output: outputs/eval/<out>/<tag>/{rows.jsonl, summary.json,
ok_/fail_seed*.mp4}. Split runs: --seed0 / --episodes.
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
from perception import TargetFinder
from planning import motions as M
from planning import mv as MV
from sim import PickPlaceEnv, add_config_args, config_from_args

DONE_FRAMES = 3
HOLD_FRAMES = 5
SPEED_GATE = 0.15             # done trigger also needs max |arm joint speed| < this [rad/s] ...
SOFT_TIMEOUT_S = 4.0          # ... until this soft timeout (then the gate is dropped; logged as gate_dropped)
SETTLE_FRAMES = 5             # chain hand-off: hold the measured q this long after the trigger ...
SETTLE_WINDOW = 0.20          # ... then re-check the runtime done with this window (latch) before the hand-off
V3_SUPPORT = {"offset": 0.20, "height": (0.03, 0.11), "roll_deg": 25.0}     # grasp_v3 start ranges (worker2)
to3 = lambda x: np.repeat((x.astype(np.uint8) * 255)[..., None], 3, 2)


class OracleArm:
    """The v2 feedback expert as a 'policy' (needs GT end pose). act(obs) -> 6-vector."""
    needs_images = False
    image_hw = None
    replan_every = None

    def __init__(self, env):
        self.env = env

    def set_goal(self, q_goal, xyz):
        self.q_goal, self.xyz = q_goal, xyz

    def reset(self, ctx):
        pass

    def act(self, obs):
        a, _ = MV.mv_feedback_action(self.env, self.env.get_joint_positions(), self.q_goal, self.xyz)
        return np.append(a, self.env.grip_pregrasp)


def setup(env, finder, seed):
    """Scene, target and the v2 start for a seed. Returns (ctx, None) or (None, skip reason). Leaves the arm at the start."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    tgt = RD.pick_target(env, finder, rng)
    if tgt is None:
        return None, "no reachable target"
    color, xyz, gt = tgt
    cid = gt["id"]
    res = finder.find(env.render("overview"), color)          # step-1 HSV mask at the home pose (runtime source)
    px_home = int(env.cube_mask(cid, "overview", 320, 240).sum())
    endp = MV.mv_end_pose_fixed(env, xyz)
    if endp is None:
        return None, "no end pose"
    pl = RD.mv2_plan(env, seed, rng, cid, gt, xyz, np.asarray(endp["q"]), np.asarray(endp["tcp"]), px_home)
    if pl is None:
        return None, "no valid start pose"
    RD.teleport_arm(env, seed, pl["q_sample"])
    return {"seed": seed, "color": color, "xyz": xyz, "gt": gt, "cid": cid, "ov_mask_home": res["mask"],
            "endp": endp, "plan": pl}, None


class MvMasks:
    """Policy mask source + per-frame runtime/GT done (wrist image at the policy size)."""

    def __init__(self, env, ctx, size, mode):
        self.env, self.ctx, (self.w, self.h), self.mode = env, ctx, size, mode
        self.wm = MV.WristTargetMask(env, ctx["color"], ctx["xyz"], size)
        m = ctx["ov_mask_home"]
        if m is not None and m.shape != (self.h, self.w):
            import cv2
            m = cv2.resize(m.astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_NEAREST) > 0
        self.ov_rt = m if m is not None else np.zeros((self.h, self.w), bool)
        self.d_rt = self.d_gt = None
        self.last = None

    def update(self, rgb_ov, rgb_wr, T_wrist):
        e, cid = self.env, self.ctx["cid"]
        wr_rt = self.wm.mask(rgb_wr, T_wrist)
        wr_gt = e.cube_mask(cid, "wrist", self.w, self.h)
        self.wr_rt = wr_rt
        self.d_rt = MV.wrist_done(wr_rt, MV.DONE_WINDOW_RUNTIME)
        self.d_gt = MV.wrist_done(wr_gt, MV.DONE_WINDOW_RUNTIME)
        if self.mode == "gt":
            ov, wr = e.cube_mask(cid, "overview", self.w, self.h), wr_gt
        else:
            ov, wr = self.ov_rt, wr_rt
        self.last = (rgb_ov, rgb_wr, ov, wr)
        return ov, wr


def build_obs(env, pol, masks, size):
    w, h = size
    ov, wr = env.render("overview", w, h), env.render("wrist", w, h)
    mo, mw = masks.update(ov, wr, env.camera_extrinsics("wrist"))
    return {"observation.state": np.append(env.get_joint_positions(), env.get_gripper_state()["position"]).astype(np.float32),
            "observation.images.overview": ov, "observation.images.wrist": wr,
            "observation.images.overview_mask": to3(mo), "observation.images.wrist_mask": to3(mw)}


def end_metrics(env, ctx, d_gt):
    q = env.get_joint_positions()
    tcp = env.tcp_pose()[0]
    h = float(tcp[2] - (ctx["gt"]["pos"][2] + env.cfg.cubes.size / 2))
    q_n = M.neutral_q(env, tcp)
    roll = float(np.degrees(((env.kin.yaw(q) - env.kin.yaw(q_n)) + np.pi / 2) % np.pi - np.pi / 2))  # gripper symmetric
    du, dv = d_gt["du"], d_gt["dv"]
    inside = bool(du is not None and abs(du) <= V3_SUPPORT["offset"] and abs(dv) <= V3_SUPPORT["offset"]
                  and V3_SUPPORT["height"][0] <= h <= V3_SUPPORT["height"][1] and abs(roll) <= V3_SUPPORT["roll_deg"]
                  and not d_gt["clipped"])
    return {"end_du": du, "end_dv": dv, "end_height_cm": h * 100, "end_roll_deg": roll, "end_in_v3_support": inside,
            "end_tcp_to_goal_mm": float(np.linalg.norm(tcp - ctx["endp"]["tcp"]) * 1000)}


def run_mv(env, pol, ctx, masks_mode, size, timeout_s, want_video=False, hold_frames=HOLD_FRAMES,
           settle: bool = False, speed_gate: bool = True):
    """Run an mv policy from the current (start) state. Returns (row, frames). Used by eval_chain.py too.

    Trigger: runtime done (0.15 window) on DONE_FRAMES consecutive frames AND max |arm joint speed| < SPEED_GATE
    (the gate is dropped after SOFT_TIMEOUT_S; speed_gate=False: no gate). Hard timeout = timeout_s -> fail.
    settle=False (isolated eval): the policy keeps running hold_frames more frames; ok = still done (0.15) + target unmoved.
    settle=True (chain hand-off): flush the policy queue, hold the measured q for SETTLE_FRAMES, re-check the runtime done
    with the SETTLE_WINDOW (0.20); pass -> latched (ok = hand off), fail -> resume the policy (fresh queue)."""
    masks = MvMasks(env, ctx, size, masks_mode)
    if isinstance(pol, OracleArm):
        pol.set_goal(np.asarray(ctx["endp"]["q"]), ctx["xyz"])
    pol.reset({})
    cid, p_cube0 = ctx["cid"], env.cube_pose(ctx["cid"])["pos"].copy()
    frames, acts = [], []
    agree = {"both": 0, "neither": 0, "false_done": 0, "missed_done": 0}
    t0 = time.perf_counter()
    max_steps, soft = env.steps(timeout_s), env.steps(SOFT_TIMEOUT_S)
    phase, streak, k, done_t, latched, q_hold = "mv", 0, 0, None, False, None
    resettles, gate_dropped = 0, False
    t = 0
    for t in range(max_steps + SETTLE_FRAMES + hold_frames + 2):
        obs = build_obs(env, pol, masks, size)
        rt, gtd = masks.d_rt["done"], masks.d_gt["done"]
        agree["both" if rt and gtd else "neither" if not rt and not gtd else "false_done" if rt else "missed_done"] += 1
        if want_video and t % 2 == 0:
            ov, wr, mo, mw = masks.last
            frames.append(np.concatenate([np.concatenate([ov, wr], 1), np.concatenate([to3(mo), to3(mw)], 1)], 0))
        if phase == "mv":
            if t >= max_steps:
                break                                            # hard timeout
            slow = float(np.abs(env.get_joint_velocities()).max()) < SPEED_GATE
            gate = (not speed_gate) or slow or t >= soft
            streak = streak + 1 if rt and gate else 0
            if streak >= DONE_FRAMES:
                done_t, gate_dropped = t, bool(speed_gate and not slow)
                if settle:
                    phase, k, q_hold = "settle", 0, env.get_joint_positions()
                    pol.reset({})                                # flush the mv queue
                else:
                    phase, k = "hold", 0
        if phase == "settle":
            if k >= SETTLE_FRAMES:
                if MV.wrist_done(masks.wr_rt, SETTLE_WINDOW)["done"]:
                    latched = True
                    break
                phase, streak, done_t, resettles = "mv", 0, None, resettles + 1      # resume mv
                pol.reset({})
            else:
                k += 1
                a = np.append(q_hold, env.grip_pregrasp)
                acts.append(a)
                env.step(a)
                continue
        if phase == "hold":
            if k >= hold_frames:
                break
            k += 1
        a = np.asarray(pol.act(obs), float)
        acts.append(a)
        env.step(a)
    moved = float(np.linalg.norm(env.cube_pose(cid)["pos"] - p_cube0))
    if settle:
        reached = latched
        ok = bool(latched and moved < 0.005)
        cat = ("ok" if ok else "timeout (never done)" if done_t is None and not resettles
               else "timeout (settle re-check failed)" if not latched else "target moved")
    else:
        reached = bool(done_t is not None and masks.d_rt["done"])
        ok = bool(reached and moved < 0.005)
        cat = ("ok" if ok else "timeout (never done)" if done_t is None else "overshoot (not done after hold)"
               if not reached else "target moved")
    A = np.array(acts) if acts else np.zeros((0, 6))
    jump = np.abs(np.diff(A[:, :5], axis=0)).max(1) if len(A) > 1 else np.zeros(0)
    row = {"seed": ctx["seed"], "color": ctx["color"], "ok": ok, "category": cat, "steps": t + 1,
           "start_kind": "near" if ctx["plan"]["near"] else "random", "settle": settle, "speed_gate": speed_gate,
           "time_to_done_s": None if done_t is None else done_t / env.control_hz, "latched": latched,
           "reached": reached, "resettles": resettles, "gate_dropped": gate_dropped,
           "end_speed_rad_s": float(np.abs(env.get_joint_velocities()).max()),
           "expert_converge_s": (ctx["plan"]["conv"] - ctx["plan"]["n_pre"]) / env.control_hz,
           "target_moved_mm": moved * 1000, "done_agreement": agree,
           "end_gt_done": bool(masks.d_gt["done"]), "end_rt_done": bool(masks.d_rt["done"]),
           "jump_max_rad": float(jump.max()) if len(jump) else 0.0,
           "wall_s": time.perf_counter() - t0, **end_metrics(env, ctx, masks.d_gt)}
    return row, frames


def summarize(rows):
    ep = [r for r in rows if "skip" not in r]
    n = max(len(ep), 1)
    cats, ag = {}, {"both": 0, "neither": 0, "false_done": 0, "missed_done": 0}
    for r in ep:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
        for k in ag:
            ag[k] += r["done_agreement"][k]
    frames = max(sum(ag.values()), 1)
    td = [r["time_to_done_s"] for r in ep if r["time_to_done_s"] is not None]
    mean = lambda v: float(np.mean(v)) if len(v) else None
    s = {"episodes": len(ep), "skipped": len(rows) - len(ep), "success": sum(r["ok"] for r in ep),
         "success_rate": sum(r["ok"] for r in ep) / n, "categories": cats,
         "success_near": sum(r["ok"] for r in ep if r["start_kind"] == "near"),
         "episodes_near": sum(r["start_kind"] == "near" for r in ep),
         "time_to_done_s_mean": mean(td), "time_to_done_s_median": float(np.median(td)) if td else None,
         "expert_converge_s_mean": mean([r["expert_converge_s"] for r in ep]),
         "end_abs_du_mean": mean([abs(r["end_du"]) for r in ep if r["end_du"] is not None]),
         "end_abs_dv_mean": mean([abs(r["end_dv"]) for r in ep if r["end_dv"] is not None]),
         "end_height_cm_mean": mean([r["end_height_cm"] for r in ep]),
         "end_in_v3_support": sum(r["end_in_v3_support"] for r in ep),
         "end_in_v3_support_of_ok": sum(r["end_in_v3_support"] for r in ep if r["ok"]),
         "done_frames_agreement": ag, "false_done_rate_frames": ag["false_done"] / frames,
         "missed_done_rate_frames": ag["missed_done"] / frames,
         "end_rt_vs_gt_disagree": sum(r["end_rt_done"] != r["end_gt_done"] for r in ep),
         "jump_max_rad_mean": mean([r["jump_max_rad"] for r in ep]),
         "gate_dropped": sum(r["gate_dropped"] for r in ep), "resettles": sum(r["resettles"] for r in ep),
         "wall_s_per_ep": mean([r["wall_s"] for r in ep])}
    return s


def make_policy(args):
    if args.oracle:
        return None
    from policies import ACTPolicyRunner
    pol = ACTPolicyRunner(args.ckpt, replan_every=args.replan_every or None,
                          blend_steps=args.blend_steps if args.replan_every else 0)
    if args.n_action_steps is not None:
        pol.policy.config.n_action_steps = args.n_action_steps
    return pol


def add_policy_args(ap, prefix=""):
    ap.add_argument(f"--{prefix}n-action-steps", type=int, default=None, help="default: the checkpoint's")
    ap.add_argument(f"--{prefix}replan-every", type=int, default=0, help="cross-fade: new chunk every K steps (0 = off)")
    ap.add_argument(f"--{prefix}blend-steps", type=int, default=0, help="cross-fade: blend the first W actions")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/act/mv-to-cube"))
    ap.add_argument("--oracle", action="store_true", help="drive with the v2 feedback expert (no checkpoint)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--masks", choices=["runtime", "gt"], default="gt")
    add_policy_args(ap)
    ap.add_argument("--timeout-s", type=float, default=10.0)
    ap.add_argument("--no-speed-gate", action="store_true", help="done trigger without the joint-speed gate")
    ap.add_argument("--size", type=int, nargs=2, default=None, metavar=("W", "H"),
                    help="render size (default: the checkpoint's image size; oracle: 320 240)")
    ap.add_argument("--allow-train-seeds", action="store_true")
    ap.add_argument("--videos", type=int, default=2, help="max success and max failure videos each")
    ap.add_argument("--out", default="mv_eval")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.seed0 < 100000 and not args.allow_train_seeds:
        sys.exit("eval seeds must be >= 100000 (demos use < 100000)")
    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    pol = make_policy(args) or OracleArm(env)
    hw = getattr(pol, "image_hw", None)
    size = tuple(args.size) if args.size else ((hw[1], hw[0]) if hw else (320, 240))
    out = ROOT / "outputs" / "eval" / args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    rows, nvid = [], {"ok": 0, "fail": 0}
    with open(out / "rows.jsonl", "w") as fh:
        for seed in range(args.seed0, args.seed0 + args.episodes):
            ctx, skip = setup(env, finder, seed)
            if ctx is None:
                row, frames = {"seed": seed, "skip": skip}, None
            else:
                row, frames = run_mv(env, pol, ctx, args.masks, size, args.timeout_s, min(nvid.values()) < args.videos,
                                     speed_gate=not args.no_speed_gate)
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
            print(f"seed {seed}: {row['category']:32s} {row['start_kind']:6s} done@{row['time_to_done_s']} "
                  f"du {row['end_du']} dv {row['end_dv']} h {row['end_height_cm']:.1f}cm roll {row['end_roll_deg']:.1f} "
                  f"v3 {row['end_in_v3_support']} agree {row['done_agreement']}", flush=True)
    s = summarize(rows)
    s.update(ckpt=None if args.oracle else args.ckpt, oracle=args.oracle, masks=args.masks, size=list(size),
             n_action_steps=args.n_action_steps, replan_every=args.replan_every, blend_steps=args.blend_steps,
             timeout_s=args.timeout_s, done_frames=DONE_FRAMES, hold_frames=HOLD_FRAMES,
             speed_gate=None if args.no_speed_gate else SPEED_GATE, soft_timeout_s=SOFT_TIMEOUT_S,
             done_window=MV.DONE_WINDOW_RUNTIME, v3_support=V3_SUPPORT, seeds=[args.seed0, args.seed0 + args.episodes - 1])
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
