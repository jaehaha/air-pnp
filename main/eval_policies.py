"""Evaluate the grasp/place policies: full pipeline runs + isolated single-policy runs.

    .venv/bin/python main/eval_policies.py --policies scripted --episodes 20                       # baseline
    ~/miniconda3/envs/air-pnp-train/bin/python main/eval_policies.py --policies scripted act --episodes 50
    ~/miniconda3/envs/air-pnp-train/bin/python main/eval_policies.py --policies act --modes grasp \\
        --grasp-ckpt /path/to/pretrained_model --episodes 20                                     # one checkpoint

Modes (--modes, default all three):
  pipeline  main/run_pipeline.run_episode end to end (steps 0-6, grasp verification + retries). The color prompt is
            a color with a GT-reachable cube, so a "no target" failure is a perception failure.
  grasp     isolated ACT-grasp: start exactly in the demo start distribution (scripts/record_demos.py grasp_episode:
            perceived target, pre-grasp pose + offset xy +-2 cm / z +-1 cm, neutral wrist roll, arm teleported) and run
            only the grasp policy. Masks = GT target cube in both cameras, as in the demos.
            Success = lifted (GT) and env.grasp_check(), as in the demos.
  place     isolated ACT-place: demo setup (unrecorded scripted grasp, carry to the place pose over the perceived
            bowl center + xy offset +-3 cm) and run only the place policy. Masks = GT bowl (holes filled), as in
            the demos. Success = cube in the bowl. Also reported: cube_center_err_cm (final cube xy vs bowl center) and
            released_in_time (done condition met), because "in bowl" alone is easy: the bowl is 10.5 cm wide and
            the start offset <= 3 cm, so even an untrained policy that just opens succeeds.
The isolated modes separate policy quality from pipeline effects (perception, verification, mask source).

Seeds: --seed0 (default 100000) upward. Demo recordings use seeds < 100000 (worker); the script also reads every
data/*/meta/air_pnp_episodes.jsonl and refuses overlapping seeds.

Output (--out, default outputs/eval/<timestamp>): summary.json (per mode x policy: success rate, failure categories,
retries, time per episode, per-phase durations, per-episode rows), failure videos fail_<mode>_<policy>_seed<S>.mp4.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "main"))

import numpy as np

import run_pipeline as rp
from perception import TargetFinder
from perception.segment import _fill_holes
from planning import motions as M
from policies import CheckpointMissing, add_runner_args, make_policies, runner_opts
from sim import PickPlaceEnv, add_config_args, config_from_args
from verify import make_verifier

# the demo setup is reused from the recorder itself, so the start distribution is identical
_spec = importlib.util.spec_from_file_location("_record_demos", ROOT / "scripts" / "record_demos.py")
RD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RD)

FAIL_CATEGORY = {0: "no target", 1: "no target", 2: "approach (IK)", 3: "grasp", "verify": "grasp verify",
                 4: "bowl not found", 5: "approach bowl (IK)", 6: "place"}


# ====================================================================== helpers
class GTMasks:
    """Mask source of the demos: GT segmentation of the target in both cameras (policy image size)."""

    def __init__(self, env, kind: str, cube_id=None, size=None):
        self.env, self.kind, self.cube_id = env, kind, cube_id
        self.w, self.h = size or (env.cfg.render.width, env.cfg.render.height)

    def update(self, rgb_overview, rgb_wrist, T_wrist):
        e, w, h = self.env, self.w, self.h
        if self.kind == "cube":
            return e.cube_mask(self.cube_id, "overview", w, h), e.cube_mask(self.cube_id, "wrist", w, h)
        return _fill_holes(e.bowl_mask("overview", w, h)), _fill_holes(e.bowl_mask("wrist", w, h))


def demo_seeds() -> dict:
    out = {}
    for f in sorted((ROOT / "data").glob("*/meta/air_pnp_episodes.jsonl")):
        out[str(f.parent.parent.relative_to(ROOT))] = {json.loads(l)["seed"] for l in f.read_text().splitlines() if l}
    return out


def lifted(env, cid) -> bool:
    return bool(env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.03)


def save_video(frames, path, env, every):
    import imageio.v2 as imageio
    imageio.mimsave(path, frames, fps=round(1 / (env.control_dt * every)), quality=7, macro_block_size=8)


# ====================================================================== modes
def eval_pipeline(env, finder, gp, pp, verifier, seed, rec) -> dict:
    env.reset(seed=seed)
    colors = sorted({c["color"] for c in env.cube_poses() if env.cube_reachable(c["id"])})   # GT: prompt choice only
    if not colors:
        return {"seed": seed, "skip": "no GT-reachable cube in the scene"}
    color = colors[np.random.default_rng(seed).integers(len(colors))]
    t0 = time.perf_counter()
    log = rp.run_episode(env, finder, gp, pp, verifier, color, seed, rec, verbose=False)
    fs = log["failed_step"]
    cat = "ok" if log["ok"] else (FAIL_CATEGORY.get(fs, str(fs)) if fs is not None else "place (cube not in bowl)")
    return {"seed": seed, "color": color, "ok": bool(log["ok"]), "category": cat, "reason": log["reason"],
            "retries": max(len(log["attempts"]) - 1, 0), "attempts": len(log["attempts"]),
            "verify_vs_gt": [a.get("held") == a.get("held_gt") for a in log["attempts"]],
            "wall_s": time.perf_counter() - t0, "sim_s": float(sum(log.get("phase_sim_s", {}).values())),
            "phase_sim_s": log.get("phase_sim_s", {}), "phase_wall_s": log.get("phase_wall_s", {})}


def eval_grasp(env, finder, gp, seed, rec, timeout_s) -> dict:
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    tgt = RD.pick_target(env, finder, rng)
    if tgt is None:
        return {"seed": seed, "skip": "no reachable target"}
    color, xyz, gt = tgt
    P = rp.P
    off = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(-0.01, 0.01)])
    p_start = M.pregrasp_pos(env, xyz[:2], P) + off
    q_n = M.neutral_q(env, p_start)                 # = record_demos (v2): IK seeded at roll 0, no roll ~ pi starts
    r = env.ik(p_start, yaw=env.kin.yaw(q_n), q_init=q_n)
    if not r.success:
        return {"seed": seed, "skip": "no IK for the offset start pose"}
    RD.teleport_arm(env, seed, r.q)
    cid = gt["id"]
    masks = GTMasks(env, "cube", cid, rp._size(gp))
    gp.reset({"env": env, "target_xyz": xyz, "yaw": float(gt["yaw"]), "phase": "grasp", "params": P})
    z_lifted = M.grasp_pos(env, xyz[:2], P)[2] + 0.8 * P.lift_height

    def done(cmd):          # same done condition as the pipeline's step 3
        return env.tcp_pose()[0][2] > z_lifted and cmd > 0.9 and abs(env.get_gripper_state()["velocity"]) < 0.05

    t0, s0 = time.perf_counter(), env.time
    out = rp.run_policy(env, gp, masks, done, env.steps(timeout_s), rec)
    ok = bool(out["done"] and lifted(env, cid) and env.grasp_check())
    cat = "ok" if ok else ("timeout" if not out["done"] else "not lifted" if not lifted(env, cid) else "grasp_check failed")
    return {"seed": seed, "color": color, "ok": ok, "category": cat, "start_offset": off.round(4).tolist(),
            "steps": out["steps"], "sim_s": env.time - s0, "wall_s": time.perf_counter() - t0,
            "lifted_gt": lifted(env, cid), "grasp_check": env.grasp_check(),
            "post_close_lift": getattr(gp, "handoff", None), "failed_grip": getattr(gp, "failed_grip", None)}


def eval_place(env, finder, pp, seed, rec, timeout_s) -> dict:
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    tgt = RD.pick_target(env, finder, rng)
    if tgt is None:
        return {"seed": seed, "skip": "no reachable target"}
    color, xyz, gt = tgt
    cid, P = gt["id"], rp.P
    bres = finder.find_bowl(env.render("overview"))
    if bres["center"] is None:
        return {"seed": seed, "skip": "bowl not found"}
    bowl_c = bres["center"]
    # unrecorded demo setup: approach, grasp, carry to the place pose + offset (as record_demos.place_episode)
    s1 = M.approach(env, env.get_joint_positions(), xyz[:2], gt["yaw"], P)
    M.run_segment(env, s1)
    M.run_segment(env, M.grasp(env, s1.q_end, xyz[:2], gt["yaw"], P))
    if not lifted(env, cid):
        return {"seed": seed, "skip": "setup grasp failed"}
    off = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.0])
    s3 = M.move_above_bowl(env, env.get_joint_positions(), bowl_c[:2], gt["yaw"], P,
                           p_target=env.bowl_place_pos(bowl_c[:2]) + off)
    M.run_segment(env, s3)
    if not s3.ik_ok or not lifted(env, cid):
        return {"seed": seed, "skip": "setup carry failed"}
    masks = GTMasks(env, "bowl", size=rp._size(pp))
    pp.reset({"env": env, "target_xyz": bowl_c, "yaw": float(gt["yaw"]), "phase": "place", "params": P})
    need = env.steps(env.cfg.pipeline.place_settle_s)
    open_for = {"n": 0}

    def done(cmd):          # same done condition as the pipeline's step 6
        is_open = cmd < 0.1 and env.get_gripper_state()["closure"] < 0.5
        open_for["n"] = open_for["n"] + 1 if is_open else 0
        return open_for["n"] >= need

    t0, s0 = time.perf_counter(), env.time
    out = rp.run_policy(env, pp, masks, done, env.steps(timeout_s), rec)
    ok = bool(env.cube_in_bowl(cid))
    # "in bowl" alone is easy (the bowl is 10.5 cm wide, the start offset <= 3 cm: opening anywhere drops the cube
    # in), so also report how centered the cube ends up and whether the policy itself released (done in time)
    center_err = float(np.linalg.norm(env.cube_pose(cid)["pos"][:2] - env.bowl_xy) * 100)       # GT, scoring
    return {"seed": seed, "color": color, "ok": ok, "category": "ok" if ok else ("timeout" if not out["done"] else "cube not in bowl"),
            "done": bool(out["done"]), "cube_center_err_cm": center_err,
            "start_offset": off.round(4).tolist(), "steps": out["steps"], "sim_s": env.time - s0,
            "wall_s": time.perf_counter() - t0, "bowl_xy_err_cm": float(np.linalg.norm(bowl_c[:2] - env.bowl_xy) * 100)}


# ====================================================================== summary
def summarize(rows: list[dict]) -> dict:
    run = [r for r in rows if "skip" not in r]
    skips = {}
    for r in rows:
        if "skip" in r:
            skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    if not run:
        return {"n": 0, "skipped": skips}
    cats = {}
    for r in run:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    st = lambda k: {"mean": round(float(np.mean([r[k] for r in run])), 3),
                    "median": round(float(np.median([r[k] for r in run])), 3),
                    "max": round(float(np.max([r[k] for r in run])), 3)}
    s = {"n": len(run), "success": sum(r["ok"] for r in run), "success_rate": round(sum(r["ok"] for r in run) / len(run), 4),
         "categories": cats, "skipped": skips, "wall_s": st("wall_s"), "sim_s": st("sim_s")}
    if "retries" in run[0]:
        s["retries_total"] = sum(r["retries"] for r in run)
        s["episodes_with_retry"] = sum(r["retries"] > 0 for r in run)
        v = [x for r in run for x in r["verify_vs_gt"]]
        s["verify_decision_eq_gt"] = f"{sum(v)}/{len(v)}"
        phases = sorted({k for r in run for k in r["phase_sim_s"]})
        s["phase_sim_s_mean"] = {k: round(float(np.mean([r["phase_sim_s"].get(k, 0.0) for r in run])), 3) for k in phases}
        s["phase_wall_s_mean"] = {k: round(float(np.mean([r["phase_wall_s"].get(k, 0.0) for r in run])), 3) for k in phases}
    if "steps" in run[0]:
        s["steps"] = st("steps")
    if "cube_center_err_cm" in run[0]:
        s["cube_center_err_cm"] = st("cube_center_err_cm")
        s["released_in_time"] = sum(r["done"] for r in run)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--policies", nargs="+", choices=["scripted", "act"], default=["scripted"])
    ap.add_argument("--modes", nargs="+", choices=["pipeline", "grasp", "place"], default=["pipeline", "grasp", "place"])
    ap.add_argument("--episodes", type=int, default=20, help="per mode x policy (the same seeds for every policy)")
    ap.add_argument("--seed0", type=int, default=100000, help="first eval seed (demo recordings use < 100000)")
    ap.add_argument("--grasp-ckpt", help="ACT-grasp checkpoint dir (default checkpoints/act/grasp_v3)")
    ap.add_argument("--place-ckpt", help="ACT-place checkpoint dir (default checkpoints/act/place_v2)")
    add_runner_args(ap)
    ap.add_argument("--isolated-timeout-s", type=float, default=6.0, help="= the demo recorder's episode timeout")
    ap.add_argument("--videos", type=int, default=3, help="max failure videos per mode x policy")
    ap.add_argument("--out", help="output dir (default outputs/eval/<timestamp>)")
    args = ap.parse_args()

    seeds = list(range(args.seed0, args.seed0 + args.episodes))
    clash = {k: sorted(set(seeds) & v)[:5] for k, v in demo_seeds().items() if set(seeds) & v}
    if clash:
        sys.exit(f"eval seeds overlap demo seeds: {clash}. Use a --seed0 outside the recordings.")

    out = Path(args.out or ROOT / "outputs" / "eval" / time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    verifier = make_verifier(cfg.pipeline.verify)
    summary = {"seeds": [seeds[0], seeds[-1]], "config": args.config, "set": args.set, "modes": args.modes,
               "policies": args.policies, "grasp_ckpt": args.grasp_ckpt, "place_ckpt": args.place_ckpt,
               "act_runner": runner_opts(args), "grasp_post_close_lift": args.grasp_post_close_lift,  # auto|on|off
               "control_hz": env.control_hz, "results": {}}
    for pol in args.policies:
        try:
            gp, pp = make_policies(pol, args.grasp_ckpt, args.place_ckpt, runner=runner_opts(args),
                                   post_close_lift=args.grasp_post_close_lift)
        except CheckpointMissing as e:
            sys.exit(f"[{pol}] {e}")
        for mode in args.modes:
            rows, n_vid = [], 0
            t0 = time.perf_counter()
            for seed in seeds:
                rec = rp.Recorder(env, enabled=args.videos > n_vid)
                if mode == "pipeline":
                    r = eval_pipeline(env, finder, gp, pp, verifier, seed, rec)
                elif mode == "grasp":
                    r = eval_grasp(env, finder, gp, seed, rec, args.isolated_timeout_s)
                else:
                    r = eval_place(env, finder, pp, seed, rec, args.isolated_timeout_s)
                if "skip" not in r and not r["ok"] and rec.frames and n_vid < args.videos:
                    p = out / f"fail_{mode}_{pol}_seed{seed}.mp4"
                    save_video(rec.frames, p, env, rec.every)
                    r["video"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
                    n_vid += 1
                rows.append(r)
                tag = "skip: " + r["skip"] if "skip" in r else ("ok" if r["ok"] else r["category"])
                print(f"[{pol:8s} {mode:8s}] seed {seed}: {tag}", flush=True)
            s = summarize(rows)
            s["eval_wall_s"] = round(time.perf_counter() - t0, 1)
            summary["results"][f"{mode}/{pol}"] = {"summary": s, "episodes": rows}
            (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    print(f"\n{'mode/policy':20s} {'n':>4s} {'success':>9s}  {'wall s/ep':>9s}  failures")
    for k, v in summary["results"].items():
        s = v["summary"]
        if not s["n"]:
            print(f"{k:20s} {0:4d}  (all skipped: {s['skipped']})")
            continue
        fails = {c: n for c, n in s["categories"].items() if c != "ok"}
        extra = f"  retries {s['retries_total']} verify=GT {s['verify_decision_eq_gt']}" if "retries_total" in s else ""
        print(f"{k:20s} {s['n']:4d} {s['success_rate']:9.1%}  {s['wall_s']['mean']:9.2f}  {fails or '-'}{extra}"
              + (f"  skipped {s['skipped']}" if s["skipped"] else ""))
    print(f"\nsummary: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
