"""Thin eval wrapper around the real entry point main/run_pipeline.py: a seed range, one JSON row per seed, failure
videos. main/ behavior is unchanged: the episode is run_pipeline.run_episode with run_pipeline's own policy builders
(make_policies / make_mv_policies), its --prompt reachable color draw (copied verbatim from run_pipeline.main) and its
config defaults (retries, regrasps, fallbacks, timeouts). Masks are runtime only (run_pipeline has no GT-mask mode).

    PY=~/miniconda3/envs/air-pnp-train/bin/python
    $PY scripts/eval_pipeline_main.py --seed0 130000 --episodes 5 --out pipeline_main --tag dev
    (server, parallel: server/eval.sh -p 12 --wait -- scripts/eval_pipeline_main.py --seed0 130000 --episodes 1000 ...)

Checkpoints: --ckpt-root (default checkpoints/act); each policy dir is <root>/<name>/best when that exists (server
runs: the top-level dir there is the LAST step), else <root>/<name> (local: the top level IS the installed best).
Row (GT used only for scoring/analysis): run_pipeline's log (ok, failed_step, reason, attempts, mtb, bowl_where,
phase_sim_s) + fail_type, first_attempt_ok, target cube (perceived step-1 xyz -> nearest GT cube of the color),
its distance from the robot base, final cube-to-bowl-center error, sim time. Videos: overview | wrist of failures,
at most --videos-per-type per failure type per process.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "main"):
    sys.path.insert(0, str(p))

import numpy as np

import run_pipeline as rp
from perception import TargetFinder
from policies import add_runner_args, make_mv_policies, make_policies, runner_opts
from sim import PickPlaceEnv, add_config_args, config_from_args
from verify import make_verifier

FINAL_SEEDS = (110000, 110500)
J = lambda o: o.item() if hasattr(o, "item") else o.tolist() if hasattr(o, "tolist") else str(o)


def ckpt(root, name):
    d = Path(root) / name
    return d / "best" if (d / "best").is_dir() else d


def fail_type(log):
    if log["ok"]:
        return "ok"
    s, r = log["failed_step"], log["reason"]
    if s is None:
        return "end: cube not in the bowl"
    r = r.split(" (")[0]
    for k in ("IK failed", "not finished within", "cube not held after", "no reachable", "not detected", "none"):
        if k in r:
            r = r[:r.index(k) + len(k)]
            break
    return f"{s}: {r}"


def target_gt(env, finder, color):
    """Step-1 perception at home -> the GT cube of that colour nearest the perceived xyz (scoring only)."""
    res = finder.find(env.render("overview"), color)
    if res["xyz"] is None:
        return None, None
    cands = [c for c in env.cube_poses() if c.get("color") == color] or env.cube_poses()
    c = min(cands, key=lambda c: np.linalg.norm(c["pos"][:2] - res["xyz"][:2]))
    return c["id"], res["xyz"]


def summarize(rows):
    ep = [r for r in rows if "skip" not in r]
    n = max(len(ep), 1)
    k = sum(r["ok"] for r in ep)
    types, skips = {}, {}
    for r in ep:
        types[r["fail_type"]] = types.get(r["fail_type"], 0) + 1
    for r in rows:
        if "skip" in r:
            skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"episodes": len(ep), "skipped": len(rows) - len(ep), "skip_reasons": skips, "success": k,
            "success_rate": k / n, "ci95": [float(c - h), float(c + h)],
            "first_attempt_success": sum(r["first_attempt_ok"] for r in ep),
            "fail_types": types,
            "median_center_err_cm_ok": float(np.median([r["center_err_cm"] for r in ep if r["ok"]])) if k else None,
            "median_sim_s": float(np.median([r["sim_s"] for r in ep])) if ep else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    add_runner_args(ap)
    ap.add_argument("--seed0", type=int, default=130000)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--ckpt-root", default=str(ROOT / "checkpoints" / "act"))
    ap.add_argument("--videos-per-type", type=int, default=3)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seed-list", help="JSON list of seeds (re-render runs): --seed0/--episodes then index this list")
    ap.add_argument("--video-all", action="store_true",
                    help="save every episode's full-sequence video as <seed>_<color>_<outcome>.mp4 (row: rerun=true)")
    ap.add_argument("--out", default="pipeline_main")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.seed_list:
        seeds = json.loads(Path(args.seed_list).read_text())[args.seed0:args.seed0 + args.episodes]
    else:
        seeds = list(range(args.seed0, args.seed0 + args.episodes))
    if any(FINAL_SEEDS[0] <= s < FINAL_SEEDS[1] for s in seeds) and not args.final:
        sys.exit(f"seeds overlap the reserved final block {FINAL_SEEDS}")
    R = args.ckpt_root
    ck = {"grasp": ckpt(R, "grasp_v3"), "place": ckpt(R, "place_v2"), "mv": ckpt(R, "mv-to-cube_v2"),
          "mtb": ckpt(R, "mv-to-bowl")}
    # = run_pipeline.main with --policy-mode act (mv-mode default learned), checkpoints given explicitly
    grasp_pol, place_pol = make_policies("act", grasp_ckpt=ck["grasp"], place_ckpt=ck["place"],
                                         runner=runner_opts(args), post_close_lift=args.grasp_post_close_lift)
    mv_pol, mtb_pol = make_mv_policies("learned", mv_ckpt=ck["mv"], mtb_ckpt=ck["mtb"], runner=runner_opts(args))
    cfg = config_from_args(args)
    verifier = make_verifier(cfg.pipeline.verify)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    finder = TargetFinder(env)
    rec = rp.Recorder(env, enabled=args.videos_per_type > 0 or args.video_all)
    palette = list(cfg.cubes.colors)
    out = ROOT / "outputs" / "eval" / args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    base_xy = env.data.xpos[env.model.body(env.robot.root_body).id][:2].copy()
    nvid, rows = {}, []
    with open(out / "rows.jsonl", "w") as fh:
        for seed in seeds:
            # --prompt reachable (verbatim run_pipeline.main): perception at home, no GT
            env.reset(seed=seed)
            rgb = env.render("overview")
            ok = [c for c in palette if finder.find(rgb, c)["target"] is not None]
            if not ok:
                row = {"seed": seed, "skip": "no color with a reachable perceived cube"}
                rows.append(row); fh.write(json.dumps(row) + "\n"); fh.flush()
                continue
            color = ok[np.random.default_rng(seed).integers(len(ok))]
            cid, xyz_p = target_gt(env, finder, color)
            rec.frames, rec.k = [], 0
            t0 = time.perf_counter()
            try:
                log = rp.run_episode(env, finder, grasp_pol, place_pol, verifier, color, seed, rec, verbose=False,
                                     mv_pol=mv_pol, mtb_pol=mtb_pol)
            except Exception as e:                       # keep the part alive; a crash is a failure type
                log = {"seed": seed, "color": color, "ok": False, "failed_step": "crash",
                       "reason": f"{type(e).__name__}: {e}", "attempts": [], "traceback": traceback.format_exc()[-1500:]}
            row = dict(log)
            row["fail_type"] = fail_type(log)
            att = log.get("attempts", [])
            row["n_attempts"] = len(att)
            row["n_regrasps"] = sum(len(a.get("regrasps", [])) for a in att)
            row["mv_fallbacks"] = sum(bool(a.get("mv_fallback")) for a in att)
            row["mtb_fallback"] = bool(log.get("mtb", {}).get("fallback"))
            row["first_attempt_ok"] = bool(log["ok"] and len(att) == 1 and row["n_regrasps"] == 0)
            row["sim_s"] = float(sum(log.get("phase_sim_s", {}).values()))
            row["wall_s"] = time.perf_counter() - t0
            if cid is not None:
                c = env.cube_pose(cid)["pos"]
                row["target_id"] = int(cid)
                row["center_err_cm"] = float(np.linalg.norm(c[:2] - env.bowl_xy) * 100)
            row["perceived_xyz"] = None if xyz_p is None else np.round(xyz_p, 4).tolist()
            if xyz_p is not None:
                row["cube_dist_cm"] = float(np.linalg.norm(np.asarray(xyz_p)[:2] - base_xy) * 100)
            row["bowl_dist_cm"] = float(np.linalg.norm(np.asarray(env.bowl_xy) - base_xy) * 100)
            ft = row["fail_type"]
            if args.video_all and rec.frames:
                import imageio.v2 as imageio
                name = f"{seed}_{color}_{'success' if row['ok'] else 'fail'}.mp4"
                imageio.mimsave(out / name, rec.frames, fps=15, codec="libx264", quality=7, macro_block_size=8,
                                pixelformat="yuv420p")
                row["video"], row["rerun"] = name, True
            elif not row["ok"] and rec.frames and nvid.get(ft, 0) < args.videos_per_type:
                import imageio.v2 as imageio
                safe = "".join(ch if ch.isalnum() else "_" for ch in ft)[:40]
                imageio.mimsave(out / f"fail_{safe}_seed{seed}.mp4", rec.frames, fps=15, codec="libx264", quality=7,
                                macro_block_size=8, pixelformat="yuv420p")
                nvid[ft] = nvid.get(ft, 0) + 1
                row["video"] = f"fail_{safe}_seed{seed}.mp4"
            rows.append(row)
            fh.write(json.dumps(row, default=J) + "\n")
            fh.flush()
            print(f"seed {seed} {color}: {ft}  attempts {row['n_attempts']} regrasps {row['n_regrasps']} "
                  f"bowl {row.get('bowl_where')}", flush=True)
    s = summarize(rows)
    s.update(checkpoints={k: str(v) for k, v in ck.items()}, max_retries=cfg.pipeline.max_retries,
             verifier=cfg.pipeline.verify.verifier, post_close_lift=args.grasp_post_close_lift,
             seeds=[seeds[0], seeds[-1]] if seeds else [])
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=J))
    print(json.dumps(s, indent=1, default=J))


if __name__ == "__main__":
    main()
