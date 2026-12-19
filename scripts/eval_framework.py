"""Thin eval wrapper around worker2's framework/ (command -> learned pipeline, GT-free at runtime), in the server
eval_par interface (--seed0 / --episodes / --out / --tag, rows.jsonl, summarize()). framework/ and main/ are unchanged:
per seed it does exactly what framework.eval_commands does (R.reset_scene, the --prompt reachable color draw, the
command text from eval_commands.TEMPLATES with rng(seed + 1), framework.executor.execute with --score on: GT only for
scoring) and adds videos and derived fields.

    PY=~/miniconda3/envs/air-pnp-train/bin/python
    MUJOCO_GL=egl $PY scripts/eval_framework.py --seed0 140000 --episodes 3 --out framework_main --tag dev

Videos (overview | wrist, the whole command from home through place, go_home and confirm), saved DURING the run (no
re-runs): every episode that failed by GT or by the runtime result, every success that needed a retry / regrasp /
fallback, and first-attempt successes with seed % --plain-every == 0. Name <seed>_<color>_<success|fail>.mp4.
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
sys.path.insert(0, str(ROOT))

import numpy as np

from framework.__main__ import _json_default
from framework.app import add_args, build_robot
from framework.eval_commands import KO_WORD, TEMPLATES
from framework.executor import execute
from framework.parser import KO_NAME, make_parser

FINAL_SEEDS = (110000, 110500)


def fail_type(row):
    if row.get("crash"):
        return "crash"
    if row["gt_ok"]:
        return "ok"
    steps = [s for p in row.get("picks", []) for s in p.get("steps", [])]
    bad = [s for s in steps if not s["ok"]]
    if not bad:
        return "end: GT not in bowl (runtime ok)"
    s = bad[-1]
    return f"{s['step']}: {s['reason'].split(' (')[0].split(' [')[0]}"


def derive(row, env, base_xy):
    p = (row.get("picks") or [{}])[0]
    info, steps = p.get("info", {}), p.get("steps", [])
    att = info.get("attempts", [])
    row["n_attempts"] = len(att)
    row["n_regrasps"] = sum(a.get("regrasps", 0) for a in att)
    row["mv_fallbacks"] = sum(bool(a.get("mv_fallback")) for a in att)
    row["mtb_fallback"] = bool(info.get("mtb_fallback"))
    row["first_attempt_ok"] = bool(row["gt_ok"] and len(att) == 1 and row["n_regrasps"] == 0)
    row["sim_s"] = float(sum(s.get("sim_s", 0) for s in steps))
    row["bowl_where"] = info.get("bowl_where")
    tp = info.get("gt_target_pos")
    if tp is not None:
        row["center_err_cm"] = float(np.linalg.norm(np.asarray(tp[:2]) - env.bowl_xy) * 100)
    if row.get("perceived_xyz") is not None:          # = pipeline_main: step-1 perception of the color at home
        row["cube_dist_cm"] = float(np.linalg.norm(np.asarray(row["perceived_xyz"])[:2] - base_xy) * 100)
    row["bowl_dist_cm"] = float(np.linalg.norm(np.asarray(env.bowl_xy) - base_xy) * 100)
    row["fail_type"] = fail_type(row)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def summarize(rows):
    ep = [r for r in rows if "skip" not in r]
    n = max(len(ep), 1)
    k = sum(r["gt_ok"] for r in ep)
    types, skips = {}, {}
    for r in ep:
        types[r["fail_type"]] = types.get(r["fail_type"], 0) + 1
    for r in rows:
        if "skip" in r:
            skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    ce = [r["center_err_cm"] for r in ep if r["gt_ok"] and "center_err_cm" in r]
    return {"episodes": len(ep), "skipped": len(rows) - len(ep), "skip_reasons": skips, "success": k,
            "success_rate": k / n, "ci95": wilson(k, n),
            "first_attempt_success": sum(r["first_attempt_ok"] for r in ep),
            "runtime_ok": sum(bool(r["ok"]) for r in ep), "runtime_gt_agree": sum(bool(r["ok"]) == r["gt_ok"] for r in ep),
            "fail_types": types,
            "median_center_err_cm_ok": float(np.median(ce)) if ce else None,
            "median_sim_s": float(np.median([r["sim_s"] for r in ep])) if ep else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument("--seed0", type=int, default=140000)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--plain-every", type=int, default=25, help="video of a first-attempt success when seed %% N == 0")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--out", default="framework_main")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    seeds = list(range(args.seed0, args.seed0 + args.episodes))
    if any(FINAL_SEEDS[0] <= s < FINAL_SEEDS[1] for s in seeds) and not args.final:
        sys.exit(f"seeds overlap the reserved final block {FINAL_SEEDS}")
    args.score, args.quiet, args.video = True, True, "on"          # Recorder enabled; frames saved here per seed
    R = build_robot(args)
    env, rec = R.env, R.rec
    parser = make_parser(args.parser, env.cfg.cubes.colors)
    palette = list(env.cfg.cubes.colors)
    base_xy = env.data.xpos[env.model.body(env.robot.root_body).id][:2].copy()
    out = ROOT / "outputs" / "eval" / args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    import imageio.v2 as imageio
    with open(out / "rows.jsonl", "w") as fh:
        for seed in seeds:
            # = framework.eval_commands.main, per seed
            R.reset_scene(seed)
            rgb = env.render("overview")
            ok = [c for c in palette if R.finder.find(rgb, c)["target"] is not None]
            if not ok:
                row = {"seed": seed, "skip": "no reachable color"}
                rows.append(row); fh.write(json.dumps(row) + "\n"); fh.flush()
                continue
            color = ok[np.random.default_rng(seed).integers(len(ok))]
            tpl = TEMPLATES[np.random.default_rng(seed + 1).integers(len(TEMPLATES))]
            text = tpl.format(ko=KO_WORD.get(color, KO_NAME.get(color, color)), en=color)
            xyz_p = R.finder.find(rgb, color)["xyz"]
            rec.frames, rec.k = [], 0
            t0 = time.perf_counter()
            try:
                res = execute(R, parser, text)
                info = res.picks[0].info if res.picks else {}
                row = {"seed": seed, "color": color, "text": text, "ok": res.ok, "kind": res.kind,
                       "reason": res.reason, "gt_ok": bool(info.get("gt_in_bowl")), **res.to_dict()}
            except Exception as e:                       # keep the part alive; a crash is a failure type
                row = {"seed": seed, "color": color, "text": text, "ok": False, "kind": "crash", "crash": True,
                       "reason": f"{type(e).__name__}: {e}", "gt_ok": False, "picks": [],
                       "traceback": traceback.format_exc()[-1500:]}
            row["perceived_xyz"] = None if xyz_p is None else np.round(xyz_p, 4).tolist()
            row["wall_s_total"] = time.perf_counter() - t0
            derive(row, env, base_xy)
            special = row["n_attempts"] > 1 or row["n_regrasps"] or row["mv_fallbacks"] or row["mtb_fallback"]
            if rec.frames and (not row["gt_ok"] or not row["ok"] or special or seed % args.plain_every == 0):
                name = f"{seed}_{color}_{'success' if row['gt_ok'] else 'fail'}.mp4"
                imageio.mimsave(out / name, rec.frames, fps=round(1 / (env.control_dt * rec.every)), codec="libx264",
                                quality=7, macro_block_size=8, pixelformat="yuv420p")
                row["video"] = name
            rows.append(row)
            fh.write(json.dumps(row, default=_json_default, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"seed {seed} {color}: {row['fail_type']} (runtime {row['kind']}) attempts {row['n_attempts']} "
                  f"regrasps {row['n_regrasps']} bowl {row['bowl_where']}", flush=True)
    s = summarize(rows)
    s.update(seeds=[seeds[0], seeds[-1]] if seeds else [], max_retries=env.cfg.pipeline.max_retries)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=_json_default))
    print(json.dumps(s, indent=1, default=_json_default))


if __name__ == "__main__":
    main()
