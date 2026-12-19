"""Batch eval of the framework (one-shot commands, fresh scene per seed, GT only for scoring):

    MUJOCO_GL=egl TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python -m framework.eval_commands \
        --seed 120900 --episodes 20 --out outputs/eval/framework/dev20.jsonl

Per seed: env.reset(seed); the color = main/run_pipeline --prompt reachable's draw (rng(seed) over the palette colors
with a reachable perceived cube at home; none -> skipped), so the same seeds get the same colors as run_pipeline.
The command text is drawn from TEMPLATES (Korean + English) with rng(seed + 1). Runs framework.executor.execute
with --score on. Writes one JSON line per seed and prints a summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import ROOT  # noqa: F401
from .__main__ import _json_default
from .app import add_args, build_robot
from .executor import execute
from .parser import KO_NAME, make_parser

TEMPLATES = ["{ko} 큐브 그릇에 넣어", "{ko}거 집어서 넣어줘", "{ko}색 큐브를 그릇에 옮겨 줘", "{ko}",
             "pick the {en} cube", "put the {en} cube in the bowl", "{en}"]
KO_WORD = {"red": "빨간", "orange": "주황", "yellow": "노란", "green": "초록", "blue": "파란", "purple": "보라"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", required=True, help="JSONL output")
    args = ap.parse_args()
    args.score = True
    args.quiet = args.quiet
    R = build_robot(args)
    parser = make_parser(args.parser, R.env.cfg.cubes.colors)
    palette = list(R.env.cfg.cubes.colors)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w") as f:
        for ep in range(args.episodes):
            seed = args.seed + ep
            R.reset_scene(seed)
            rgb = R.env.render("overview")
            ok = [c for c in palette if R.finder.find(rgb, c)["target"] is not None]
            if not ok:
                row = {"seed": seed, "skip": "no reachable color"}
            else:
                color = ok[np.random.default_rng(seed).integers(len(ok))]
                tpl = TEMPLATES[np.random.default_rng(seed + 1).integers(len(TEMPLATES))]
                text = tpl.format(ko=KO_WORD.get(color, KO_NAME.get(color, color)), en=color)
                print(f"=== seed {seed} color {color}")
                res = execute(R, parser, text)
                info = res.picks[0].info if res.picks else {}
                row = {"seed": seed, "color": color, "text": text, "ok": res.ok, "kind": res.kind,
                       "reason": res.reason, "gt_ok": bool(info.get("gt_in_bowl")), **res.to_dict()}
            rows.append(row)
            f.write(json.dumps(row, default=_json_default, ensure_ascii=False) + "\n")
            f.flush()
    summary(rows)


def summary(rows):
    run = [r for r in rows if "skip" not in r]
    n = len(run)
    if not n:
        print("no episodes")
        return
    gt_ok = sum(r["gt_ok"] for r in run)
    rt_ok = sum(r["ok"] for r in run)
    agree = sum(r["gt_ok"] == r["ok"] for r in run)
    infos = [r["picks"][0]["info"] for r in run if r.get("picks")]
    att = [a for i in infos for a in i.get("attempts", [])]
    yaw = [i["gt_yaw_err_deg"] for i in infos if i.get("gt_yaw_err_deg") is not None]
    iou_c = [i["gt_wrist_iou"]["cube_preclose"] for i in infos if (i.get("gt_wrist_iou") or {}).get("cube_preclose")]
    iou_b = [i["gt_wrist_iou"]["bowl"] for i in infos if (i.get("gt_wrist_iou") or {}).get("bowl")]
    print(f"\nframework eval: {n} episodes ({len(rows) - n} skipped)  GT success {gt_ok}/{n} ({gt_ok / n:.0%})  "
          f"runtime-reported success {rt_ok}/{n}  (agree with GT {agree}/{n})")
    print(f"kinds: { {k: sum(r['kind'] == k for r in run) for k in sorted({r['kind'] for r in run})} }")
    print(f"attempts {len(att)}  retries {sum(max(len(i.get('attempts', [])) - 1, 0) for i in infos)}  "
          f"regrasps {sum(a.get('regrasps', 0) for a in att)}  mv fallbacks {sum(a.get('mv_fallback', False) for a in att)}"
          f"  mtb fallbacks {sum(bool(i.get('mtb_fallback')) for i in infos)}")
    if yaw:
        print(f"yaw err [deg]: median {np.median(yaw):.2f}  p90 {np.percentile(yaw, 90):.2f}  max {max(yaw):.2f}")
    if iou_c:
        print(f"wrist IoU vs GT: cube pre-close mean {np.mean(iou_c):.3f} (min {min(iou_c):.3f}),  "
              f"bowl mean {np.mean(iou_b):.3f} (min {min(iou_b):.3f})" if iou_b else "")
    for r in run:
        if not r["gt_ok"] or not r["ok"]:
            print(f"  seed {r['seed']} {r['color']}: {r['kind']} — {r['reason']}  (GT ok {r['gt_ok']})")


if __name__ == "__main__":
    main()
