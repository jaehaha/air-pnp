"""Color-prompt target masking on the overview camera (flow.md step 1, HSV stand-in for SAM3), plus the bowl.

Type a color -> find every cube of that color in the overview RGB (HSV + connected components, no GT),
pick one by the selection rule (farthest = smallest mask area, nearest = largest), output its mask and its 3D
position (mask centroid ray ∩ cube-center plane), and check against ground truth.

    .venv/bin/python scripts/mask_demo.py --color red                    # one scene, one color
    .venv/bin/python scripts/mask_demo.py --color red --seed 3 --set perception.select_rule=nearest
    .venv/bin/python scripts/mask_demo.py --interactive                  # type colors repeatedly; 'r' = new scene
    .venv/bin/python scripts/mask_demo.py --batch 50                     # N scenes x 6 colors accuracy check

Images: outputs/mask_demo/seed{S}_{color}.png (+ _mask.png / _mask.npy binary target mask, seed{S}_bowl_mask.png);
the bowl is painted orange, the target cube cyan; --debug adds GT overlays.
Batch: outputs/mask_demo/batch_failures/ (debug overlays on), batch_results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from perception import TargetFinder, project
from sim import PickPlaceEnv, add_config_args, load_config

DEMO_CONFIG = ROOT / "configs" / "mask_demo.yaml"
OUT = ROOT / "outputs" / "mask_demo"


class MaskDemo:
    def __init__(self, cfg):
        cfg.render_obs = False
        self.cfg = cfg
        self.env = PickPlaceEnv(cfg)
        self.finder = TargetFinder(self.env)
        self.K, self.T, self.cam_pos = self.finder.K, self.finder.T, self.finder.cam_pos
        self.plane_z = self.finder.plane_z
        self.renderer = mujoco.Renderer(self.env.model, cfg.render.height, cfg.render.width)

    def new_scene(self, seed: int):
        self.env.reset(seed=seed)
        r = self.renderer
        r.update_scene(self.env.data, camera="overview")
        self.rgb = r.render().copy()
        seg = self.env.render_segmentation("overview")      # GT: no MSAA, (+1, +1) shift applied inside
        geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        self.gt_masks = {i: (seg[..., 0] == self.env.cube_geom[i]) & geom for i in range(self.env.n_cubes)}
        self.gt_bowl = np.isin(seg[..., 0], self.env.bowl_geoms) & geom
        self.bowl = self.finder.find_bowl(self.rgb)
        self.seed = seed

    # ---------------------------------------------------------------- perception (no GT)
    def run(self, color: str) -> dict:
        return self.finder.find(self.rgb, color)

    def check_bowl(self) -> dict:
        """Bowl perception vs GT: detection, center error (horizontal), mask IoU."""
        b, gt = self.bowl, self.gt_bowl
        g = {"bowl_found": b["center"] is not None, "bowl_extra": max(b["n_found"] - 1, 0)}
        if g["bowl_found"]:
            g["bowl_err_cm"] = float(np.linalg.norm(b["center"][:2] - self.env.bowl_xy) * 100)
            g["bowl_iou"] = float((b["mask"] & gt).sum() / max((b["mask"] | gt).sum(), 1))
            cubes = np.any([m for m in self.gt_masks.values()], 0)
            g["bowl_cube_px"] = int((b["mask"] & cubes).sum())     # cube pixels inside the bowl mask
        return g

    # ---------------------------------------------------------------- ground-truth check
    def check(self, res: dict) -> dict:
        env, color = self.env, res["color"]
        h = self.cfg.cubes.size / 2
        cubes = [c for c in env.cube_poses() if c["color"] == color]
        for c in cubes:
            c["cam_dist"] = float(np.linalg.norm(c["pos"] - self.cam_pos))
            c["visible_px"] = int(self.gt_masks[c["id"]].sum())
        g = {"n_gt": len(cubes), "n_visible": sum(c["visible_px"] > 0 for c in cubes), "cubes": cubes}
        if not cubes:
            g["gt_target"] = None
            g["match"] = res["target"] is None
            return g
        for c in cubes:
            c["reachable"] = (env.cube_reachable(c["id"]) if self.cfg.perception.reach_filter else True)
        g["n_reachable"] = sum(c["reachable"] for c in cubes)
        pick = max if res["rule"] == "farthest" else min
        cand = [c for c in cubes if c["reachable"]]
        gt_t = pick(cand, key=lambda c: c["cam_dist"]) if cand else None
        g["gt_target"] = gt_t["id"] if gt_t else None
        g["gt_target_visible"] = bool(gt_t and gt_t["visible_px"] > 0)
        # which true cube does each detected instance correspond to (max overlap with the GT segmentation)
        ids = []
        for inst in res["instances"]:
            ov = {i: int((inst.mask & m).sum()) for i, m in self.gt_masks.items()}
            best = max(ov, key=ov.get)
            ids.append(best if ov[best] > 0 else None)
        g["inst_ids"] = ids
        g["false_pos"] = sum(i is None or env.cube_colors[i] != color for i in ids)
        # primary score (user rule): picked a reachable cube of the right color, or correctly reported none.
        # "farthest" is only a priority among reachable cubes, so matching the GT farthest one is secondary.
        if res["target"] is None:
            g["match"] = gt_t is None          # correct only if there really is no reachable cube
            g["gt_farthest"] = gt_t is None
            return g
        tid = ids[res["target"]]
        g["picked_id"] = tid
        g["match"] = tid is not None and env.cube_colors[tid] == color and \
            any(c["id"] == tid and c["reachable"] for c in cubes)
        g["gt_farthest"] = gt_t is not None and tid == gt_t["id"]
        if tid is not None:
            gtm = self.gt_masks[tid]
            g["iou"] = float((res["mask"] & gtm).sum() / max((res["mask"] | gtm).sum(), 1))
            top = env.cube_pose(tid)["pos"] + [0, 0, h]
            if res["xyz"] is not None:
                g["err_cm"] = float(np.linalg.norm(res["xyz"][:2] - top[:2]) * 100)  # horizontal (z is the plane)
        return g

    # ---------------------------------------------------------------- visualization
    def visualize(self, res: dict, g: dict, debug: bool = False) -> Image.Image:
        """Default: the target cube's faces filled with solid cyan (alpha 0.6), thin outlines for the other
        candidates (white = reachable, gray = unreachable). debug adds idx:area labels, the GT target ring
        (green = correct pick, red = wrong) and the mask->3D point (magenta +)."""
        H, W = self.rgb.shape[:2]
        ov = self.rgb.copy()
        for j, inst in enumerate(res["instances"]):
            if j == res["target"]:
                continue
            cnts, _ = cv2.findContours(inst.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cnts, -1, (255, 255, 255) if res["reach"][j][0] else (140, 140, 140), 1)
        if self.bowl["mask"] is not None:                   # bowl in a second color (orange-brown)
            bm = self.bowl["mask"]
            ov[bm] = (0.45 * ov[bm] + 0.55 * np.array([255, 140, 40])).astype(np.uint8)
            if debug:
                c = project(self.bowl["center"], self.K, self.T)[0].astype(int)
                cv2.drawMarker(ov, tuple(c), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 2)
        if res["target"] is not None:                       # paint the target cube's faces
            m = res["instances"][res["target"]].mask
            ov[m] = (0.4 * ov[m] + 0.6 * np.array([0, 255, 255])).astype(np.uint8)
        if debug:
            for j, inst in enumerate(res["instances"]):
                x, y, _, _ = inst.bbox
                cv2.putText(ov, f"{j}:{inst.area}", (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)
            if g.get("gt_target") is not None:   # GT farthest reachable: green ring if picked, red otherwise
                c = project(self.env.cube_pose(g["gt_target"])["pos"], self.K, self.T)[0].astype(int)
                cv2.circle(ov, tuple(c), 16, (0, 255, 0) if g.get("gt_farthest") else (255, 0, 0), 2)
            if res.get("xyz") is not None:
                c = project(res["xyz"], self.K, self.T)[0].astype(int)
                cv2.drawMarker(ov, tuple(c), (255, 0, 255), cv2.MARKER_CROSS, 10, 2)

        mask_img = np.zeros((H, W, 3), np.uint8)
        if res["target"] is not None:
            mask_img[res["mask"]] = 255
        # zoom crop around the target (or GT target)
        if res["target"] is not None:
            cu, cv_ = res["instances"][res["target"]].centroid.astype(int)
        elif res["instances"]:
            cu, cv_ = res["instances"][0].centroid.astype(int)
        elif g.get("gt_target") is not None:
            cu, cv_ = project(self.env.cube_pose(g["gt_target"])["pos"], self.K, self.T)[0].astype(int)
        else:
            cu, cv_ = W // 2, H // 2
        s = 60
        x0, y0 = int(np.clip(cu - s, 0, W - 2 * s)), int(np.clip(cv_ - s, 0, H - 2 * s))
        zoom = cv2.resize(ov[y0:y0 + 2 * s, x0:x0 + 2 * s], (H, H), interpolation=cv2.INTER_NEAREST)

        canvas = Image.new("RGB", (2 * W + H, H + 120), (20, 20, 20))
        canvas.paste(Image.fromarray(ov), (0, 0))
        canvas.paste(Image.fromarray(mask_img), (W, 0))
        canvas.paste(Image.fromarray(zoom), (2 * W, 0))
        d = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=16)
        except TypeError:
            font = ImageFont.load_default()
        n_det = len(res["instances"])
        n_reach = sum(ok for ok, _ in res["reach"])
        how = (('smallest' if res['rule'] == 'farthest' else 'largest') + ' mask area') if res["rank_by"] == "area" \
            else "est. camera distance"
        line1 = (f"seed {self.seed}  color '{res['color']}'  rule {res['rule']} ({how})  "
                 f"detected {n_det}, reachable {n_reach}  (GT: {g['n_gt']} cubes, {g['n_visible']} visible, "
                 f"{g.get('n_reachable', 0)} reachable)")
        if res["target"] is None:
            line2 = (f"no reachable {res['color']} cube" if n_det else f"no {res['color']} cube found")
            if n_det:
                line2 += "  (" + "; ".join(f"#{j}: {why}" for j, (ok, why) in enumerate(res["reach"])) + ")"
        else:
            xyz = res["xyz"]
            line2 = (f"target #{res['target']}: area {res['instances'][res['target']].area} px, "
                     f"centroid {np.round(res['instances'][res['target']].centroid, 1).tolist()}, "
                     f"3D (ray x plane z) = {np.round(xyz, 3).tolist() if xyz is not None else None}")
        ok = "YES" if g.get("match") else "NO"
        if g.get("gt_target") is not None:
            gt_c = next(c for c in g["cubes"] if c["id"] == g["gt_target"])
            line3 = (f"GT check: reachable {res['color']} cube picked: {ok}   (GT farthest reachable: id "
                     f"{g['gt_target']}, cam dist {gt_c['cam_dist']:.3f} m, picked it: "
                     f"{'yes' if g.get('gt_farthest') else 'no'})   3D err {g.get('err_cm', float('nan')):.2f} cm   "
                     f"mask IoU {g.get('iou', float('nan')):.2f}")
        else:
            line3 = f"GT check: no reachable '{res['color']}' cube   correct: {ok}"
        legend = ("overview: cyan = target cube faces, orange = bowl, white outline = other reachable candidates, gray = unreachable"
                  + ("; idx:area labels, ring = GT farthest reachable (green picked / red not), "
                     "magenta + = mask->3D point, yellow x = bowl center" if debug else "")
                  + " | middle: binary mask | right: zoom")
        for i, t in enumerate((line1, line2, line3, legend)):
            d.text((10, H + 8 + i * 26), t, fill=(255, 255, 255) if i < 3 else (170, 170, 170), font=font)
        return canvas


def summary_line(res, g):
    if res["target"] is None:
        what = f"no reachable {res['color']} cube" if res["instances"] else f"no {res['color']} cube found"
        return f"'{res['color']}': {what} (detected {len(res['instances'])}; GT {g['n_gt']} cubes, " \
               f"{g.get('n_reachable', 0)} reachable) -> GT agrees: {g.get('match')}"
    return (f"'{res['color']}': {len(res['instances'])} found -> target #{res['target']} "
            f"area {res['instances'][res['target']].area}px xyz={np.round(res['xyz'], 3).tolist()}  "
            f"reachable {res['color']} cube: {g.get('match')} (GT farthest: {g.get('gt_farthest')}) "
            f"err={g.get('err_cm', float('nan')):.2f}cm IoU={g.get('iou', float('nan')):.2f}")


def run_batch(demo: MaskDemo, n: int, seed0: int, tag: str = ""):
    colors = list(demo.cfg.perception.hsv)
    colors = [c for c in colors if c in demo.cfg.cubes.colors]
    fail_dir = OUT / f"batch_failures{tag}"
    fail_dir.mkdir(parents=True, exist_ok=True)
    for f in fail_dir.glob("*.png"):
        f.unlink()
    rows = []
    bowl_rows = []
    for s in range(seed0, seed0 + n):
        demo.new_scene(s)
        bowl_rows.append(dict(seed=s, **demo.check_bowl()))
        for color in colors:
            res = demo.run(color)
            g = demo.check(res)
            bowl_px = sum(int((i.mask & demo.gt_bowl).sum()) for i in res["instances"])   # bowl px in cube masks
            row = {"seed": s, "color": color, "bowl_px_in_cube_masks": bowl_px, "match": bool(g.get("match")), "gt_farthest": bool(g.get("gt_farthest")),
                   "err_cm": g.get("err_cm"),
                   "iou": g.get("iou"), "n_det": len(res["instances"]), "n_gt": g["n_gt"],
                   "n_visible": g["n_visible"], "false_pos": g.get("false_pos", 0),
                   "split": sum("split" in i.flags for i in res["instances"]),
                   "n_unreach_det": sum(not ok for ok, _ in res["reach"]),
                   "none_reachable": res["target"] is None and len(res["instances"]) > 0,
                   "gt_none_reachable": g.get("gt_target") is None,
                   "gt_target_visible": g.get("gt_target_visible", True)}
            rows.append(row)
            if not row["match"]:
                demo.visualize(res, g, debug=True).save(fail_dir / f"seed{s}_{color}.png")
    m = np.array([r["match"] for r in rows])
    errs = np.array([r["err_cm"] for r in rows if r["err_cm"] is not None])
    ious = np.array([r["iou"] for r in rows if r["iou"] is not None])
    count_ok = np.mean([r["n_det"] == r["n_visible"] for r in rows])
    fps = sum(r["false_pos"] for r in rows)
    p = demo.cfg.perception
    print(f"\nbatch: {n} scenes x {len(colors)} colors = {len(rows)} queries  (rule={p.select_rule}, "
          f"rank_by={p.rank_by}, reach_filter={p.reach_filter}, plane_z={demo.plane_z})")
    gf = np.array([r["gt_farthest"] for r in rows])
    print(f"  selection correct (reachable cube of the right color, or correctly 'none reachable'): "
          f"{m.mean():.1%} ({m.sum()}/{len(m)})")
    print(f"  secondary: picked the GT {p.select_rule} reachable cube: {gf.mean():.1%} ({gf.sum()}/{len(gf)})")
    print(f"  3D (horizontal) error of the picked cube: mean {errs.mean():.2f} cm, median {np.median(errs):.2f}, "
          f"max {errs.max():.2f} cm")
    print(f"  target mask IoU vs GT: mean {ious.mean():.3f}, min {ious.min():.3f}")
    print(f"  detection count == visible GT count: {count_ok:.1%};  false-positive instances: {fps};  "
          f"merged blobs split: {sum(r['split'] > 0 for r in rows)} queries")
    print(f"  reach filter: removed >=1 candidate in {np.mean([r['n_unreach_det'] > 0 for r in rows]):.1%} of queries "
          f"({sum(r['n_unreach_det'] for r in rows)} candidates total); no reachable cube left in "
          f"{np.mean([r['none_reachable'] for r in rows]):.1%} (GT: {np.mean([r['gt_none_reachable'] for r in rows]):.1%})")
    print(f"  GT target fully occluded (not visible in overview): "
          f"{sum((not r['gt_none_reachable']) and not r['gt_target_visible'] for r in rows)} queries")
    bf = [b for b in bowl_rows if b["bowl_found"]]
    be = np.array([b["bowl_err_cm"] for b in bf]) if bf else np.array([np.nan])
    bi = np.array([b["bowl_iou"] for b in bf]) if bf else np.array([np.nan])
    print(f"  bowl: detected {len(bf)}/{len(bowl_rows)} scenes, extra bowl instances {sum(b['bowl_extra'] for b in bowl_rows)}; "
          f"center error mean {be.mean():.2f} cm, max {be.max():.2f} cm; mask IoU mean {bi.mean():.3f}, min {bi.min():.3f}")
    print(f"  bowl/cube separation: cube GT px inside bowl masks {sum(b.get('bowl_cube_px', 0) for b in bf)}; "
          f"bowl GT px inside cube masks {sum(r['bowl_px_in_cube_masks'] for r in rows)}")
    for c in colors:
        rc = [r for r in rows if r["color"] == c]
        ic = [r["iou"] for r in rc if r["iou"] is not None]
        print(f"    {c:7s} correct {np.mean([r['match'] for r in rc]):.1%}  GT-farthest {np.mean([r['gt_farthest'] for r in rc]):.1%}"
              f"  false-pos {sum(r['false_pos'] for r in rc)}  mask IoU mean {np.mean(ic):.3f} min {np.min(ic):.3f}")
    fails = [r for r in rows if not r["match"]]
    if fails:
        print(f"  failures ({len(fails)}), images in {fail_dir}:")
        for r in fails:
            print(f"    seed {r['seed']} {r['color']}: detected {r['n_det']} / visible {r['n_visible']} / GT {r['n_gt']}, "
                  f"false_pos {r['false_pos']}, unreachable det {r['n_unreach_det']}, "
                  f"GT none reachable {r['gt_none_reachable']}, err {r['err_cm']}")
    (OUT / f"batch_results{tag}.json").write_text(json.dumps({"cube_queries": rows, "bowl": bowl_rows}, indent=1))
    print(f"  per-query results: {OUT / f'batch_results{tag}.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.set_defaults(config=str(DEMO_CONFIG))
    ap.add_argument("--color", help="color name, e.g. red")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--interactive", action="store_true", help="prompt for colors in a loop")
    ap.add_argument("--batch", type=int, default=0, metavar="N", help="evaluate N random scenes x all colors")
    ap.add_argument("--tag", default="", help="suffix for batch output names (compare settings)")
    ap.add_argument("--show", action="store_true", help="open each result image in the default image viewer")
    ap.add_argument("--debug", action="store_true", help="overlay idx:area labels, GT target ring and mask->3D point")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    demo = MaskDemo(cfg)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.batch:
        run_batch(demo, args.batch, seed0=1000, tag=args.tag)
        return

    seed = args.seed
    demo.new_scene(seed)

    def do(color):
        res = demo.run(color)
        g = demo.check(res)
        img = demo.visualize(res, g, debug=args.debug)
        path = OUT / f"seed{demo.seed}_{color}.png"
        img.save(path)
        mask = res["mask"] if res["mask"] is not None else np.zeros(demo.rgb.shape[:2], bool)
        np.save(OUT / f"seed{demo.seed}_{color}_mask.npy", mask)
        Image.fromarray((mask * 255).astype(np.uint8)).save(OUT / f"seed{demo.seed}_{color}_mask.png")
        if demo.bowl["mask"] is not None:
            Image.fromarray((demo.bowl["mask"] * 255).astype(np.uint8)).save(OUT / f"seed{demo.seed}_bowl_mask.png")
            print(f"  bowl center {np.round(demo.bowl['center'], 3).tolist()}  ({demo.check_bowl()['bowl_err_cm']:.2f} cm from GT)")
        print(summary_line(res, g))
        print(f"  saved {path}")
        if args.show:
            img.show()

    if args.color:
        do(args.color.lower())
    if args.interactive:
        names = [c for c in cfg.perception.hsv if c in cfg.cubes.colors]
        print(f"colors: {', '.join(names)}   |  r = new random scene, q = quit")
        while True:
            try:
                s = input(f"[seed {demo.seed}] color> ").strip().lower()
            except EOFError:
                break
            if s in ("q", "quit", "exit"):
                break
            if s == "r":
                seed += 1
                demo.new_scene(seed)
                print(f"new scene (seed {seed})")
                continue
            if s not in names:
                print(f"unknown color {s!r}; choose from {names}")
                continue
            do(s)
    elif not args.color:
        ap.error("give --color, --interactive or --batch")


if __name__ == "__main__":
    main()
