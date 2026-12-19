"""Quick preview of an environment config: renders the cameras + an annotated top-down debug view.

    .venv/bin/python scripts/preview.py                                   # default configs/env.yaml
    .venv/bin/python scripts/preview.py --set overview_cam.pos=0.45,0.30,0.55
    .venv/bin/python scripts/preview.py --config configs/my_env.yaml --viewer   # also open the interactive viewer

Outputs (default outputs/preview/): overview.png, wrist_home.png, wrist_pregrasp.png, topdown.png,
preview.png (all in one), scene.xml (open with: .venv/bin/python -m mujoco.viewer --mjcf=outputs/preview/scene.xml)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if "--viewer" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "glfw")  # the interactive viewer needs a window system

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from planning.trajectory import min_jerk
from sim import PickPlaceEnv, add_config_args, config_from_args
from sim.scene import topdown_extent

PREGRASP_HEIGHT = 0.06


def topdown_annotated(env: PickPlaceEnv) -> np.ndarray:
    cfg = env.cfg
    W, H = cfg.render.width, cfg.render.height
    img = Image.fromarray(env.render("topdown", W, H))
    dr = ImageDraw.Draw(img, "RGBA")
    cx, cy = cfg.table.center
    s = H / (2 * topdown_extent(cfg))        # pixels per meter (image up = world +x, right = world -y)

    def px(p):
        return (W / 2 - (p[1] - cy) * s, H / 2 - (p[0] - cx) * s)

    # spawn sector (blue) and reach annulus (green), base frame polar
    def sector(r0, r1, a0, a1, fill, outline):
        arc = np.linspace(a0, a1, 72)
        outer = env.base_to_world(np.c_[r1 * np.cos(arc), r1 * np.sin(arc)])
        inner = env.base_to_world(np.c_[r0 * np.cos(arc[::-1]), r0 * np.sin(arc[::-1])])
        dr.polygon([px(p) for p in np.vstack([outer, inner])], fill=fill, outline=outline)
    sector(*cfg.spawn.radius, *np.deg2rad(cfg.spawn.angle_deg), (80, 160, 255, 40), (40, 110, 255, 255))
    sector(*cfg.reach.radius, -np.pi, np.pi, (60, 220, 90, 40), (30, 170, 60, 255))

    # robot base footprint + keep-out
    x0, x1, y0, y1 = env.base_footprint
    corners = env.base_to_world([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    dr.polygon([px(p) for p in corners], outline=(255, 120, 0, 200))

    # robot base + its x/y axes (red = base +x, green = base +y)
    b = env.base_pos[:2]
    for axis, col in (([0.06, 0], (230, 40, 40, 255)), ([0, 0.06], (40, 200, 40, 255))):
        dr.line([px(b), px(env.base_to_world(axis)[0])], fill=col, width=3)
    bx, by = px(b)
    dr.ellipse([bx - 5, by - 5, bx + 5, by + 5], outline=(0, 0, 0, 255), width=2)

    # bowl rim + keep-out circle
    for rad, col in ((env.bowl_top_radius(), (255, 255, 255, 255)),
                     (env.bowl_top_radius() + 0.01 + cfg.spawn.bowl_clearance, (255, 120, 0, 200))):
        c = px(env.bowl_xy)
        dr.ellipse([c[0] - rad * s, c[1] - rad * s, c[0] + rad * s, c[1] + rad * s], outline=col, width=2)

    # overview camera: position + footprint of its view on the table plane
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
    cpos = env.data.cam_xpos[cid].copy()
    R = env.data.cam_xmat[cid].reshape(3, 3)
    K = env.camera_intrinsics("overview")
    foot = []
    for u, v in ((0, 0), (W, 0), (W, H), (0, H)):
        d_cam = np.array([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -1.0])  # mujoco cam frame
        d = R @ d_cam
        t = -cpos[2] / d[2] if d[2] < -1e-6 else 3.0
        foot.append(cpos + min(t, 3.0) * d)
    dr.polygon([px(p) for p in foot], outline=(255, 230, 0, 255))
    for p in foot:
        dr.line([px(cpos), px(p)], fill=(255, 230, 0, 120), width=1)
    c = px(cpos)
    dr.rectangle([c[0] - 6, c[1] - 6, c[0] + 6, c[1] + 6], fill=(255, 230, 0, 255))

    # cube centers (ground truth)
    for cube in env.cube_poses():       # filled = reachable
        c = px(cube["pos"])
        col = tuple(int(255 * v) for v in cfg.cubes.colors[cube["color"]][:3]) + (255,)
        dr.ellipse([c[0] - 4, c[1] - 4, c[0] + 4, c[1] + 4], outline=(0, 0, 0, 255),
                   fill=col if env.cube_reachable(cube["id"]) else None)

    dr.text((8, 6), "top-down (up = world +x)  blue: spawn  green: reach  white: bowl rim  orange: keep-outs\n"
                    "yellow: overview cam + view footprint  red/green: robot base x/y", fill=(255, 255, 255, 255))
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "preview"))
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer afterwards")
    args = ap.parse_args()

    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    env.reset(seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    xml = env.save_xml(out / "scene.xml")
    ov = env.render("overview")
    wr_home = env.render("wrist")
    td = topdown_annotated(env)

    # move above the nearest cube (pre-grasp) to check the wrist view
    tgt = min(env.cube_poses(), key=lambda c: np.linalg.norm(c["pos"][:2] - env.base_pos[:2]))
    p = np.array([tgt["pos"][0], tgt["pos"][1], cfg.cubes.size + PREGRASP_HEIGHT])
    r = env.ik(p, yaw=tgt["yaw"])
    for q in min_jerk(env.get_joint_positions(), r.q, 60):
        env.step(np.append(q, env.grip_pregrasp))
    for _ in range(15):
        env.step(np.append(r.q, env.grip_pregrasp))
    wr_pre = env.render("wrist")
    ov_pre = env.render("overview")

    for name, im in (("overview", ov), ("wrist_home", wr_home), ("overview_pregrasp", ov_pre),
                     ("wrist_pregrasp", wr_pre), ("topdown", td)):
        imageio.imwrite(out / f"{name}.png", im)
    grid = np.concatenate([np.concatenate([ov, td], 1), np.concatenate([wr_home, wr_pre], 1)], 0)
    imageio.imwrite(out / "preview.png", grid)

    print(f"pre-grasp IK above {tgt['color']} cube at {tgt['pos'][:2].round(3)}: "
          f"{'ok' if r.success else f'FAILED (pos err {r.pos_err * 100:.1f} cm)'}")
    print(f"saved: {out}/preview.png  (overview | top-down / wrist@home | wrist@pre-grasp)")
    print(f"interactive viewer: .venv/bin/python -m mujoco.viewer --mjcf={xml}")

    if args.viewer:
        import mujoco.viewer
        mujoco.viewer.launch(env.model, env.data)


if __name__ == "__main__":
    main()
