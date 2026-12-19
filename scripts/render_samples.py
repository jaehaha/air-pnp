"""Save sample overview / wrist renders (at reset and at the pre-grasp pose) + camera parameters.

    .venv/bin/python scripts/render_samples.py --n 3
    .venv/bin/python scripts/render_samples.py --config configs/my_env.yaml --set render.width=1280 render.height=960
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import numpy as np

from planning.trajectory import min_jerk
from sim import PickPlaceEnv, add_config_args, config_from_args


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "samples"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    for k in range(args.n):
        env.reset(seed=100 + k)
        imageio.imwrite(out / f"ep{k}_reset_overview.png", env.render("overview"))
        imageio.imwrite(out / f"ep{k}_reset_wrist.png", env.render("wrist"))
        tgt = env.cube_poses()[0]
        p = np.array([*tgt["pos"][:2], env.cfg.cubes.size + 0.06])
        r = env.ik(p, yaw=tgt["yaw"])
        for q in min_jerk(env.get_joint_positions(), r.q, 60):
            env.step(np.append(q, env.grip_pregrasp))
        for _ in range(15):
            env.step(np.append(r.q, env.grip_pregrasp))
        imageio.imwrite(out / f"ep{k}_pregrasp_{tgt['color']}_overview.png", env.render("overview"))
        imageio.imwrite(out / f"ep{k}_pregrasp_{tgt['color']}_wrist.png", env.render("wrist"))
        meta = {"cubes": [{"color": c["color"], "pos": c["pos"].round(4).tolist(), "yaw": round(c["yaw"], 4)}
                          for c in env.cube_poses()]}
        (out / f"ep{k}_cubes.json").write_text(json.dumps(meta, indent=1))
    env.reset(seed=100)
    cams = {c: {"K": env.camera_intrinsics(c).tolist(), "T_cam_world_opencv": env.camera_extrinsics(c).tolist(),
                "width": cfg.render.width, "height": cfg.render.height} for c in ("overview", "wrist")}
    cams["wrist"]["note"] = "wrist extrinsics change with the arm pose (this is at home pose)"
    (out / "cameras.json").write_text(json.dumps(cams, indent=1))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
