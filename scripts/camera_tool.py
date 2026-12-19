"""Set the overview camera interactively in the MuJoCo viewer.

    .venv/bin/python scripts/camera_tool.py                       # edits configs/env.yaml
    .venv/bin/python scripts/camera_tool.py --config configs/my_env.yaml

The viewer opens looking exactly through the current overview camera (same position, look-at and fovy).
Move the view with the mouse:
    left drag = rotate around the look-at point, right drag = pan (moves the look-at point), scroll = zoom
Keys (in the viewer window):
    F9  = print the current view as overview_cam values (and as a --set command)
    F10 = save the current view into the config file (overview_cam.pos / lookat / fovy) and re-render outputs/preview/
    ]   = switch to the fixed cameras (overview / wrist / topdown) to compare, [ or Esc = back to the free camera
Then check the result with:  .venv/bin/python scripts/preview.py --config <same config>
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "glfw"  # the viewer needs a window
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import mujoco.viewer
import numpy as np

from sim import PickPlaceEnv, add_config_args, config_from_args

KEY_F9, KEY_F10 = 298, 299  # GLFW key codes


def cam_from_pose(cam: mujoco.MjvCamera, pos, lookat):
    d = np.asarray(lookat, float) - np.asarray(pos, float)
    dist = float(np.linalg.norm(d))
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0])))
    cam.elevation = float(np.degrees(np.arcsin(d[2] / dist)))


def pose_from_cam(cam: mujoco.MjvCamera):
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    lookat = np.array(cam.lookat, float)
    return lookat - cam.distance * fwd, lookat


def fmt(v):
    return "[" + ", ".join(f"{x:.3f}" for x in v) + "]"


def save_to_yaml(path: Path, pos, lookat, fovy):
    """Replace pos/lookat/fovy inside the overview_cam: block, keeping the rest of the file (and comments)."""
    lines = path.read_text().splitlines(keepends=True)
    in_block, done = False, set()
    for i, line in enumerate(lines):
        if re.match(r"^overview_cam:\s*(#.*)?$", line):
            in_block = True
            continue
        if in_block and re.match(r"^\S", line):  # next top-level key
            break
        if in_block:
            for key, val in (("pos", fmt(pos)), ("lookat", fmt(lookat)), ("fovy", f"{fovy:.1f}")):
                m = re.match(rf"^(\s+{key}:\s*)([^#\n]*?)(\s*#.*)?(\n?)$", line)
                if m:
                    lines[i] = f"{m.group(1)}{val}{m.group(3) or ''}{m.group(4)}"
                    done.add(key)
    if done != {"pos", "lookat", "fovy"}:
        raise RuntimeError(f"could not find overview_cam pos/lookat/fovy in {path}")
    path.write_text("".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg_path = Path(args.config)

    cfg = config_from_args(args)
    cfg.render_obs = False
    env = PickPlaceEnv(cfg)
    env.reset(seed=args.seed)
    fovy = float(cfg.overview_cam.fovy)
    env.model.vis.global_.fovy = fovy  # free camera uses the same field of view as the overview camera

    pending = {"print": False, "save": False}

    def on_key(key):
        if key == KEY_F9:
            pending["print"] = True
        elif key == KEY_F10:
            pending["save"] = True

    print(__doc__)
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as v:
        with v.lock():
            cam_from_pose(v.cam, cfg.overview_cam.pos, cfg.overview_cam.lookat)
        while v.is_running():
            if pending["print"] or pending["save"]:
                with v.lock():
                    pos, lookat = pose_from_cam(v.cam)
                print(f"\noverview_cam:\n  pos: {fmt(pos)}\n  lookat: {fmt(lookat)}\n  fovy: {fovy:.1f}")
                print("--set overview_cam.pos=" + ",".join(f"{x:.3f}" for x in pos)
                      + " overview_cam.lookat=" + ",".join(f"{x:.3f}" for x in lookat), flush=True)
                if pending["save"]:
                    save_to_yaml(cfg_path, pos, lookat, fovy)
                    print(f"saved to {cfg_path}; regenerating outputs/preview/ ...", flush=True)
                    # re-render the preview in a separate process (headless EGL) so the images match the config
                    subprocess.Popen([sys.executable, str(ROOT / "scripts" / "preview.py"), "--config", str(cfg_path)],
                                     env={**os.environ, "MUJOCO_GL": "egl"})
                pending["print"] = pending["save"] = False
            v.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
