"""Shared setup for the CLI and the eval: flags, policies (main/policies defaults), env, Robot, video, viewer."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import run_pipeline as rp
from perception import TargetFinder
from policies import CheckpointMissing, add_runner_args, make_mv_policies, make_policies, runner_opts
from sim import add_config_args, config_from_args          # PickPlaceEnv: in build_robot (MuJoCo)
from verify import make_verifier

from .parser import PARSERS
from .skills import Robot


def add_args(ap):
    add_config_args(ap)
    ap.add_argument("--seed", type=int, default=0, help="scene seed (env.reset); the REPL keeps this scene")
    ap.add_argument("--video", help="write the overview | wrist video to this .mp4")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo passive viewer (GUI) and follow the sim")
    ap.add_argument("--score", action="store_true",
                    help="evaluation: also read GT (cube in bowl, held, yaw / bowl errors, wrist mask IoU) and report "
                         "it next to the runtime result. GT never feeds a decision")
    ap.add_argument("--parser", choices=sorted(PARSERS), default="rule")
    ap.add_argument("--policy-mode", choices=["act", "scripted"], default="act",
                    help="act (default): ACT grasp_v3 + place_v2 (main/policies defaults). scripted: planned motions "
                         "(debugging without torch)")
    ap.add_argument("--mv-mode", choices=["learned", "scripted"], default=None,
                    help="moves above the cube / bowl: learned (default with act) = mv-to-cube_v2 / mv-to-bowl")
    add_runner_args(ap)
    ap.add_argument("--max-retries", type=int, default=None, help="grasp retries (default: pipeline.max_retries)")
    ap.add_argument("--log-json", help="write the structured results to this JSON file")
    ap.add_argument("--quiet", action="store_true", help="no per-step status lines")


class Recorder(rp.Recorder):
    """main's overview | wrist recorder + optional passive viewer sync (every `sync_every` control steps)."""

    def __init__(self, env, video: bool, viewer=None, sync_every: int = 2, on_close=None):
        super().__init__(env, enabled=video)
        self.viewer, self.sync_every, self.n = viewer, sync_every, 0
        self.on_close = on_close           # None: closing the viewer exits; else called (framework.play: headless)

    def __call__(self, *a):
        super().__call__(*a)
        if self.viewer is not None:
            self.n += 1
            if self.n % self.sync_every == 0:
                if not self.viewer.is_running():
                    if self.on_close is None:
                        raise SystemExit("viewer closed")
                    self.viewer = None
                    self.on_close()
                    return
                self.viewer.sync()


def build_robot(args, make_env=None):
    """Policies (main/policies defaults) + env + Robot. make_env(cfg) -> env replaces the MuJoCo PickPlaceEnv
    (framework.real: RealEnv); it is called after the policies are loaded."""
    try:
        grasp_pol, place_pol = make_policies(args.policy_mode, runner=runner_opts(args),
                                             post_close_lift=args.grasp_post_close_lift)
    except CheckpointMissing as e:
        sys.exit(f"[policy-mode {args.policy_mode}] {e}")
    if args.mv_mode is None:
        args.mv_mode = "learned" if args.policy_mode == "act" else "scripted"
    try:
        mv_pol, mtb_pol = make_mv_policies(args.mv_mode, runner=runner_opts(args))
    except CheckpointMissing as e:
        sys.exit(f"[mv-mode learned] {e}")
    cfg = getattr(args, "env_cfg", None) or config_from_args(args)
    if args.max_retries is not None:
        cfg.pipeline.max_retries = args.max_retries
    cfg.render_obs = False
    if make_env is not None:
        env = make_env(cfg)
    else:
        from sim import PickPlaceEnv
        env = PickPlaceEnv(cfg)
    viewer = None
    if args.viewer and make_env is None:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
    rec = Recorder(env, bool(args.video), viewer)
    R = Robot(env, TargetFinder(env), grasp_pol, place_pol, make_verifier(cfg.pipeline.verify), mv_pol, mtb_pol,
              rec=rec, score=args.score, say=(lambda *a, **k: None) if args.quiet else print)
    R.viewer = viewer
    return R


def save_video(args, R):
    rec = R.rec
    if args.video and getattr(rec, "frames", None):
        import imageio.v2 as imageio
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, rec.frames, fps=round(1 / (R.env.control_dt * rec.every)), quality=7,
                        macro_block_size=8)
        print(f"영상 저장: {args.video} ({len(rec.frames)} frames)")
