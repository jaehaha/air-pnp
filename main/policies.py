"""Policies for private/flow.md step 3 (grasp) and step 6 (place).

Interface: reset(ctx) once per phase, then act(obs) -> action(6) every control step (sim control rate, cfg.sim.control_hz).
  action = [5 arm joint targets (rad), gripper joint target (robot.gripper_open 1.0 .. gripper_closed 0.0)]
  = the env.step / LeRobot / ACT layout (no conversion needed).

obs (built by run_pipeline only if policy.needs_images):
  observation.images.overview / .wrist            uint8 HxWx3
  observation.images.overview_mask / .wrist_mask  uint8 HxWx3 (0/255, mask repeated to 3 channels)
  observation.state                               float32 (6,) = 5 arm joints (rad) + gripper joint
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from planning import motions as M

REL_DIMS = 5          # relative_actions: arm joints 0..4 relative to the chunk-start state (= policy/train_act.REL_DIMS)

ROOT = Path(__file__).resolve().parent.parent
# Default stack (manager decision 2026-12-15; grasp_v4 variants aim ~1.5 cm off -> v3 stays):
#   grasp = grasp_v3 (+ PostCloseLift forced on), place = place_v2 (relative actions, no latch).
#   mv-to-cube = mv-to-cube_v2, mv-to-bowl = mv-to-bowl (learned): run_pipeline steps 2 / 5 (--mv-mode learned,
#   make_mv_policies) and scripts/eval_full_chain.py.
GRASP_CKPT = ROOT / "checkpoints" / "act" / "grasp_v3"
PLACE_CKPT = ROOT / "checkpoints" / "act" / "place_v2"
MV_TO_CUBE_CKPT = ROOT / "checkpoints" / "act" / "mv-to-cube_v2"
MV_TO_BOWL_CKPT = ROOT / "checkpoints" / "act" / "mv-to-bowl"


class Policy:
    needs_images = True

    def reset(self, ctx: dict) -> None:
        """ctx: phase context from run_pipeline (env, target xyz/yaw, params). Scripted policies plan here."""

    def act(self, obs: dict) -> np.ndarray:
        raise NotImplementedError


# ====================================================================== scripted (works today)
class _SegmentPolicy(Policy):
    """Plays a planning.motions Segment; repeats the last action when exhausted."""
    needs_images = False

    def __init__(self):
        self.seg, self.k = None, 0

    @property
    def finished(self) -> bool:
        return self.k >= len(self.seg)

    def act(self, obs):
        a = self.seg.actions[min(self.k, len(self.seg) - 1)]
        self.k += 1
        return a


class ScriptedGraspPolicy(_SegmentPolicy):
    """motions.grasp from the step-2 pose (no yaw alignment yet): descend to hover, rotate the wrist to the cube
    yaw, descend, close, lift, hold. Privileged expert: needs the cube xy + yaw (yaw is GT for now)."""

    def reset(self, ctx):
        env, xyz, P = ctx["env"], ctx["target_xyz"], ctx["params"]
        q = env.get_joint_positions()
        self.seg = M.grasp(env, q, xyz[:2], ctx["yaw"], P, p_start=env.tcp_pose()[0], yaw_start=env.kin.yaw(q))
        self.k, self.ik_ok = 0, self.seg.ik_ok


class ScriptedPlacePolicy(_SegmentPolicy):
    """Same expert as the place demos (scripts/record_demos.py): motions.align_over to the place pose above the
    perceived bowl center (ctx target_xyz), then motions.release (settle closed, open). In the pipeline step 5
    already ends at that pose, so the align is ~a no-op there; in isolated eval it removes the start offset."""
    align_s = 1.0                                   # = record_demos.PLACE_ALIGN_S

    def reset(self, ctx):
        env, P = ctx["env"], ctx["params"]
        q = env.get_joint_positions()
        goal = env.bowl_place_pos(np.asarray(ctx["target_xyz"], float)[:2])
        al = M.align_over(env, q, env.tcp_pose()[0], goal, P, seconds=self.align_s)
        rel = M.release(env, al.q_end, P, settle_s=P.bowl_settle_s)
        self.seg = M.Segment("place", actions=al.actions + rel.actions, q_end=rel.q_end, ik_ok=al.ik_ok and rel.ik_ok)
        self.k, self.ik_ok = 0, self.seg.ik_ok


# ====================================================================== ACT (needs trained checkpoints)
class CheckpointMissing(RuntimeError):
    pass


def _ckpt_ok(p: Path) -> bool:
    return (p / "config.json").exists() and any(p.glob("*.safetensors"))


class ACTPolicyRunner(Policy):
    """LeRobot ACTPolicy from a pretrained_model dir (config.json, model.safetensors, policy_pre/postprocessor*.json).

    Runs in the `air-pnp-train` conda env (the sim .venv has no lerobot/torch).

    replan_every = None (default): LeRobot's own queue (a new chunk every n_action_steps; jumps at chunk switches).
    replan_every = k: chunk cross-fade. A new chunk is predicted every k steps; the first blend_steps actions of it are
    blended linearly into the rest of the previous chunk (new weight 1/(W+1) .. W/(W+1)), then the new chunk alone."""
    needs_images = True

    def __init__(self, path: str | Path, device: str | None = None, replan_every: int | None = None,
                 blend_steps: int = 0):
        self.path = Path(path)
        self.replan_every, self.blend_steps = replan_every, int(blend_steps)
        self._plan, self._t = None, 0
        if not _ckpt_ok(self.path):
            raise CheckpointMissing(
                f"ACT checkpoint not found: expected a LeRobot pretrained_model dir at {self.path} "
                f"(config.json + model.safetensors). Train it first, or use --policy-mode scripted.")
        try:
            import torch
            from lerobot.policies.act.modeling_act import ACTPolicy
            from lerobot.policies.factory import make_pre_post_processors
            from lerobot.policies.utils import prepare_observation_for_inference
        except ImportError as e:
            raise RuntimeError(f"lerobot/torch not importable ({e}). Run with the air-pnp-train env: "
                               f"~/miniconda3/envs/air-pnp-train/bin/python main/run_pipeline.py ...") from e
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.policy = ACTPolicy.from_pretrained(str(self.path)).to(self.device).eval()
        # the saved preprocessor pins the training-time device; move it to where the model runs
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(self.path),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}})
        self._prep = prepare_observation_for_inference
        feats = self.policy.config.input_features
        img = [f for k, f in feats.items() if k.startswith("observation.images.")]
        self.image_hw = tuple(img[0].shape[1:]) if img else None     # (H, W) the policy was trained on
        self.input_keys = set(feats)
        # relative_actions (policy/train_act.py): the policy outputs arm targets relative to the state at the chunk
        # start -> add that state back. Needs the explicit chunk path: replan_every None = LeRobot's queue, which is
        # the same as replanning every n_action_steps (no temporal ensemble), done here so the state can be added.
        meta = self.path / "air_pnp_train.json"
        self.relative = bool(json.loads(meta.read_text())["config"].get("relative_actions", False)) \
            if meta.exists() else False
        if self.relative and self.policy.config.temporal_ensemble_coeff is not None:
            raise ValueError("relative_actions with temporal ensembling is not supported")
        if self.relative and replan_every is None:
            self.replan_every = int(self.policy.config.n_action_steps)
        if replan_every is not None and not 1 <= replan_every <= self.policy.config.chunk_size:
            raise ValueError(f"replan_every must be in 1..chunk_size ({self.policy.config.chunk_size})")

    def reset(self, ctx):
        self.policy.reset()                 # clears ACT's action-chunk queue
        self._plan, self._t = None, 0

    def act(self, obs):
        frame = {k: np.ascontiguousarray(v) for k, v in obs.items() if k in self.input_keys}
        missing = self.input_keys - set(frame)
        if missing:
            raise KeyError(f"policy expects inputs {sorted(missing)} that run_pipeline did not provide")
        if self.replan_every is None:
            with self.torch.inference_mode():
                batch = self.pre(self._prep(frame, self.device))
                action = self.post(self.policy.select_action(batch))
            return action.squeeze(0).float().cpu().numpy()
        if self._t % self.replan_every == 0 or self._plan is None or len(self._plan) == 0:
            # read the state BEFORE _prep: LeRobot's prepare_observation_for_inference converts frame in place
            # (on cuda the entries become device tensors that np.asarray cannot read)
            s0 = np.array(frame["observation.state"], np.float64).reshape(-1)[:REL_DIMS] if self.relative else None
            with self.torch.inference_mode():
                batch = self.pre(self._prep(frame, self.device))
                new = self.post(self.policy.predict_action_chunk(batch))[0].float().cpu().numpy()
            if self.relative:                # back to absolute targets: + arm state at this chunk start
                new[:, :REL_DIMS] += s0
            if self._plan is not None and len(self._plan) and self.blend_steps > 0:
                w = min(self.blend_steps, len(self._plan))
                al = (np.arange(1, w + 1) / (w + 1))[:, None]
                new[:w] = (1 - al) * self._plan[:w] + al * new[:w]
            self._plan = new
        a, self._plan = self._plan[0], self._plan[1:]
        self._t += 1
        return a


class PostCloseLift(Policy):
    """Wrapper (--grasp-post-close-lift auto|on|off; auto = on only for close-only checkpoints, see post_close_lift_mode):
    runs the learned grasp policy until it has commanded the gripper closed for k_steps steps with the gripper still
    and its position in (min_grip_pos, max_grip_pos] (something between the fingers, not a near-open stall); if the
    policy re-opens, the count restarts and the policy keeps going (retry). Then it is replaced by a
    scripted lift (planning.motions.post_close_lift: P.lift_height over lift_s, closed, yaw kept, + hold_s), and holds
    the last action after that. Other attributes (policy, image_hw, replan_every, ...) are the inner policy's.
    env comes from reset(ctx["env"]) (run_pipeline) or the constructor (eval scripts, which reset with {}).
    Failed grip (closed + still, position outside that range; params.failed_grip_exit): a scripted exit instead
    (M.failed_grip_exit: open, rise 4 cm); .exit = "failed_grip" and the caller stops once .finished (run_policy
    returns not done -> the pipeline's retry; eval_chain re-runs mv-to-cube; eval_act_grasp counts a failure).
    After each episode: .handoff = None or {"step", "gripper_pos", "ik_ok"} (step = act() calls before the hand-off);
    .failed_grip = None or {"step", "gripper_pos"}."""

    def __init__(self, inner, env=None, params: M.PostCloseLiftParams | None = None, P: M.MotionParams | None = None):
        self.inner, self.env = inner, env
        self.params = params or M.PostCloseLiftParams()
        self.P = P
        self.handoff, self._seg, self._i, self._n_closed, self._t = None, None, 0, 0, 0
        self.exit, self.failed_grip = None, None

    def __getattr__(self, k):                      # only for attributes not found on the wrapper
        if k == "inner":
            raise AttributeError(k)
        return getattr(self.inner, k)

    @property
    def needs_images(self):
        return getattr(self.inner, "needs_images", True)

    @property
    def finished(self):
        if self._seg is not None:
            return self._i >= len(self._seg)
        return getattr(self.inner, "finished", True)

    def reset(self, ctx):
        self.inner.reset(ctx)
        self.env = ctx.get("env", self.env)
        self.P = ctx.get("params", self.P)
        self.handoff, self._seg, self._i, self._n_closed, self._t = None, None, 0, 0, 0
        self.exit, self.failed_grip = None, None

    def act(self, obs):
        env, c = self.env, self.params
        if self._seg is None and self._n_closed >= c.k_steps:
            g = env.get_gripper_state()
            if abs(g["velocity"]) < c.max_grip_vel and c.min_grip_pos < g["position"] <= c.max_grip_pos:
                self._seg = M.post_close_lift(env, self.P, c.lift_s, c.hold_s)
                self.handoff = {"step": self._t, "gripper_pos": float(g["position"]), "ik_ok": bool(self._seg.ik_ok)}
            elif abs(g["velocity"]) < c.max_grip_vel and c.failed_grip_exit:
                self._seg = M.failed_grip_exit(env, c.exit_open_s, c.exit_rise, c.exit_rise_s)
                self.exit = "failed_grip"         # callers stop once .finished and retry (or count a failure)
                self.failed_grip = {"step": self._t, "gripper_pos": float(g["position"])}
        if self._seg is not None:
            a = np.asarray(self._seg.actions[min(self._i, len(self._seg) - 1)], float)
            self._i += 1
        else:
            a = np.asarray(self.inner.act(obs), float)
        self._n_closed = self._n_closed + 1 if env.gripper_joint_to_cmd(a[5]) > c.cmd_closed else 0
        self._t += 1
        return a


# ACT chunk execution per policy (ACTPolicyRunner replan_every / blend_steps). replan_every None = LeRobot's queue.
# grasp: cross-fade OFF -> LeRobot queue with the checkpoint's n_action_steps (grasp_v3: 30). Was k20 W10; off per
#   the 2026-12-15 decision (the server evals of the chosen stack ran without it).
# place: off (place_v2 is relative: ACTPolicyRunner then re-plans every n_action_steps itself).
# mv / mtb (mv-to-cube_v2, mv-to-bowl; run_pipeline --mv-mode learned): queue, the checkpoints' n_action_steps (15),
#   as in scripts/eval_full_chain.py.
RUNNER_DEFAULTS = {"grasp": {"replan_every": None, "blend_steps": 0},
                   "place": {"replan_every": None, "blend_steps": 0},
                   "mv": {"replan_every": None, "blend_steps": 0},
                   "mtb": {"replan_every": None, "blend_steps": 0}}


def add_runner_args(ap):
    """--{grasp,place}-replan-every K (0 = off: LeRobot queue), --{grasp,place}-blend-steps W and
    --grasp-post-close-lift (PostCloseLift wrapper around the ACT grasp policy; default on)."""
    ap.add_argument("--grasp-post-close-lift", nargs="?", const="on", default="on", choices=["auto", "on", "off"],
                    help="ACT-grasp: scripted lift after the close (PostCloseLift). on (default; also for the "
                         "lift-recorded grasp_v3); auto = on only for a close-only checkpoint (grasp_v4+); off")
    for name, d in RUNNER_DEFAULTS.items():
        ap.add_argument(f"--{name}-replan-every", type=int, default=None,
                        help=f"ACT-{name}: predict a chunk every K steps, cross-faded (0 = off; default "
                             f"{d['replan_every'] or 0})")
        ap.add_argument(f"--{name}-blend-steps", type=int, default=None,
                        help=f"ACT-{name}: blend the first W actions of a new chunk (default {d['blend_steps']})")


def runner_opts(args) -> dict:
    """{'grasp': {...}, 'place': {...}} from add_runner_args flags + RUNNER_DEFAULTS."""
    out = {}
    for name, d in RUNNER_DEFAULTS.items():
        k = getattr(args, f"{name}_replan_every", None)
        w = getattr(args, f"{name}_blend_steps", None)
        k = d["replan_every"] if k is None else (k or None)
        out[name] = {"replan_every": k, "blend_steps": (d["blend_steps"] if w is None else w) if k else 0}
    return out


def close_only_ckpt(path) -> bool:
    """True if the grasp checkpoint was trained on close-only data (no lift recorded: grasp_v4+). From the
    checkpoint's air_pnp_train.json -> dataset -> meta/air_pnp_info.json lift_recorded; if the dataset is not on this
    machine, from its name (act_grasp_v4 or later)."""
    import json
    import re
    try:
        ds = json.loads((Path(path) / "air_pnp_train.json").read_text())["config"]["dataset"]
    except (OSError, KeyError, ValueError):
        return False
    info = ROOT / ds / "meta" / "air_pnp_info.json"
    if info.exists():
        return not json.loads(info.read_text()).get("lift_recorded", True)
    m = re.search(r"act_grasp_v(\d+)", ds)
    return bool(m and int(m.group(1)) >= 4)


def post_close_lift_mode(mode, grasp_ckpt) -> M.PostCloseLiftParams | None:
    """auto|on|off (or bool) + checkpoint -> PostCloseLift params, or None = no wrapper.
    auto = on for close-only checkpoints only. Close-only checkpoints get the M.CLOSE_ONLY overrides (k_steps 10)."""
    mode = {True: "on", False: "off", None: "auto"}.get(mode, mode)
    close_only = close_only_ckpt(grasp_ckpt) if grasp_ckpt else False
    if mode == "off" or (mode == "auto" and not close_only):
        return None
    return M.PostCloseLiftParams(**(M.CLOSE_ONLY if close_only else {}))


def make_policies(mode: str, grasp_ckpt=None, place_ckpt=None, runner=None, post_close_lift="auto"):
    """Returns (grasp_policy, place_policy). act mode fails loudly if a checkpoint is missing (no fallback).
    grasp_ckpt / place_ckpt override the default checkpoint dirs (e.g. for evaluation).
    runner: {'grasp': {replan_every, blend_steps}, 'place': {...}} (default RUNNER_DEFAULTS).
    post_close_lift: auto|on|off (bool ok) -> PostCloseLift around the ACT grasp policy (post_close_lift_mode;
    ignored for scripted)."""
    runner = runner or RUNNER_DEFAULTS
    if mode == "scripted":
        return ScriptedGraspPolicy(), ScriptedPlacePolicy()
    if mode == "act":
        g = Path(grasp_ckpt) if grasp_ckpt else GRASP_CKPT
        pl = Path(place_ckpt) if place_ckpt else PLACE_CKPT
        missing = [str(p) for p in (g, pl) if not _ckpt_ok(p)]
        if missing:
            raise CheckpointMissing("ACT checkpoint(s) not found. Expected LeRobot pretrained_model dirs "
                                    "(config.json + model.safetensors) at: " + ", ".join(missing)
                                    + ". Train them first, or use --policy-mode scripted.")
        gp = ACTPolicyRunner(g, **runner["grasp"])
        prm = post_close_lift_mode(post_close_lift, g)
        return (PostCloseLift(gp, params=prm) if prm else gp), ACTPolicyRunner(pl, **runner["place"])
    raise ValueError(f"unknown policy mode {mode!r}")


def make_mv_policies(mode: str, mv_ckpt=None, mtb_ckpt=None, runner=None):
    """Returns (mv_to_cube_policy, mv_to_bowl_policy) for run_pipeline steps 2 / 5: ACTPolicyRunners for
    mode "learned" (default checkpoints MV_TO_CUBE_CKPT / MV_TO_BOWL_CKPT; fails loudly if missing), (None, None) for
    "scripted" (the planned moves)."""
    if mode == "scripted":
        return None, None
    if mode != "learned":
        raise ValueError(f"unknown mv mode {mode!r}")
    runner = runner or RUNNER_DEFAULTS
    m = Path(mv_ckpt) if mv_ckpt else MV_TO_CUBE_CKPT
    b = Path(mtb_ckpt) if mtb_ckpt else MV_TO_BOWL_CKPT
    missing = [str(p) for p in (m, b) if not _ckpt_ok(p)]
    if missing:
        raise CheckpointMissing("mv checkpoint(s) not found: " + ", ".join(missing) + ". Use --mv-mode scripted.")
    return (ACTPolicyRunner(m, **runner.get("mv", RUNNER_DEFAULTS["mv"])),
            ACTPolicyRunner(b, **runner.get("mtb", RUNNER_DEFAULTS["mtb"])))
