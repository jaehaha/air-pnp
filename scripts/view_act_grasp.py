"""Watch an ACT-grasp rollout in the interactive MuJoCo viewer, paused at the gripper close.

    cd <repo root>
    TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python scripts/view_act_grasp.py --list
    TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python scripts/view_act_grasp.py            # 1st failure
    TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python scripts/view_act_grasp.py --seed 100005 --slow 3

Episode = scripts/eval_act_grasp.py (imported, not modified): same setup (perceived target, demo start offset,
teleported arm), same mask sources (GTMasks / MaskTracker via its Measured wrapper, HiresObs for --hires), same close
measure (first gripper cmd > 0.75) and success check. --masks / --n-action-steps / --hires default to the settings in
the rows.jsonl run's summary.json, so the replay matches the logged episode (sim + policy are deterministic up to GPU
numerics; the logged close dxy/yaw is printed next to the replay's).

Viewer (mujoco.viewer passive window; the sim is stepped here at 30 Hz real time x --slow):
  SPACE        pause / resume (auto-pauses at the gripper close and at the end; --no-pause disables the close stop)
  RIGHT arrow  while paused: one control step
  mouse        orbit / pan / zoom as usual; close the window to quit
Markers: green sphere = GT cube center, green bar = GT cube grasp direction (the cube face normal the fingers should
close along, nearest to the gripper's), white sphere = TCP, white bar = gripper closing axis, blue dots = TCP path of
the ACT chunk being executed (FK of the predicted joint targets), light blue = rest of the chunk (not executed),
orange sphere = predicted TCP at the chunk's predicted close (the policy's grasp "target") when the chunk contains one.
Bottom-left inset: the 4 policy inputs (overview | wrist over overview mask | wrist mask) as fed to the policy.

--headless runs the same loop without a window (for checks); prints the same numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import eval_act_grasp as E          # sets MUJOCO_GL=egl (offscreen policy renders) unless already set; adds paths

import mujoco
import numpy as np

RD, rp, M = E.RD, E.rp, E.M
DEFAULT_ROWS = ROOT / "outputs/eval/stage1_grasp/rt_n30/rows.jsonl"


# ====================================================================== rows
def load_rows(path: Path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    summ = path.parent / "summary.json"
    return rows, (json.loads(summ.read_text()) if summ.exists() else {})


def list_rows(rows, summ, path):
    print(f"{path}  (ckpt {summ.get('ckpt')}, masks {summ.get('masks')}, n_action_steps {summ.get('n_action_steps')}, "
          f"hires {summ.get('hires', False)})")
    for kind, sel in (("FAIL", lambda r: not r["ok"]), ("OK", lambda r: r["ok"])):
        rs = [r for r in rows if "skip" not in r and sel(r)]
        print(f"\n{kind} ({len(rs)}):")
        for r in rs:
            c = r.get("close") or {}
            print(f"  {r['seed']}  {r['color']:7s} {r['category']:40s} close@{c.get('step')}  "
                  f"dxy {c.get('dxy_cm', float('nan')):.2f} cm  dz {c.get('dz_cm', float('nan')):+.2f} cm  "
                  f"yaw {c.get('yaw_err_deg', float('nan')):5.1f} deg  start off {r['start_offset_cm']}")
    sk = [r["seed"] for r in rows if "skip" in r]
    if sk:
        print(f"\nskipped: {sk}")


# ====================================================================== chunk capture
class ChunkSpy:
    """Captures every action chunk ACT predicts (unnormalized, (chunk, 6)) by wrapping predict_action_chunk."""

    def __init__(self, runner):
        self.runner, self.chunk, self.k0 = runner, None, 0
        pol = runner.policy
        orig = pol.predict_action_chunk

        def wrapped(batch, *a, **kw):
            out = orig(batch, *a, **kw)
            self.chunk = runner.post(out[0].clone()).float().cpu().numpy()   # (chunk_size, 6), env units; copy: never touch the queue
            self.new = True
            return out

        pol.predict_action_chunk = wrapped
        self.new = False


def yaw_err_deg(gripper_yaw, cube_yaw):     # same 90-deg-symmetric error as eval_act_grasp
    return float(np.degrees(abs(((gripper_yaw - cube_yaw) + np.pi / 4) % (np.pi / 2) - np.pi / 4)))


# ====================================================================== markers
def _geom(scn, gtype, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        (np.eye(3) if mat is None else mat).flatten(), np.asarray(rgba, np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1
    return g


def _bar(scn, p, d, half, width, rgba):
    g = _geom(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [width, 0, 0], p, rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(p - half * d, float),
                             np.asarray(p + half * d, float))


def draw_markers(scn, env, cid, kin, chunk_tcp, k_exec, n_exec, pred_close):
    scn.ngeom = 0
    sph = mujoco.mjtGeom.mjGEOM_SPHERE
    cube = env.cube_pose(cid)
    tcp, R = env.tcp_pose()
    c_ax = R @ kin.c_loc
    c_ax = np.array([c_ax[0], c_ax[1], 0.0]) / (np.linalg.norm(c_ax[:2]) + 1e-9)
    # cube face normal nearest to the gripper closing axis (cube is 90-deg symmetric)
    ang = cube["yaw"] + np.pi / 2 * np.round(((np.arctan2(c_ax[1], c_ax[0]) - cube["yaw"])) / (np.pi / 2))
    cube_ax = np.array([np.cos(ang), np.sin(ang), 0.0])
    top = cube["pos"] + np.array([0, 0, env.cfg.cubes.size / 2 + 0.002])
    _geom(scn, sph, [0.004, 0, 0], cube["pos"], [0.1, 0.9, 0.2, 0.9])
    _bar(scn, top, cube_ax, 0.022, 0.0012, [0.1, 0.9, 0.2, 0.9])
    _geom(scn, sph, [0.004, 0, 0], tcp, [1, 1, 1, 0.9])
    _bar(scn, tcp, c_ax, 0.022, 0.0012, [1, 1, 1, 0.9])
    if chunk_tcp is not None:
        for i, p in enumerate(chunk_tcp):
            if i < k_exec:
                continue                                         # already executed
            rgba = [0.15, 0.45, 1.0, 0.9] if i < n_exec else [0.55, 0.8, 1.0, 0.45]
            _geom(scn, sph, [0.0018, 0, 0], p, rgba)
    if pred_close is not None:
        _geom(scn, sph, [0.005, 0, 0], pred_close, [1.0, 0.55, 0.0, 0.95])


def inset(masks, h=150):
    """2x2 grid of the last policy inputs, resized to height 2h (nearest, no cv2 GUI needed)."""
    if masks.last is None:
        return None
    g = E.frame_of(masks)
    H, W = g.shape[:2]
    w = int(round(2 * h * W / H))
    yi = (np.arange(2 * h) * H / (2 * h)).astype(int)
    xi = (np.arange(w) * W / w).astype(int)
    return np.ascontiguousarray(g[yi][:, xi])


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    E.add_config_args(ap)
    ap.add_argument("--rows", default=str(DEFAULT_ROWS), help="eval_act_grasp rows.jsonl (seed list + logged close)")
    ap.add_argument("--list", action="store_true", help="print failure / success seeds of --rows and exit")
    ap.add_argument("--seed", type=int, help="default: first failure seed in --rows")
    ap.add_argument("--ckpt", help="default: the --rows run's ckpt, else checkpoints/act/grasp")
    ap.add_argument("--masks", choices=["runtime", "gt"], help="default: the --rows run's")
    ap.add_argument("--n-action-steps", type=int, help="default: the --rows run's, else the checkpoint's")
    ap.add_argument("--hires", action="store_true", default=None, help="default: the --rows run's")
    ap.add_argument("--xy-scale", type=float, help="default: the --rows run's (1)")
    ap.add_argument("--z-shift", type=float, help="default: the --rows run's (0)")
    ap.add_argument("--timeout-s", type=float, default=8.0)
    ap.add_argument("--slow", type=float, default=1.0, help="slow-motion factor (2 = half speed)")
    ap.add_argument("--no-pause", action="store_true", help="do not stop at the gripper close")
    ap.add_argument("--no-inputs", action="store_true", help="no policy-input inset")
    ap.add_argument("--headless", action="store_true", help="no window (checks)")
    args = ap.parse_args()

    rows_path = Path(args.rows)
    rows, summ = load_rows(rows_path) if rows_path.exists() else ([], {})
    if args.list:
        if not rows:
            sys.exit(f"no rows at {rows_path}")
        list_rows(rows, summ, rows_path)
        return
    if args.seed is None:
        fails = [r["seed"] for r in rows if "skip" not in r and not r["ok"]]
        if not fails:
            sys.exit(f"--seed not given and no failure in {rows_path}")
        args.seed = fails[0]
    logged = next((r for r in rows if r["seed"] == args.seed), None)
    args.ckpt = args.ckpt or summ.get("ckpt") or str(ROOT / "checkpoints/act/grasp")
    args.masks = args.masks or summ.get("masks", "runtime")
    args.hires = bool(summ.get("hires", False)) if args.hires is None else args.hires
    args.xy_scale = summ.get("xy_scale", 1.0) if args.xy_scale is None else args.xy_scale
    args.z_shift = summ.get("z_shift", 0.0) if args.z_shift is None else args.z_shift

    cfg = E.config_from_args(args)
    cfg.render_obs = False
    env = E.PickPlaceEnv(cfg)
    finder = E.TargetFinder(env)
    pol = E.ACTPolicyRunner(args.ckpt)
    args.n_action_steps = args.n_action_steps or summ.get("n_action_steps") or pol.policy.config.n_action_steps
    spy = ChunkSpy(pol)
    kin = env.kin

    # ---------------- setup: identical to eval_act_grasp.episode (same rng draws, same order)
    seed = args.seed
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    tgt = RD.pick_target(env, finder, rng)
    if tgt is None:
        sys.exit(f"seed {seed}: no reachable target (skipped in eval too)")
    color, xyz, gt = tgt
    res = finder.find(env.render("overview"), color)
    P = rp.P
    off = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(-0.01, 0.01)])
    off[:2] *= args.xy_scale
    off[2] += args.z_shift
    p_start = M.pregrasp_pos(env, xyz[:2], P) + off
    r = env.ik(p_start, yaw=M.neutral_yaw(env, p_start))
    if not r.success:
        sys.exit(f"seed {seed}: no IK for the offset start pose (skipped in eval too)")
    RD.teleport_arm(env, seed, r.q)
    cid = gt["id"]
    size = (env.cfg.render.width, env.cfg.render.height) if args.hires else rp._size(pol)
    build = E.HiresObs(env, pol.image_hw) if args.hires else (lambda e, p, m: rp.build_obs(e, p, m))
    if args.masks == "runtime":
        inner = E.MaskTracker(env, size)
        inner.set_cube(res["mask"], res["xyz"], float(gt["yaw"]), cid, color)
    else:
        inner = E.GTMasks(env, cid, size)
    masks = E.Measured(inner, env, cid, size, measure=False)
    pol.policy.config.n_action_steps = args.n_action_steps
    pol.reset({})
    z_lifted = M.grasp_pos(env, xyz[:2], P)[2] + 0.8 * P.lift_height
    p_cube = gt["pos"].copy()
    z_grasp_gt = p_cube[2] + P.grasp_dz

    print(f"seed {seed}: {color} cube id {cid}, start offset {np.round(off * 100, 2)} cm, masks {args.masks}, "
          f"n_action_steps {args.n_action_steps}, hires {args.hires}, ckpt {args.ckpt}")
    if logged:
        lc = logged.get("close") or {}
        print(f"logged ({rows_path.parent.name}): {logged['category']}, close@{lc.get('step')} "
              f"dxy {lc.get('dxy_cm', float('nan')):.2f} cm, dz {lc.get('dz_cm', float('nan')):+.2f} cm, "
              f"yaw {lc.get('yaw_err_deg', float('nan')):.1f} deg")

    # ---------------- viewer
    state = {"paused": False, "step_once": False}
    viewer = None
    if not args.headless:
        from mujoco import viewer as mjviewer

        def on_key(key):
            if key == 32:                                   # SPACE
                state["paused"] = not state["paused"]
                print("paused" if state["paused"] else "resumed", flush=True)
            elif key == 262 and state["paused"]:            # RIGHT arrow
                state["step_once"] = True

        viewer = mjviewer.launch_passive(env.model, env.data, key_callback=on_key)
        with viewer.lock():
            viewer.cam.lookat[:] = p_cube
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.35, 135.0, -35.0
        print("viewer: SPACE pause/resume, RIGHT arrow = one step while paused, close the window to quit")

    import contextlib
    test_scn = mujoco.MjvScene(env.model, maxgeom=1000) if viewer is None else None   # headless: same draw code

    def refresh(status):
        if viewer is None and not args.headless:
            return
        with (viewer.lock() if viewer is not None else contextlib.nullcontext()):
            scn = viewer.user_scn if viewer is not None else test_scn
            ch = spy.chunk
            chunk_tcp, pred_close = None, None
            if ch is not None:
                chunk_tcp = np.array([kin.fk(a[:5])[0] for a in ch])
                cmds = np.array([env.gripper_joint_to_cmd(a[5]) for a in ch])
                i = np.argmax(cmds > 0.75) if (cmds > 0.75).any() else None
                pred_close = chunk_tcp[i] if i is not None else None
            draw_markers(scn, env, cid, kin, chunk_tcp, spy.k, args.n_action_steps, pred_close)
            if viewer is None:
                status["ngeom"], status["inset"] = scn.ngeom, (None if args.no_inputs else inset(masks))
                return
            viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               "seed\nstep\nstatus", f"{seed} ({color})\n{status['t']}\n{status['msg']}")])
            if not args.no_inputs:
                im = inset(masks)
                if im is not None:
                    viewer.set_images((mujoco.MjrRect(0, 0, im.shape[1], im.shape[0]), im))
        viewer.sync()

    def wait_while_paused(status):
        while viewer is not None and viewer.is_running() and state["paused"] and not state["step_once"]:
            refresh(status)
            time.sleep(1 / 30)
        state["step_once"] = False

    # ---------------- rollout (loop body = eval_act_grasp.episode)
    close, streak, done = None, 0, False
    dt = env.control_dt * args.slow
    status = {"t": 0, "msg": "running"}
    spy.k = 0
    t_wall = time.perf_counter()
    for t in range(env.steps(args.timeout_s)):
        if viewer is not None and not viewer.is_running():
            print("viewer closed")
            return
        t0 = time.perf_counter()
        a = np.asarray(pol.act(build(env, pol, masks)), float)
        if spy.new:
            spy.new, spy.k = False, 0
        spy.k += 1                                          # chunk index of the next action
        env.step(a)
        cmd = env.gripper_joint_to_cmd(a[5])
        if cmd > 0.9 and args.masks == "runtime":
            inner.on_close()
            masks.closed = True
        status["t"] = t
        if close is None and cmd > 0.75:
            tcp = env.tcp_pose()[0]
            close = {"step": t, "dz_cm": float((tcp[2] - z_grasp_gt) * 100),
                     "dxy_cm": float(np.linalg.norm(tcp[:2] - p_cube[:2]) * 100),
                     "yaw_err_deg": yaw_err_deg(kin.yaw(env.get_joint_positions()), gt["yaw"])}
            d = (tcp[:2] - p_cube[:2]) * 100
            msg = (f"CLOSE at step {t}: dxy {close['dxy_cm']:.2f} cm (dx {d[0]:+.2f}, dy {d[1]:+.2f}), "
                   f"dz {close['dz_cm']:+.2f} cm, yaw err {close['yaw_err_deg']:.1f} deg")
            print(msg, flush=True)
            status["msg"] = msg
            if not args.no_pause and viewer is not None:
                state["paused"] = True
                print("paused at the close: orbit to inspect, SPACE to continue", flush=True)
        refresh(status)
        wait_while_paused(status)
        ok_now = env.tcp_pose()[0][2] > z_lifted and cmd > 0.9 and abs(env.get_gripper_state()["velocity"]) < 0.05
        streak = streak + 1 if ok_now else 0
        if streak >= env.steps(env.cfg.pipeline.done_hold_s):
            done = True
            break
        if viewer is not None and not state["paused"]:
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

    lifted = bool(env.cube_pose(cid)["pos"][2] > env.cfg.cubes.size / 2 + 0.03)
    check = bool(env.grasp_check())
    ok = bool(done and lifted and check)
    cat = ("ok" if ok else "never closed" if close is None else "closed, not lifted (missed / dropped)" if not lifted
           else "lifted, done condition not met (timeout)" if not done else "grasp_check failed")
    status["msg"] = f"END: {cat} ({t + 1} steps)"
    print(f"result: {cat}, {t + 1} steps, {(t + 1) / (time.perf_counter() - t_wall):.1f} steps/s wall", flush=True)
    if logged:
        same_setup = args.masks == summ.get("masks") and args.n_action_steps == summ.get("n_action_steps")
        print(f"logged: {logged['category']}, {logged['steps']} steps -> "
              f"{'same outcome' if logged['category'] == cat else 'DIFFERENT outcome'}"
              + ("" if same_setup else " (note: masks / n_action_steps differ from the logged run)")
              + "  [replays are not bit-exact: GPU numerics move the close by ~0.3 cm run to run]")
    if viewer is None:
        im = status.get("inset")
        print(f"[headless check] markers drawn: {status.get('ngeom')} geoms, inset "
              f"{None if im is None else im.shape}")
    if viewer is not None:
        print("episode over; close the window to quit", flush=True)
        while viewer.is_running():
            refresh(status)
            time.sleep(1 / 30)


if __name__ == "__main__":
    main()
