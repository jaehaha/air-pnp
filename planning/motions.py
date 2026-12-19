"""Reusable grasp / place motion generators (flow.md steps 2, 3, 5, 6) shared by scripted_pick, main/ and the
ACT demo recorder.

Every generator returns a Segment: a list of actions in the env/ACT layout
    action = [5 arm joint targets (rad), gripper joint target (robot.gripper_open 1.0 .. gripper_closed 0.0)]
plus the planned end joints and an IK flag. Nothing is executed here; run_segment() steps the env.

    seg = approach(env, q0, cube_xy, yaw)               # step 2: above the cube (pre-grasp), gripper partly open
    seg = grasp(env, seg.q_end, cube_xy, yaw)           # step 3: descend (+ align yaw) -> close -> lift -> hold
    seg = move_above_bowl(env, q, bowl_xy, yaw)         # step 5: above the bowl, gripper closed
    seg = release(env, q)                               # step 6: open the gripper (+ settle)
    seg = go_home(env, q)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .trajectory import cartesian_line, equivalent_yaw, min_jerk


@dataclass
class MotionParams:
    pregrasp_height: float = 0.06    # TCP above the cube top at pre-grasp [m]
    grasp_dz: float = 0.008          # TCP above the cube center at grasp (fingertips ~3 mm above the table)
    lift_height: float = 0.06        # lift after the grasp [m]
    hover_dz: float = 0.02           # align-yaw height above the grasp pose (grasp with yaw_start) [m]
    approach_s: float = 1.2
    approach_settle_s: float = 0.3
    descend_s: float = 1.0
    align_s: float = 0.6
    pre_close_s: float = 0.2
    close_s: float = 0.8
    lift_s: float = 0.8
    lift_hold_s: float = 0.3
    to_bowl_s: float = 1.5
    bowl_settle_s: float = 0.3
    release_s: float = 0.8
    home_s: float = 1.0
    home_settle_s: float = 0.3


@dataclass
class Segment:
    name: str
    actions: list = field(default_factory=list)       # (6,) arrays
    q_end: np.ndarray | None = None                   # planned arm joints at the end
    ik_ok: bool = True
    phases: list = field(default_factory=list)        # (phase name, first action index)

    def add(self, phase: str, qs, grip: float):
        self.phases.append((phase, len(self.actions)))
        for q in np.atleast_2d(qs):
            self.actions.append(np.append(q, grip))
        self.q_end = np.asarray(np.atleast_2d(qs)[-1], float)

    def hold(self, phase: str, q, grip: float, seconds: float, dt: float):
        n = steps(seconds, dt)
        if n > 0:
            self.add(phase, np.repeat(np.asarray(q, float)[None], n, 0), grip)

    def __len__(self):
        return len(self.actions)


def steps(seconds: float, dt: float) -> int:
    return int(round(seconds / dt))


def pregrasp_pos(env, xy, P: MotionParams | None = None) -> np.ndarray:
    P = P or MotionParams()
    return np.array([xy[0], xy[1], env.cfg.cubes.size + P.pregrasp_height])


def grasp_pos(env, xy, P: MotionParams | None = None) -> np.ndarray:
    P = P or MotionParams()
    return np.array([xy[0], xy[1], env.cfg.cubes.size / 2 + P.grasp_dz])


def neutral_q(env, p) -> np.ndarray:
    """Arm joints for TCP target p with the gripper down and the wrist roll at exactly 0."""
    r = env.ik(p)                                  # gripper down, roll free
    q = np.array(r.q, float)
    q[4] = 0.0                                     # roll is about the (vertical) approach axis: TCP stays at p
    return q


def neutral_yaw(env, p) -> float:
    """Gripper yaw with the wrist roll at 0 for a TCP target p (no yaw alignment, flow.md step 2)."""
    return env.kin.yaw(neutral_q(env, p))


def square_yaw(yaw: float, ref: float) -> float:
    """Square-cube symmetry: yaw, yaw +- 90 deg, ... are the same grasp. Returns the equivalent closest to ref,
    i.e. ref + (yaw - ref wrapped into [-45, 45) deg): the wrist never rotates more than 45 deg, and the rotation is
    a smooth function of the cube orientation relative to the gripper (jumps only at exactly +-45 deg)."""
    return float(ref + ((yaw - ref + np.pi / 4) % (np.pi / 2) - np.pi / 4))


def approach(env, q_start, xy, yaw: float | None, P: MotionParams | None = None,
             p_target=None) -> Segment:
    """Joint-space min-jerk move to the pre-grasp pose (or p_target) + settle; gripper at the pre-grasp opening.
    yaw None = neutral wrist roll (no alignment)."""
    P = P or MotionParams()
    dt = env.control_dt
    p = pregrasp_pos(env, xy, P) if p_target is None else np.asarray(p_target, float)
    if yaw is None:
        yaw = neutral_yaw(env, p)
    r = env.ik(p, yaw=yaw)
    seg = Segment("approach", ik_ok=bool(r.success))
    seg.add("move", min_jerk(q_start, r.q, steps(P.approach_s, dt)), env.grip_pregrasp)
    seg.hold("settle", r.q, env.grip_pregrasp, P.approach_settle_s, dt)
    seg.q_end, seg.p_end, seg.yaw = np.asarray(r.q, float), p, yaw
    return seg


def grasp(env, q_start, xy, yaw: float, P: MotionParams | None = None, p_start=None,
          yaw_start: float | None = None) -> Segment:
    """Descend -> (align yaw) -> close -> lift -> hold, all Cartesian straight lines with the gripper down.

    p_start: current TCP target (default: the pre-grasp pose above xy).
    yaw_start: current gripper yaw. None = already aligned (scripted_pick): one straight descent at `yaw`.
               Given (ACT-grasp demos): descend to hover_dz above the grasp pose keeping yaw_start, rotate the
               wrist to `yaw` there, then descend the rest."""
    P = P or MotionParams()
    dt = env.control_dt
    p0 = pregrasp_pos(env, xy, P) if p_start is None else np.asarray(p_start, float)
    pg = grasp_pos(env, xy, P)
    seg = Segment("grasp")
    pre, closed = env.grip_pregrasp, env.grip_closed
    if yaw_start is None:
        path, ok = cartesian_line(env.kin, q_start, p0, pg, steps(P.descend_s, dt), yaw=yaw)
        seg.ik_ok &= bool(ok)
        seg.add("descend", path, pre)
    else:
        yaw = square_yaw(yaw, yaw_start)           # rotate <= 45 deg (square cube; was mod 180 = up to 90 deg)
        ph = pg + [0, 0, P.hover_dz]
        path, ok = cartesian_line(env.kin, q_start, p0, ph, steps(P.descend_s, dt), yaw=yaw_start)
        seg.ik_ok &= bool(ok)
        seg.add("descend", path, pre)
        path, ok = cartesian_line(env.kin, seg.q_end, ph, ph, steps(P.align_s, dt), yaw=yaw_start, yaw_goal=yaw)
        seg.ik_ok &= bool(ok)
        seg.add("align", path, pre)
        path, ok = cartesian_line(env.kin, seg.q_end, ph, pg, steps(0.5 * P.descend_s, dt), yaw=yaw)
        seg.ik_ok &= bool(ok)
        seg.add("descend_final", path, pre)
    q = seg.q_end
    seg.hold("pre_close", q, pre, P.pre_close_s, dt)
    seg.hold("close", q, closed, P.close_s, dt)
    pl = pg + [0, 0, P.lift_height]
    path, ok = cartesian_line(env.kin, q, pg, pl, steps(P.lift_s, dt), yaw=yaw)
    seg.ik_ok &= bool(ok)
    seg.add("lift", path, closed)
    seg.hold("lift_hold", seg.q_end, closed, P.lift_hold_s, dt)
    seg.p_end = pl
    return seg


@dataclass
class GraspTiming:
    """Phase durations [s] of grasp_from_hover (sampled per episode by the demo recorder)."""
    pre_hold_s: float = 0.0
    descend_s: float = 1.0
    descend_final_s: float = 0.5
    pre_close_s: float = 0.2
    close_s: float = 0.8
    lift_s: float = 0.8
    lift_hold_s: float = 0.3


def grasp_from_hover(env, q_start, xy, yaw: float, P: MotionParams | None = None, p_start=None,
                     T: GraspTiming | None = None) -> Segment:
    """Grasp from a hover pose (the mv-to-cube end pose): optional hold -> descend to hover_dz above the grasp pose
    while rotating the wrist to the cube yaw (square-equivalent closest to the start yaw, <= 45 deg) -> descend the
    rest at that yaw -> close -> lift -> hold. Straight Cartesian lines, gripper down."""
    P = P or MotionParams()
    T = T or GraspTiming()
    dt = env.control_dt
    q_start = np.asarray(q_start, float)
    p0 = env.kin.fk(q_start)[0] if p_start is None else np.asarray(p_start, float)
    yaw0 = env.kin.yaw(q_start)
    yaw = square_yaw(yaw, yaw0)
    pg = grasp_pos(env, xy, P)
    ph = pg + [0, 0, P.hover_dz]
    pre, closed = env.grip_pregrasp, env.grip_closed
    seg = Segment("grasp")
    seg.hold("pre_hold", q_start, pre, T.pre_hold_s, dt)
    path, ok = cartesian_line(env.kin, q_start, p0, ph, steps(T.descend_s, dt), yaw=yaw0, yaw_goal=yaw)
    seg.ik_ok &= bool(ok)
    seg.add("descend", path, pre)
    path, ok = cartesian_line(env.kin, seg.q_end, ph, pg, steps(T.descend_final_s, dt), yaw=yaw)
    seg.ik_ok &= bool(ok)
    seg.add("descend_final", path, pre)
    q = seg.q_end
    seg.hold("pre_close", q, pre, T.pre_close_s, dt)
    seg.hold("close", q, closed, T.close_s, dt)
    pl = pg + [0, 0, P.lift_height]
    path, ok = cartesian_line(env.kin, q, pg, pl, steps(T.lift_s, dt), yaw=yaw)
    seg.ik_ok &= bool(ok)
    seg.add("lift", path, closed)
    seg.hold("lift_hold", seg.q_end, closed, T.lift_hold_s, dt)
    seg.p_end, seg.yaw = pl, yaw
    return seg


@dataclass
class PostCloseLiftParams:
    """Opt-in runtime hand-off after a learned grasp's close (main/policies.PostCloseLift): once the policy has
    commanded the gripper closed (cmd > cmd_closed) for k_steps consecutive steps, the gripper is still
    (|velocity| < max_grip_vel) and something is between the fingers (joint position > min_grip_pos; empty = ~0),
    a scripted lift replaces the policy (post_close_lift). Diagnosis: grasp_v3 closes, then often never starts the lift.
    max_grip_pos: no hand-off on a near-open stall (fingers on the cube instead of around it). Server evals of v3 + lift
    (1000 hand-offs): <= 0.55 lifted 96-100 %, the 3 hand-offs above it 1/3 (face grasp ~0.27, diagonal ~0.45-0.5).
    k_steps 20: v1-v3 hold ~20 closed frames before their lift; close-only data (grasp_v4) records the whole close
    phase (21-30 closed frames), so 20 stays inside the data. CLOSE_ONLY = overrides for close-only policies (none).
    failed_grip_exit: same trigger but the position is outside (min_grip_pos, max_grip_pos] (closed on nothing, or a
    near-open stall) -> scripted exit instead (failed_grip_exit: open to the pre-grasp opening, rise exit_rise); the
    caller then retries (chain: mv-to-cube again; pipeline: its retry; isolated grasp eval: counted as a failure)."""
    k_steps: int = 20
    cmd_closed: float = 0.9
    max_grip_vel: float = 0.05
    min_grip_pos: float = 0.15
    max_grip_pos: float = 0.55
    lift_s: float = 0.8
    hold_s: float = 0.3
    failed_grip_exit: bool = True
    exit_open_s: float = 0.3
    exit_rise: float = 0.04
    exit_rise_s: float = 0.5


CLOSE_ONLY: dict = {}              # PostCloseLiftParams overrides for close-only grasp policies (grasp_v4+)


def post_close_lift(env, P: MotionParams | None = None, lift_s: float = 0.8, hold_s: float = 0.3) -> Segment:
    """From the current state: Cartesian straight lift by P.lift_height over lift_s (gripper closed, gripper down,
    current yaw kept), then hold hold_s."""
    P = P or MotionParams()
    dt = env.control_dt
    q = env.get_joint_positions()
    p = env.tcp_pose()[0]
    path, ok = cartesian_line(env.kin, q, p, p + [0, 0, P.lift_height], steps(lift_s, dt), yaw=env.kin.yaw(q))
    seg = Segment("post_close_lift", ik_ok=bool(ok))
    seg.add("lift", path, env.grip_closed)
    seg.hold("lift_hold", seg.q_end, env.grip_closed, hold_s, dt)
    seg.p_end = p + [0, 0, P.lift_height]
    return seg


def failed_grip_exit(env, open_s: float = 0.3, rise: float = 0.04, rise_s: float = 0.5) -> Segment:
    """From the current state: open to the pre-grasp opening in place (open_s), then a Cartesian straight rise by
    `rise` (gripper down, current yaw kept)."""
    dt = env.control_dt
    q = env.get_joint_positions()
    p = env.tcp_pose()[0]
    seg = Segment("failed_grip_exit")
    seg.hold("open", q, env.grip_pregrasp, open_s, dt)
    path, ok = cartesian_line(env.kin, q, p, p + [0, 0, rise], steps(rise_s, dt), yaw=env.kin.yaw(q))
    seg.ik_ok = bool(ok)
    seg.add("rise", path, env.grip_pregrasp)
    seg.p_end = p + [0, 0, rise]
    return seg


def move_above_bowl(env, q_start, bowl_xy, yaw: float | None, P: MotionParams | None = None,
                    p_target=None) -> Segment:
    """Coarse joint-space move to the place pose above the bowl (env.bowl_place_pos), gripper closed.
    Tries the given yaw first, then a free wrist roll (the held cube's roll doesn't matter here)."""
    P = P or MotionParams()
    dt = env.control_dt
    p = env.bowl_place_pos(bowl_xy) if p_target is None else np.asarray(p_target, float)
    r = env.ik(p, yaw=yaw) if yaw is not None else env.ik(p)
    if not r.success and yaw is not None:
        r = env.ik(p)
    seg = Segment("to_bowl", ik_ok=bool(r.success))
    seg.add("move", min_jerk(q_start, r.q, steps(P.to_bowl_s, dt)), env.grip_closed)
    seg.hold("settle", r.q, env.grip_closed, P.bowl_settle_s, dt)
    seg.q_end, seg.p_end = np.asarray(r.q, float), p
    return seg


def align_over(env, q_start, p_start, p_goal, P: MotionParams | None = None, seconds: float = 1.0,
               grip: float | None = None) -> Segment:
    """Cartesian straight move (gripper down, wrist roll kept) e.g. to center the held cube over the bowl."""
    P = P or MotionParams()
    yaw = env.kin.yaw(q_start)
    path, ok = cartesian_line(env.kin, q_start, p_start, p_goal, steps(seconds, env.control_dt), yaw=yaw)
    seg = Segment("align", ik_ok=bool(ok))
    seg.add("align", path, env.grip_closed if grip is None else grip)
    seg.p_end = np.asarray(p_goal, float)
    return seg


def release(env, q, P: MotionParams | None = None, settle_s: float = 0.0) -> Segment:
    """(Optionally hold closed for settle_s, then) open the gripper in place for release_s."""
    P = P or MotionParams()
    dt = env.control_dt
    seg = Segment("release")
    seg.hold("settle", q, env.grip_closed, settle_s, dt)
    seg.hold("open", q, env.grip_open, P.release_s, dt)
    seg.q_end = np.asarray(q, float)
    return seg


def go_home(env, q_start, P: MotionParams | None = None) -> Segment:
    P = P or MotionParams()
    dt = env.control_dt
    seg = Segment("home")
    seg.add("move", min_jerk(q_start, env.home_q, steps(P.home_s, dt)), env.grip_pregrasp)
    seg.hold("settle", env.home_q, env.grip_pregrasp, P.home_settle_s, dt)
    return seg


def run_segment(env, seg: Segment, on_step=None) -> None:
    """Execute a segment: env.step(action) for every action; on_step(action) after each step (recording)."""
    for a in seg.actions:
        env.step(a)
        if on_step is not None:
            on_step(a)
