"""RealEnv: the PickPlaceEnv interface that main/ and framework/ use, on real hardware (no MuJoCo).

What the pipeline reads / writes, and where it comes from here:
  step(action)                 [5 arm rad, gripper joint (1 open .. 0 closed)] -> safety filter -> motors, paced to
                               the control rate (cfg.sim.control_hz = the training fps)
  get_joint_positions / _velocities, get_gripper_state, grasp_check     measured (motor bus), sim units
  render(cam, w, h)            camera frame (undistorted if calibrated), resized like the sim renders
  camera_intrinsics / _extrinsics, _ov_K / _ov_T, overview_cam_pos      configs/real.yaml calibration
                                                                         (wrist: FK of the measured joints)
  kin, fk, tcp_pose, ik, reach  framework.real.kinematics.NumpyKinematics (chain exported from the MuJoCo model)
  bowl_place_pos, bowl_top_radius, steps, control_dt, home_q, grip_*    same formulas / config as the sim
Ground truth (cube_poses, cube_in_bowl, bowl_xy, cube_mask, bowl_mask, ...) does not exist: GTUnavailable.

Safety (every step): joint-limit clip (configs/real.yaml safety.joint_min/max within the model range), per-step
change limit (max_joint_vel / control_hz) from the last command, re-sync to the measured joints when they drift more
than max_track_err, TCP floor (tcp_z_min: a command whose TCP would go below the table is replaced by a hold),
gripper range + rate limit. dry_run: nothing is written (torque off); the command is printed instead."""
from __future__ import annotations

import time

import numpy as np

from planning.reach import ReachChecker
from sim.robots import get_robot

from .hardware import Hardware, sleep_until
from .kinematics import NumpyKinematics, cam_extrinsics


class GTUnavailable(RuntimeError):
    pass


def _gt(name):
    def f(self, *a, **k):
        raise GTUnavailable(f"env.{name}: 실물에는 정답(GT) 정보가 없어요 (시뮬 전용 경로가 호출됨)")
    f.__name__ = name
    return f


class RealEnv:
    is_real = True

    def __init__(self, cfg, rc, hw: Hardware, dry_run: bool = False, say=print, log_every: int = 15):
        self.cfg, self.rc, self.hw, self.dry_run, self.say = cfg, rc, hw, dry_run, say
        self.read_only = False
        self.robot = get_robot(cfg.robot.name)
        self.home_q = np.array(cfg.robot.home_q if cfg.robot.home_q is not None else self.robot.home_q, float)
        self.control_hz = int(cfg.sim.control_hz)
        self.control_dt = cfg.sim.control_dt
        self.n_arm = len(self.robot.arm_joints)
        self.base_pos = np.asarray(cfg.robot.base_pos, float)
        self.base_yaw = np.deg2rad(cfg.robot.base_yaw_deg)
        self.kin = NumpyKinematics.load(rc.kinematics, np.c_[rc.joint_min, rc.joint_max])
        if np.abs(self.kin.base_pos - self.base_pos).max() > 1e-9 or abs(self.kin.base_yaw - self.base_yaw) > 1e-9:
            raise ValueError(f"{rc.kinematics}: base_pos/yaw differ from robot.base_pos/base_yaw_deg: re-export it")
        self.lo, self.hi = self.kin.lo, self.kin.hi
        rcfg = cfg.reach
        self.reach = ReachChecker(self.kin, self.base_pos, self.base_yaw, cfg.cubes.size, rcfg.radius,
                                  rcfg.pregrasp_height, rcfg.grasp_dz)
        self.rng = np.random.default_rng()
        self.time, self.n_steps = 0.0, 0
        self.stats = {"steps": 0, "rate_limited": 0, "joint_clipped": 0, "floor_holds": 0, "resyncs": 0,
                      "overruns": 0}
        self._log_every = log_every
        self._frames: dict = {}
        self._last_cmd, self._last_grip = None, None
        self._q, self._qd, self._g, self._gd, self._cur = None, np.zeros(self.n_arm), 1.0, 0.0, 0.0
        self._t_next = None

    # ------------------------------------------------------------------ connect / state
    def connect(self, read_only: bool = False, cameras=True):
        """read_only: nothing is ever written to the motors (bus + cameras only; step() refuses to write, close()
        leaves the torque as it was). cameras: True, False or a list of camera names."""
        self.read_only = read_only
        if read_only:
            self.dry_run = True
        self.hw.connect(torque=not self.dry_run, cameras=cameras, read_only=read_only)
        self._read()
        if read_only and (self.rc.overview.K is None or self.rc.overview.T is None):
            self._ov_K = self._ov_T = self.overview_cam_pos = None      # perception stage before the calibration
            return self
        self._ov_K = self.camera_intrinsics("overview")
        self._ov_T = self.camera_extrinsics("overview")
        self.overview_cam_pos = -self._ov_T[:3, :3].T @ self._ov_T[:3, 3]
        return self

    def _read(self, dt: float | None = None):
        r = self.hw.read()
        q = self.rc.deg_to_q(r["arm_deg"])
        g = self.rc.pct_to_grip(r["grip_pct"], self.grip_open, self.grip_closed)
        if dt and self._q is not None:                       # finite differences, lightly filtered
            self._qd = 0.5 * self._qd + 0.5 * (q - self._q) / dt
            self._gd = 0.5 * self._gd + 0.5 * (g - self._g) / dt
        self._q, self._g, self._cur = q, g, r["grip_current_mA"]
        self._frames = {}

    def get_joint_positions(self) -> np.ndarray:
        return self._q.copy()

    def get_joint_velocities(self) -> np.ndarray:
        return self._qd.copy()

    # ------------------------------------------------------------------ gripper (sim units)
    @property
    def grip_open(self) -> float:
        return float(self.robot.gripper_open)

    @property
    def grip_closed(self) -> float:
        return float(self.robot.gripper_closed)

    @property
    def grip_pregrasp(self) -> float:
        return float(self.robot.gripper_pregrasp)

    def gripper_cmd_to_joint(self, cmd: float) -> float:
        r = self.robot
        return float(r.gripper_open + float(cmd) * (r.gripper_closed - r.gripper_open))

    def gripper_joint_to_cmd(self, q: float) -> float:
        r = self.robot
        return float((float(q) - r.gripper_open) / (r.gripper_closed - r.gripper_open))

    def get_gripper_state(self) -> dict:
        """As PickPlaceEnv; effort = gripper current scaled so that grasp.current_min_mA <-> robot.grasp_effort_min."""
        r = self.robot
        closure = (self._g - r.gripper_open) / (r.gripper_closed - r.gripper_open)
        scale = r.grasp_effort_min / self.rc.current_min_mA
        return {"position": float(self._g), "velocity": float(self._gd), "closure": float(closure),
                "effort": float(self._cur * scale), "current_mA": float(self._cur),
                "effort_limit": float(4 * r.grasp_effort_min)}

    def grasp_check(self) -> bool:
        g = self.get_gripper_state()
        return bool(g["closure"] < self.rc.closure_max and abs(g["current_mA"]) > self.rc.current_min_mA)

    # ------------------------------------------------------------------ kinematics
    def fk(self, q=None):
        return self.kin.fk(self._q if q is None else q)

    def tcp_pose(self):
        return self.kin.fk(self._q)

    def ik(self, target_pos, yaw: float | None = None, q_init=None):
        if not self.robot.has_wrist_roll:
            yaw = None
        return self.kin.ik(target_pos, yaw=yaw, q_init=self._q if q_init is None else q_init, rng=self.rng)

    def base_to_world(self, xy_base) -> np.ndarray:
        c, s = np.cos(self.base_yaw), np.sin(self.base_yaw)
        return np.atleast_2d(xy_base) @ np.array([[c, s], [-s, c]]) + self.base_pos[:2]

    def bowl_top_radius(self) -> float:
        return self.cfg.bowl.top_diameter / 2

    def bowl_place_pos(self, bowl_xy=None) -> np.ndarray:
        if bowl_xy is None:
            raise GTUnavailable("env.bowl_place_pos(): 실물에서는 인식한 그릇 중심을 넘겨야 해요")
        b = np.asarray(bowl_xy, float)
        return np.array([b[0], b[1], self.cfg.bowl.height + self.cfg.bowl.place_height])

    # ------------------------------------------------------------------ control
    def steps(self, seconds: float) -> int:
        return int(round(seconds / self.control_dt))

    def clip_action(self, action) -> np.ndarray:
        a = np.asarray(action, float).copy()
        a[:self.n_arm] = np.clip(a[:self.n_arm], self.lo, self.hi)
        glo, ghi = sorted((self.grip_closed, self.grip_open))
        a[self.n_arm] = np.clip(a[self.n_arm], glo, ghi)
        return a

    def safe_command(self, action) -> tuple[np.ndarray, float, list]:
        """The command actually sent for `action` (safety filter) + the reasons it was changed."""
        a = np.asarray(action, float)
        why = []
        q_t = a[:self.n_arm]
        q_c = np.clip(q_t, self.lo, self.hi)
        if np.any(q_c != q_t):
            why.append("joint_clipped")
        base = self._q if self._last_cmd is None else self._last_cmd
        if np.abs(base - self._q).max() > self.rc.max_track_err:
            base = self._q
            why.append("resyncs")
        dmax = self.rc.max_joint_vel * self.control_dt
        q_s = base + np.clip(q_c - base, -dmax, dmax)
        if np.any(np.abs(q_c - base) > dmax + 1e-12):
            why.append("rate_limited")
        if self.kin.fk(q_s)[0][2] < self.rc.tcp_z_min:
            q_s = base.copy()
            why.append("floor_holds")
        glo, ghi = sorted((self.grip_closed, self.grip_open))
        g_t = float(np.clip(a[self.n_arm], glo, ghi))
        g_base = self._g if self._last_grip is None else self._last_grip
        gmax = self.rc.max_gripper_rate * self.control_dt
        g_s = g_base + float(np.clip(g_t - g_base, -gmax, gmax))
        return q_s, g_s, why

    def step(self, action):
        q_s, g_s, why = self.safe_command(action)
        for w in why:
            self.stats[w] += 1
        self.stats["steps"] += 1
        if self.dry_run:
            if self.n_steps % self._log_every == 0:
                self.say(f"    [dry-run t={self.time:5.1f}s] 보낼 명령: 관절 {np.round(q_s, 3).tolist()} rad, 그리퍼 "
                         f"{g_s:.2f} (모터 {np.round(self.rc.q_to_deg(q_s), 1).tolist()} deg, "
                         f"{self.rc.grip_to_pct(g_s, self.grip_open, self.grip_closed):.0f}%)"
                         + (f"  제한: {', '.join(why)}" if why else ""))
            if hasattr(self.hw, "idle"):
                self.hw.idle()
        else:
            self.hw.write(self.rc.q_to_deg(q_s), self.rc.grip_to_pct(g_s, self.grip_open, self.grip_closed))
        self._last_cmd, self._last_grip = q_s, g_s
        self._pace()
        self._read(self.control_dt)
        self.time += self.control_dt
        self.n_steps += 1
        return None, 0.0, False, False, {}

    def _pace(self):
        if not self.hw.realtime:
            return
        now = time.perf_counter()
        if self._t_next is None or now > self._t_next + self.control_dt:       # first step / fell behind
            if self._t_next is not None:
                self.stats["overruns"] += 1
            self._t_next = now + self.control_dt
        sleep_until(self._t_next)
        self._t_next += self.control_dt

    def move_to(self, q_goal, grip: float, speed: float | None = None):
        """Slow joint-space move (min-jerk, at most `speed` rad/s on the largest joint change), through step()."""
        q0 = self.get_joint_positions()
        q_goal = np.clip(np.asarray(q_goal, float), self.lo, self.hi)
        speed = speed or self.rc.home_speed
        T = max(float(np.abs(q_goal - q0).max()) / speed * 1.875, 0.5)        # min-jerk peak speed = 1.875 x mean
        n = self.steps(T)
        g0 = self._g
        for k in range(1, n + 1):
            s = k / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.step(np.append(q0 + s * (q_goal - q0), g0 + s * (grip - g0)))
        self._last_cmd = None

    def go_home(self):
        self.move_to(self.home_q, self.grip_open)

    def reset(self, seed: int | None = None, **_):
        """Real: the scene is what is on the table. Goes home slowly (SimHardware: a new sim scene first)."""
        if hasattr(self.hw, "new_scene") and seed is not None:
            self.hw.new_scene(seed)
            self._read()
            self._last_cmd = self._last_grip = None
        self.go_home()
        self.time = 0.0
        return None, {}

    def hold(self):
        """Command the measured pose (Ctrl-C / errors): stop where the arm is."""
        self._read()
        self._last_cmd, self._last_grip = None, None
        if not self.dry_run and not self.read_only:
            self.hw.write(self.rc.q_to_deg(self._q), self.rc.grip_to_pct(self._g, self.grip_open, self.grip_closed))

    def close(self):
        self.hw.close(torque_off=self.rc.torque_off_on_exit and not self.read_only)

    # ------------------------------------------------------------------ cameras
    def _calib(self, camera):
        if camera not in ("overview", "wrist"):
            raise ValueError(f"실물 카메라는 overview / wrist 뿐이에요 ({camera!r})")
        return self.rc.overview if camera == "overview" else self.rc.wrist

    def _native(self, camera) -> np.ndarray:
        if camera not in self._frames:
            import cv2
            img = np.asarray(self.hw.frame(camera))
            c = self._calib(camera)
            if c.K is not None and np.any(c.dist != 0):
                h, w = img.shape[:2]
                img = cv2.undistort(img, c.K_at(w, h), c.dist)
            self._frames[camera] = img
        return self._frames[camera]

    def render(self, camera: str = "overview", width: int | None = None, height: int | None = None, **_):
        import cv2
        img = self._native(camera)
        w = width or self.cfg.render.width
        h = height or self.cfg.render.height
        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return img

    def camera_intrinsics(self, camera: str = "overview", width=None, height=None) -> np.ndarray:
        w = width or self.cfg.render.width
        h = height or self.cfg.render.height
        c = self._calib(camera)
        if c.K is not None:
            return c.K_at(w, h)
        if camera == "wrist":                           # the sim wrist camera (configs/omx_kinematics.json fovy)
            f = 0.5 * h / np.tan(np.deg2rad(self.kin.cam_fovy) / 2)
            return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        raise ValueError("calibration.overview.K 가 없어요")

    def camera_extrinsics(self, camera: str = "overview") -> np.ndarray:
        c = self._calib(camera)
        if camera == "overview":
            if c.T is None:
                raise ValueError("calibration.overview.T_world_cam 이 없어요")
            return c.T
        if c.T is not None:                             # hand-eye: tcp -> cam, composed with world -> tcp
            p, R = self.kin.fk(self._q)
            T_tcp = np.eye(4)
            T_tcp[:3, :3], T_tcp[:3, 3] = R.T, -R.T @ p
            return c.T @ T_tcp
        return cam_extrinsics(*self.kin.wrist_cam_pose(self._q))

    # ------------------------------------------------------------------ no ground truth on the real robot
    cube_poses = _gt("cube_poses")
    cube_pose = _gt("cube_pose")
    nearest_cube = _gt("nearest_cube")
    cube_reachable = _gt("cube_reachable")
    farthest_reachable_cube = _gt("farthest_reachable_cube")
    cube_in_bowl = _gt("cube_in_bowl")
    cube_mask = _gt("cube_mask")
    bowl_mask = _gt("bowl_mask")
    geom_mask = _gt("geom_mask")
    render_segmentation = _gt("render_segmentation")
    set_bowl_xy = _gt("set_bowl_xy")

    @property
    def bowl_xy(self):
        raise GTUnavailable("env.bowl_xy: 실물에는 정답(GT) 그릇 위치가 없어요")

    @property
    def model(self):
        raise GTUnavailable("env.model: 실물에는 MuJoCo 모델이 없어요")

    data = model
