"""Pick-and-place environment API (gymnasium-style reset/step, no gymnasium dependency)."""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless GPU rendering; override with MUJOCO_GL=glfw/osmesa

import mujoco
import numpy as np

from planning.ik import IKResult, Kinematics
from planning.reach import ReachChecker

from .config import EnvConfig, cube_color_list, load_config
from .robots import RobotConfig, get_robot
from .scene import build_spec


class PickPlaceEnv:
    def __init__(self, cfg: EnvConfig | str | None = None, sets: list[str] | None = None):
        """cfg: EnvConfig, a path to a YAML config, or None (configs/env.yaml). sets: 'key=value' overrides."""
        if cfg is None or isinstance(cfg, (str, os.PathLike)):
            cfg = load_config(cfg, sets)
        self.cfg: EnvConfig = cfg
        self.robot: RobotConfig = get_robot(cfg.robot.name)
        self.home_q = np.array(cfg.robot.home_q if cfg.robot.home_q is not None else self.robot.home_q, float)
        self.spec = build_spec(self.robot, cfg)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n_substeps = int(cfg.sim.substeps)
        self.control_dt = cfg.sim.control_dt                 # = n_substeps * timestep (exact: 1 / control_hz)
        self.control_hz = int(cfg.sim.control_hz)

        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.arm_qadr = np.array([m.jnt_qposadr[jid(j)] for j in self.robot.arm_joints])
        self.arm_dadr = np.array([m.jnt_dofadr[jid(j)] for j in self.robot.arm_joints])
        self.arm_act = np.array([aid(a) for a in self.robot.arm_actuators])
        self.grip_act = aid(self.robot.gripper_actuator)
        self.grip_qadr = m.jnt_qposadr[jid(self.robot.gripper_joint)]
        self.grip_dadr = m.jnt_dofadr[jid(self.robot.gripper_joint)]
        self.n_arm = len(self.arm_act)
        self.cube_colors: list[str] = cube_color_list(cfg.cubes)   # fixed: cube i always has this color
        self.n_cubes = len(self.cube_colors)
        self.cube_qadr = np.array([m.jnt_qposadr[jid(f"cube{i}_joint")] for i in range(self.n_cubes)])
        self.cube_geom = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"cube{i}_geom")
                                   for i in range(self.n_cubes)])
        self.tcp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.base_pos = np.asarray(cfg.robot.base_pos, float)
        self.base_yaw = np.deg2rad(cfg.robot.base_yaw_deg)
        self.kin = Kinematics(m, self.robot.arm_joints, "tcp", self.robot.approach_axis,
                              self.robot.closing_axis, base_pos=self.base_pos, base_yaw=self.base_yaw)
        self.bowl_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bowl")
        self.bowl_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == self.bowl_body])
        self.bowl_xy = m.body_pos[self.bowl_body, :2].copy()
        self.base_footprint = self._base_footprint()
        mujoco.mj_forward(m, self.data)                    # fixed camera poses for the in-view spawn check
        self._ov_K = self.camera_intrinsics("overview")
        self._ov_T = self.camera_extrinsics("overview")
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
        self.overview_cam_pos = self.data.cam_xpos[cid].copy()
        # robot at home pose, for the "not occluded by the robot" spawn check
        self._occ_data = mujoco.MjData(m)
        self._occ_data.qpos[self.arm_qadr] = self.home_q
        for a in self.cube_qadr:                          # cubes out of the way: they never occlude in this copy
            self._occ_data.qpos[a:a + 3] = [0.0, 0.0, -10.0]
        mujoco.mj_forward(m, self._occ_data)
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.robot.root_body)
        self._robot_bodies = {b for b in range(m.nbody) if self._is_descendant(b, root)}
        rc = cfg.reach
        self.reach = ReachChecker(self.kin, self.base_pos, self.base_yaw, cfg.cubes.size,
                                  rc.radius, rc.pregrasp_height, rc.grasp_dz)
        self._renderers: dict = {}
        self.rng = np.random.default_rng()
        self.time = 0.0

    # ================================================================== reset / step
    def reset(self, seed: int | None = None, cube_xy: np.ndarray | None = None,
              cube_yaw: np.ndarray | None = None, q_arm=None, bowl_xy=None):
        """New episode: the bowl at a random valid spot (place pose reachable), then all cubes (every color x
        cubes.per_color) at random non-overlapping positions/yaws inside the spawn area. Returns (obs, info)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d, cfg = self.model, self.data, self.cfg
        mujoco.mj_resetData(m, d)
        # bowl first (random unless bowl.fixed_pos / bowl_xy given), then the cubes around it
        if bowl_xy is None:
            bowl_xy = cfg.bowl.fixed_pos if cfg.bowl.fixed_pos is not None else self._sample_bowl_xy()
        self.set_bowl_xy(bowl_xy)
        n = self.n_cubes
        if cube_xy is None:
            xy, cube_yaw = self._sample_cube_xy(n, None if cube_yaw is None else np.atleast_1d(cube_yaw))
        else:
            xy = np.asarray(cube_xy, float).reshape(n, 2)
            if cube_yaw is None:
                cube_yaw = np.deg2rad(self.rng.uniform(*cfg.cubes.yaw_range_deg, size=n))
        h = cfg.cubes.size / 2
        for i in range(n):
            a = self.cube_qadr[i]
            yaw = float(np.atleast_1d(cube_yaw)[i])
            d.qpos[a:a + 3] = [xy[i, 0], xy[i, 1], h]
            d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        q = np.array(self.home_q if q_arm is None else q_arm, float)
        d.qpos[self.arm_qadr] = q
        d.ctrl[self.arm_act] = q
        d.ctrl[self.grip_act] = self.robot.gripper_pregrasp       # joint value
        d.qpos[self.grip_qadr] = self.robot.gripper_pregrasp
        mujoco.mj_forward(m, d)
        self.time = 0.0
        self._settle(0.3)
        return self.get_obs(), self.get_info()

    def base_to_world(self, xy_base) -> np.ndarray:
        """(N,2) xy in the robot base frame -> world xy."""
        c, s = np.cos(self.base_yaw), np.sin(self.base_yaw)
        xy = np.atleast_2d(xy_base)
        return xy @ np.array([[c, s], [-s, c]]) + self.base_pos[:2]

    def bowl_top_radius(self) -> float:
        return self.cfg.bowl.top_diameter / 2

    def _base_footprint(self) -> np.ndarray:
        """(xmin, xmax, ymin, ymax) of the robot root body's collision geometry, in the base frame."""
        m = self.model
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.robot.root_body)
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != root or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        if not pts:
            return np.zeros(4)
        w = np.vstack(pts)[:, :2] - self.base_pos[:2]
        c, s = np.cos(self.base_yaw), np.sin(self.base_yaw)
        b = w @ np.array([[c, -s], [s, c]])          # world -> base frame
        return np.array([b[:, 0].min(), b[:, 0].max(), b[:, 1].min(), b[:, 1].max()])

    def _dist_to_base(self, p_world) -> float:
        c, s = np.cos(self.base_yaw), np.sin(self.base_yaw)
        q = (np.asarray(p_world) - self.base_pos[:2]) @ np.array([[c, -s], [s, c]])
        x0, x1, y0, y1 = self.base_footprint
        dx = max(x0 - q[0], 0.0, q[0] - x1)
        dy = max(y0 - q[1], 0.0, q[1] - y1)
        return float(np.hypot(dx, dy))

    def _is_descendant(self, b: int, root: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    def _cube_view_points(self, p_xy, yaw: float, margin: float = 0.003) -> np.ndarray:
        """Points spanning a cube's silhouette, pushed `margin` outward (conservative): 8 corners, the midpoints of
        the 4 top and 4 vertical edges, and the top center."""
        a = self.cfg.cubes.size
        h = a / 2 + margin
        zb, zt, zm = 0.0005, a + margin, a / 2
        c, s = np.cos(yaw), np.sin(yaw)
        local = [[sx * h, sy * h, z] for sx in (-1, 1) for sy in (-1, 1) for z in (zb, zt, zm)]
        local += [[h, 0, zt], [-h, 0, zt], [0, h, zt], [0, -h, zt], [0, 0, zt]]
        local = np.array(local)
        return np.c_[p_xy[0] + c * local[:, 0] - s * local[:, 1], p_xy[1] + s * local[:, 0] + c * local[:, 1], local[:, 2]]

    def _cube_occluded(self, p_xy, yaw: float, by_robot: bool, by_bowl: bool) -> bool:
        """True if the robot (home pose) and/or the bowl hide any part of a cube at (p_xy, yaw) in the overview."""
        bodies = (self._robot_bodies if by_robot else set()) | ({self.bowl_body} if by_bowl else set())
        geomid = np.zeros(1, np.int32)
        mask = np.array([1, 1, 1, 1, 0, 0], np.uint8)       # collision + visual groups 0-3
        for q in self._cube_view_points(p_xy, yaw):
            v = q - self.overview_cam_pos
            dist = np.linalg.norm(v)
            frac = mujoco.mj_ray(self.model, self._occ_data, self.overview_cam_pos, v / dist, mask, 1, -1, geomid)
            if frac >= 0 and frac < dist - 1e-4 and self.model.geom_bodyid[geomid[0]] in bodies:
                return True
        return False

    def _occluded_by_robot(self, p_xy, z_top: float | None = None) -> bool:
        """True if the robot (home pose) blocks the overview camera's view of any of 5 points on a cube at p_xy
        (z_top given: a bowl, i.e. its center and 4 rim points at z_top)."""
        if z_top is None:
            a = self.cfg.cubes.size
            pts = [[p_xy[0], p_xy[1], a]] + [[p_xy[0] + sx * a / 2, p_xy[1] + sy * a / 2, a / 2]
                                             for sx in (-1, 1) for sy in (-1, 1)]
        else:
            rt = self.bowl_top_radius()
            pts = [[p_xy[0], p_xy[1], z_top]] + [[p_xy[0] + rt * np.cos(t), p_xy[1] + rt * np.sin(t), z_top]
                                                 for t in (0, np.pi / 2, np.pi, 3 * np.pi / 2)]
        geomid = np.zeros(1, np.int32)
        cubes = set(self.cube_geom.tolist())
        for q in pts:
            v = np.asarray(q) - self.overview_cam_pos
            dist = np.linalg.norm(v)
            mask = np.array([1, 1, 1, 1, 0, 0], np.uint8)   # collision + visual groups 0-3
            frac = mujoco.mj_ray(self.model, self._occ_data, self.overview_cam_pos, v / dist, mask, 1,
                                 self.bowl_body, geomid)          # ignore the bowl (it moves every reset)
            if frac >= 0 and frac < dist - 0.003 and geomid[0] not in cubes \
                    and self.model.geom_bodyid[geomid[0]] in self._robot_bodies:
                return True
        return False

    def _in_overview(self, p_xy, margin: float) -> bool:
        """True if a cube at p_xy (any yaw) projects fully inside the overview image with `margin` px."""
        a = self.cfg.cubes.size
        r = a / np.sqrt(2)
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        pts = np.array([[p_xy[0] + r * np.cos(t), p_xy[1] + r * np.sin(t), z] for t in ang for z in (0.0, a)])
        pc = pts @ self._ov_T[:3, :3].T + self._ov_T[:3, 3]
        if np.any(pc[:, 2] <= 0):
            return False
        uv = (pc @ self._ov_K.T)[:, :2] / pc[:, 2:3]
        W, H = self.cfg.render.width, self.cfg.render.height
        return bool(np.all((uv[:, 0] >= margin) & (uv[:, 0] < W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < H - margin)))

    def set_bowl_xy(self, xy) -> None:
        """Move the (static) bowl body; takes effect at the next mj_forward/step."""
        self.bowl_xy = np.asarray(xy, float)[:2].copy()
        self.model.body_pos[self.bowl_body, :2] = self.bowl_xy
        mujoco.mj_kinematics(self.model, self._occ_data)    # ray-test copy sees the bowl at its new spot

    def bowl_place_pos(self, bowl_xy=None) -> np.ndarray:
        """GT place pose (TCP target) above the bowl: rim height + bowl.place_height."""
        b = self.bowl_xy if bowl_xy is None else np.asarray(bowl_xy, float)
        return np.array([b[0], b[1], self.cfg.bowl.height + self.cfg.bowl.place_height])

    def _bowl_ok(self, p) -> tuple[bool, str]:
        bc = self.cfg.bowl
        rt = self.bowl_top_radius()
        if self._dist_to_base(p) < rt + bc.base_clearance:
            return False, "base"
        tc, ts = np.asarray(self.cfg.table.center), np.asarray(self.cfg.table.size)
        if np.any(np.abs(p - tc) > ts / 2 - rt - bc.table_margin):
            return False, "table"
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        pts = np.array([[p[0] + rt * np.cos(t), p[1] + rt * np.sin(t), z] for t in ang for z in (0.0, bc.height)])
        pc = pts @ self._ov_T[:3, :3].T + self._ov_T[:3, 3]
        uv = (pc @ self._ov_K.T)[:, :2] / pc[:, 2:3]
        W, H, mg = self.cfg.render.width, self.cfg.render.height, bc.overview_margin_px
        if not np.all((uv[:, 0] >= mg) & (uv[:, 0] < W - mg) & (uv[:, 1] >= mg) & (uv[:, 1] < H - mg)):
            return False, "view"
        if self.cfg.spawn.unoccluded and self._occluded_by_robot(p, z_top=bc.height):
            return False, "occluded"
        ok, _ = self.reach.check_place(p, bc.height, bc.place_height)
        return (True, "ok") if ok else (False, "ik")

    def _sample_bowl_xy(self) -> np.ndarray:
        bc = self.cfg.bowl
        self.bowl_rejects: dict = {}
        for _ in range(2000):
            r = np.sqrt(self.rng.uniform(bc.spawn_radius[0] ** 2, bc.spawn_radius[1] ** 2))
            a = np.deg2rad(self.rng.uniform(*bc.spawn_angle_deg))
            p = self.base_to_world([r * np.cos(a), r * np.sin(a)])[0]
            ok, why = self._bowl_ok(p)
            if ok:
                return p
            self.bowl_rejects[why] = self.bowl_rejects.get(why, 0) + 1
        raise RuntimeError(f"could not place the bowl (rejections: {self.bowl_rejects}); widen bowl.spawn_*")

    def _sample_cube_xy(self, n: int, yaws: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(xy (n, 2), yaw (n,)): positions and yaws (given or sampled per candidate, since the visibility
        check depends on the yaw)."""
        ws, cc = self.cfg.spawn, self.cfg.cubes
        keepout = self.bowl_top_radius() + 0.01 + ws.bowl_clearance
        for _ in range(1000):
            pts, yw = [], []
            for _ in range(200):
                yaw = float(yaws[len(pts)]) if yaws is not None else np.deg2rad(self.rng.uniform(*cc.yaw_range_deg))
                r = np.sqrt(self.rng.uniform(ws.radius[0] ** 2, ws.radius[1] ** 2))
                a = np.deg2rad(self.rng.uniform(*ws.angle_deg))
                p = self.base_to_world([r * np.cos(a), r * np.sin(a)])[0]
                if np.linalg.norm(p - self.bowl_xy) < keepout:
                    continue
                if self._dist_to_base(p) < ws.base_clearance:
                    continue
                tc, ts = np.asarray(self.cfg.table.center), np.asarray(self.cfg.table.size)
                if np.any(np.abs(p - tc) > ts / 2 - ws.table_margin):
                    continue
                if ws.overview_margin_px is not None and not self._in_overview(p, ws.overview_margin_px):
                    continue
                if (ws.unoccluded or ws.unoccluded_by_bowl) and \
                        self._cube_occluded(p, yaw, ws.unoccluded, ws.unoccluded_by_bowl):
                    continue
                if all(np.linalg.norm(p - q) >= cc.min_spacing for q in pts):
                    pts.append(p)
                    yw.append(yaw)
                if len(pts) == n:
                    return np.array(pts).reshape(n, 2), np.array(yw)
        raise RuntimeError("could not place cubes; reduce cubes.per_color or cubes.min_spacing, or widen spawn:")

    def step(self, action):
        """action = [arm joint targets (n_arm) rad, gripper joint target] -- the LeRobot/ACT layout.
        Gripper joint: robot.gripper_open (1.0, open) .. robot.gripper_closed (0.0, closed; stalls on a cube)."""
        action = np.asarray(action, float)
        self.set_joint_targets(action[:self.n_arm])
        self.set_gripper_joint(action[self.n_arm])
        self._advance()
        return self.get_obs(), 0.0, False, False, self.get_info()

    def clip_action(self, action) -> np.ndarray:
        """The action env.step actually applies: arm targets clipped to the actuator ctrlrange, gripper to its range."""
        a = np.asarray(action, float).copy()
        lo, hi = self.model.actuator_ctrlrange[self.arm_act].T
        a[:self.n_arm] = np.clip(a[:self.n_arm], lo, hi)
        glo, ghi = sorted((self.robot.gripper_closed, self.robot.gripper_open))
        a[self.n_arm] = np.clip(a[self.n_arm], glo, ghi)
        return a

    def _advance(self, n_control_steps: int = 1):
        for _ in range(n_control_steps):
            mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
            self.time += self.control_dt

    def steps(self, seconds: float) -> int:
        """Duration [s] -> number of control steps (= frames) at the control rate."""
        return int(round(seconds / self.control_dt))

    def _settle(self, seconds: float):
        self._advance(self.steps(seconds))

    # ================================================================== robot I/O
    def get_joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def get_joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.arm_dadr].copy()

    def set_joint_targets(self, q):
        lo, hi = self.model.actuator_ctrlrange[self.arm_act].T
        self.data.ctrl[self.arm_act] = np.clip(q, lo, hi)

    # Gripper convention: the joint value (robot.gripper_open = 1.0 open .. robot.gripper_closed = 0.0 closed) is
    # used everywhere (env.step, recorded state/action). The normalized command (0 open .. 1 closed) is only a
    # convenience; convert with gripper_cmd_to_joint / gripper_joint_to_cmd.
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
        """Normalized command (0 open .. 1 closed) -> gripper joint value."""
        r = self.robot
        return float(r.gripper_open + float(cmd) * (r.gripper_closed - r.gripper_open))

    def gripper_joint_to_cmd(self, q: float) -> float:
        """Gripper joint value -> normalized command (0 open .. 1 closed)."""
        r = self.robot
        return float((float(q) - r.gripper_open) / (r.gripper_closed - r.gripper_open))

    def set_gripper_joint(self, q: float):
        lo, hi = sorted((self.robot.gripper_closed, self.robot.gripper_open))
        self.data.ctrl[self.grip_act] = float(np.clip(q, lo, hi))

    def open_gripper(self):
        self.set_gripper_joint(self.grip_open)

    def close_gripper(self):
        self.set_gripper_joint(self.grip_closed)

    def get_gripper_state(self) -> dict:
        """position: gripper joint value (1.0 open .. 0.0 closed); velocity: its rate [1/s];
        closure: 0 = open .. 1 = fully closed;
        effort: actuator force (N for slide gripper, Nm for rotary); saturates at forcerange when stalled."""
        r = self.robot
        pos = float(self.data.qpos[self.grip_qadr])
        opening = (pos - r.gripper_open) / (r.gripper_closed - r.gripper_open)
        effort = float(self.data.actuator_force[self.grip_act])
        vel = float(self.data.qvel[self.grip_dadr])
        return {"position": pos, "velocity": vel, "closure": opening, "effort": effort,
                "effort_limit": float(self.model.actuator_forcerange[self.grip_act, 1])}

    def grasp_check(self) -> bool:
        """Gripper-value grasp check (flow step 3): stopped before full close AND pushing (stalled on the cube)."""
        g = self.get_gripper_state()
        return bool(g["closure"] < self.robot.grasp_closure_max and abs(g["effort"]) > self.robot.grasp_effort_min)

    # ================================================================== kinematics
    def fk(self, q=None):
        """TCP (position (3,), rotation (3,3)) for joint vector q (default: current)."""
        return self.kin.fk(self.get_joint_positions() if q is None else q)

    def tcp_pose(self):
        return self.data.site_xpos[self.tcp_site].copy(), self.data.site_xmat[self.tcp_site].reshape(3, 3).copy()

    def ik(self, target_pos, yaw: float | None = None, q_init=None) -> IKResult:
        """TCP at target_pos with gripper pointing straight down. yaw only honored by robots with wrist roll."""
        if not self.robot.has_wrist_roll:
            yaw = None
        return self.kin.ik(target_pos, yaw=yaw, q_init=self.get_joint_positions() if q_init is None else q_init,
                           rng=self.rng)

    # ================================================================== ground truth
    def cube_poses(self) -> list[dict]:
        """Ground truth for active cubes: [{'id', 'color', 'pos' (3,), 'quat' (wxyz), 'yaw'}]."""
        out = []
        for i in range(self.n_cubes):
            a = self.cube_qadr[i]
            quat = self.data.qpos[a + 3:a + 7].copy()
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            yaw = float(np.arctan2(R[3], R[0]))
            out.append({"id": i, "color": self.cube_colors[i], "pos": self.data.qpos[a:a + 3].copy(),
                        "quat": quat, "yaw": yaw})
        return out

    def cube_pose(self, i: int) -> dict:
        return self.cube_poses()[i]

    def nearest_cube(self, color: str, ref_xy=None) -> dict | None:
        """GT helper: nearest cube of a given color (horizontal distance to ref_xy, default robot base)."""
        c = [p for p in self.cube_poses() if p["color"] == color]
        if not c:
            return None
        if ref_xy is None:
            ref_xy = self.base_pos[:2]
        return min(c, key=lambda p: np.linalg.norm(p["pos"][:2] - np.asarray(ref_xy)))

    def cube_reachable(self, i: int) -> bool:
        """GT: can the robot pick cube i (reach radius + IK for pre-grasp and grasp)?"""
        return self.reach.check(self.cube_pose(i)["pos"])[0]

    def farthest_reachable_cube(self, color: str) -> dict | None:
        """GT target rule: among reachable cubes of `color`, the one farthest from the overview camera."""
        c = [p for p in self.cube_poses() if p["color"] == color and self.cube_reachable(p["id"])]
        if not c:
            return None
        return max(c, key=lambda p: np.linalg.norm(p["pos"] - self.overview_cam_pos))

    def cube_in_bowl(self, i: int) -> bool:
        p = self.cube_pose(i)["pos"]
        return bool(np.linalg.norm(p[:2] - self.bowl_xy) < self.bowl_top_radius() and p[2] < self.cfg.bowl.height)

    # ================================================================== cameras
    def render(self, camera: str = "overview", width: int | None = None, height: int | None = None,
               depth: bool = False) -> np.ndarray:
        w = width or self.cfg.render.width
        h = height or self.cfg.render.height
        key = ("rgb", w, h)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=h, width=w)
        r = self._renderers[key]
        if depth:
            r.enable_depth_rendering()
        r.update_scene(self.data, camera=camera)
        img = r.render()
        if depth:
            r.disable_depth_rendering()
        return img.copy()

    def render_segmentation(self, camera: str = "overview", width: int | None = None,
                            height: int | None = None) -> np.ndarray:
        """(H, W, 2) int32 [objid, objtype] aligned with render(): rendered without multisampling (with MSAA,
        boundary pixels blend two id colors into unrelated ids) and shifted by (+1, +1) px, because MuJoCo's
        segmentation render is offset by (-1, -1) px from the RGB render (measured on cube masks). Border = -1."""
        w = width or self.cfg.render.width
        h = height or self.cfg.render.height
        key = ("seg", w, h)
        if key not in self._renderers:
            m = self.model
            msaa, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
            r = mujoco.Renderer(m, height=h, width=w)
            m.vis.quality.offsamples = msaa
            r.enable_segmentation_rendering()
            self._renderers[key] = r
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        seg = r.render()
        out = np.full(seg.shape[:2] + (2,), -1, np.int32)
        out[1:, 1:] = seg[:-1, :-1, :2]
        return out

    def geom_mask(self, geoms, camera: str = "overview", width=None, height=None, seg=None) -> np.ndarray:
        """GT mask (bool H x W) of the given geom ids; pass seg (from render_segmentation) to reuse one render."""
        seg = self.render_segmentation(camera, width, height) if seg is None else seg
        return np.isin(seg[..., 0], np.atleast_1d(geoms)) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)

    def cube_mask(self, i: int, camera: str = "overview", width=None, height=None, seg=None) -> np.ndarray:
        """GT mask of cube i in a camera image."""
        return self.geom_mask(self.cube_geom[i], camera, width, height, seg)

    def bowl_mask(self, camera: str = "overview", width=None, height=None, seg=None) -> np.ndarray:
        """GT mask of the bowl in a camera image."""
        return self.geom_mask(self.bowl_geoms, camera, width, height, seg)

    def camera_intrinsics(self, camera: str = "overview", width=None, height=None) -> np.ndarray:
        """3x3 pinhole K (pixel coords, origin top-left) for a MuJoCo camera."""
        w = width or self.cfg.render.width
        h = height or self.cfg.render.height
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        f = 0.5 * h / np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2)
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])

    def camera_extrinsics(self, camera: str = "overview") -> np.ndarray:
        """4x4 world->camera transform in OpenCV convention (x right, y down, z forward)."""
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        R_wc = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])  # mujoco cam -> opencv cam
        T = np.eye(4)
        T[:3, :3] = R_wc.T
        T[:3, 3] = -R_wc.T @ self.data.cam_xpos[cid]
        return T

    # ================================================================== obs
    def get_obs(self) -> dict:
        obs = {"qpos": self.get_joint_positions(), "qvel": self.get_joint_velocities(),
               "gripper": np.array([self.get_gripper_state()["position"]])}
        if self.cfg.render_obs:
            obs["overview"] = self.render("overview")
            obs["wrist"] = self.render("wrist")
        return obs

    def get_info(self) -> dict:
        return {"cubes": self.cube_poses(), "gripper": self.get_gripper_state(), "time": self.time}

    def save_xml(self, path) -> str:
        """Write the compiled scene as standalone MJCF (absolute mesh paths) for `python -m mujoco.viewer`."""
        from pathlib import Path
        spec = build_spec(self.robot, self.cfg)   # (MjSpec.copy() is unreliable in mujoco 4.1)
        spec.meshdir = str((self.robot.xml.parent / "meshes").resolve())
        # bake in the current bowl position and cube colors/poses as the initial state
        spec.body("bowl").pos = [float(self.bowl_xy[0]), float(self.bowl_xy[1]), 0.0]
        for i in range(self.n_cubes):
            a = self.cube_qadr[i]
            b = spec.body(f"cube{i}")
            b.pos = list(self.data.qpos[a:a + 3])
            b.quat = list(self.data.qpos[a + 3:a + 7])
            spec.geom(f"cube{i}_geom").rgba = list(self.model.geom_rgba[self.cube_geom[i]])
        key = spec.keys[0] if spec.keys else spec.add_key()   # (deleting keys segfaults in mujoco 4.1)
        key.name = "current"
        key.qpos = list(self.data.qpos)
        key.ctrl = list(self.data.ctrl)
        spec.compile()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(spec.to_xml())
        return str(path)

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
