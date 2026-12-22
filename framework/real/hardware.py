"""Hardware backends under framework.real.env.RealEnv. All speak LeRobot omx_follower units:
arm = degrees (use_degrees), gripper = 0..100, current = mA. RealEnv converts to / from sim units.

  OmxHardware  : the real OMX (LeRobot omx_follower motor bus) + LeRobot OpenCV cameras. No MuJoCo.
  SimHardware  : MuJoCo PickPlaceEnv as the "hardware" (tests the whole real stack: units, kinematics, calibration,
                 safety filter; GT stays inside, RealEnv never sees it). Needs MuJoCo.
  FakeHardware : recorded frames (python -m framework.real.fake --record) + a first-order joint follower.
                 No MuJoCo, no devices: plumbing tests of --real --dry-run."""
from __future__ import annotations

import time

import numpy as np


class Hardware:
    name = "base"
    realtime = True                    # RealEnv paces steps to the control rate (False: SimHardware steps physics)

    def connect(self, torque: bool, cameras: bool = True, read_only: bool = False):
        ...

    def diagnose(self) -> list[dict]:
        """Per motor state for the connection check (simulated backends: the joints they model)."""
        r = self.read()
        names = list(self.rc.joint_names) + ["gripper"]
        pos = list(r["arm_deg"]) + [r["grip_pct"]]
        return [{"name": n, "id": i + 11, "model": self.name, "pos": float(p), "torque": 1, "temp_C": None,
                 "volt": None, "error": 0} for i, (n, p) in enumerate(zip(names, pos))]

    def read(self) -> dict:
        """{"arm_deg": (5,), "grip_pct": float, "grip_current_mA": float}"""
        raise NotImplementedError

    def write(self, arm_deg, grip_pct: float):
        raise NotImplementedError

    def frame(self, cam: str) -> np.ndarray:
        """Latest RGB uint8 frame of camera `cam` (overview / wrist) at its native size."""
        raise NotImplementedError

    def set_torque(self, on: bool):
        ...

    def close(self, torque_off: bool):
        ...


# ====================================================================== real OMX
class OmxHardware(Hardware):
    name = "omx"

    def __init__(self, rc):
        self.rc, self.robot, self.cams = rc, None, {}

    def open_bus(self):
        """Serial port + handshake only (LeRobot checks every motor answers with the right model). Torque untouched."""
        try:
            from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig
        except ImportError as e:
            raise RuntimeError(f"LeRobot(omx_follower, dynamixel)를 import 하지 못했어요: {e}") from e
        rc = self.rc
        self.robot = OmxFollower(OmxFollowerConfig(port=rc.port, id=rc.robot_id, use_degrees=True,
                                                   disable_torque_on_disconnect=False))
        self.robot.bus.connect()

    def diagnose(self) -> list[dict]:
        """Per motor: id, model, position, torque, temperature, input voltage, hardware error (read-only)."""
        bus, out = self.robot.bus, []
        regs = {}
        for reg in ("Present_Position", "Torque_Enable", "Present_Temperature", "Present_Input_Voltage",
                    "Hardware_Error_Status"):
            try:
                regs[reg] = bus.sync_read(reg, normalize=False) if reg != "Present_Position" else bus.sync_read(reg)
            except Exception as e:                               # noqa: BLE001
                regs[reg] = {"_err": str(e)}
        for name, m in bus.motors.items():
            g = {k: v.get(name) for k, v in regs.items()}
            out.append({"name": name, "id": m.id, "model": m.model, "pos": g["Present_Position"],
                        "torque": g["Torque_Enable"], "temp_C": g["Present_Temperature"],
                        "volt": None if g["Present_Input_Voltage"] is None else g["Present_Input_Voltage"] / 10,
                        "error": g["Hardware_Error_Status"]})
        return out

    def open_cameras(self, names=None):
        """LeRobot OpenCV cameras of configs/real.yaml (names: a subset, e.g. ["overview"])."""
        try:
            from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
        except ImportError as e:
            raise RuntimeError(f"LeRobot(opencv camera)를 import 하지 못했어요: {e}") from e
        for name, c in self.rc.cameras.items():
            if (names is not None and name not in names) or name in self.cams:
                continue
            cfg = OpenCVCameraConfig(index_or_path=c["index_or_path"], fps=c.get("fps", 30), width=c.get("width"),
                                     height=c.get("height"), **({"fourcc": c["fourcc"]} if c.get("fourcc") else {}))
            cam = OpenCVCamera(cfg)
            cam.connect()
            self.cams[name] = cam

    def connect(self, torque: bool, cameras: bool = True, read_only: bool = False):
        """read_only: open the bus (handshake) and the cameras only: nothing is written to the motors (torque, modes,
        goal and calibration stay as they are; perception-only stages, --dry-run of a stage)."""
        try:
            from lerobot.motors.dynamixel import OperatingMode
        except ImportError as e:
            raise RuntimeError(f"LeRobot(omx_follower, dynamixel)를 import 하지 못했어요: {e}") from e
        rc = self.rc
        if self.robot is None:
            self.open_bus()
        if read_only:
            if not self.robot.bus.is_calibrated:
                print(f"[경고] 모터 캘리브레이션이 LeRobot 파일({self.robot.calibration_fpath})과 달라요: 읽기 전용이라 "
                      f"고치지 않아요 (관절 값이 틀릴 수 있음)", flush=True)
            if cameras:
                self.open_cameras(cameras if isinstance(cameras, (list, tuple)) else None)
            return
        bus = self.robot.bus
        bus.disable_torque()                            # everything below with torque off
        if not bus.is_calibrated:
            if not rc.allow_factory_calibration:
                raise RuntimeError(
                    f"모터 캘리브레이션이 LeRobot 파일({self.robot.calibration_fpath})과 달라요. LeRobot OMX 공장 기본값을 "
                    f"모터에 쓰려면 configs/real.yaml hardware.allow_factory_calibration: true (그 뒤 joints.sign/offset 재확인)")
            self.robot.calibrate()                      # LeRobot OMX factory defaults (torque stays off)
        # = OmxFollower.configure() without its torque re-enable at the end
        bus.configure_motors()
        for m in bus.motors:
            if m != "gripper":
                bus.write("Operating_Mode", m, OperatingMode.EXTENDED_POSITION.value)
        bus.write("Operating_Mode", "gripper", OperatingMode.CURRENT_POSITION.value)
        bus.write("Position_P_Gain", "elbow_flex", 1500)
        bus.write("Position_I_Gain", "elbow_flex", 0)
        bus.write("Position_D_Gain", "elbow_flex", 600)
        # goal = present before any torque: the arm cannot jump to a stale goal
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
        if torque:
            bus.enable_torque()
        if cameras:
            self.open_cameras(cameras if isinstance(cameras, (list, tuple)) else None)

    def read(self) -> dict:
        bus, rc = self.robot.bus, self.rc
        pos = bus.sync_read("Present_Position")
        cur = bus.sync_read("Present_Current", ["gripper"], normalize=False)
        return {"arm_deg": np.array([pos[n] for n in rc.joint_names], float), "grip_pct": float(pos["gripper"]),
                "grip_current_mA": float(cur["gripper"]) * rc.current_unit_mA}

    def write(self, arm_deg, grip_pct: float):
        goal = {n: float(v) for n, v in zip(self.rc.joint_names, arm_deg)}
        goal["gripper"] = float(grip_pct)
        self.robot.bus.sync_write("Goal_Position", goal)

    def frame(self, cam: str) -> np.ndarray:
        return self.cams[cam].read_latest()

    def set_torque(self, on: bool):
        bus = self.robot.bus
        if on:
            bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
            bus.enable_torque()
        else:
            bus.disable_torque()

    def close(self, torque_off: bool):
        for cam in self.cams.values():
            try:
                cam.disconnect()
            except Exception:                                    # noqa: BLE001
                pass
        if self.robot is not None:
            self.robot.bus.disconnect(disable_torque=torque_off)


# ====================================================================== MuJoCo as hardware (tests)
class SimHardware(Hardware):
    """PickPlaceEnv behind the LeRobot units: read() = sim joints -> deg / pct via the inverse calibration, write() =
    one env.step. current = |gripper effort| * 1000 (so grasp.current_min_mA = robot.grasp_effort_min * 1000)."""
    name = "sim"
    realtime = False
    MA_PER_NM = 1000.0

    def __init__(self, rc, cfg, seed: int = 0):
        from sim import PickPlaceEnv
        self.rc, self.sim = rc, PickPlaceEnv(cfg)
        self.seed = seed
        self.sim.reset(seed=seed)

    def fill_calibration(self, rc):
        """Calibration that matches the simulation (what a perfect real calibration would give)."""
        r = self.sim.robot
        if rc.grip_open_pct is None:
            rc.grip_open_pct, rc.grip_closed_pct = 100.0 * r.gripper_open, 100.0 * r.gripper_closed
        if rc.current_min_mA is None:
            rc.current_min_mA = r.grasp_effort_min * self.MA_PER_NM
        rc.closure_max = r.grasp_closure_max
        w, h = self.sim.cfg.render.width, self.sim.cfg.render.height
        if rc.overview.K is None:
            rc.overview.K, rc.overview.size = self.sim.camera_intrinsics("overview", w, h), (w, h)
        if rc.overview.T is None:
            rc.overview.T = self.sim.camera_extrinsics("overview")
        if rc.wrist.K is None:
            rc.wrist.K, rc.wrist.size = self.sim.camera_intrinsics("wrist", w, h), (w, h)

    def new_scene(self, seed: int):
        self.seed = seed
        self.sim.reset(seed=seed)

    def read(self) -> dict:
        s, rc = self.sim, self.rc
        g = s.get_gripper_state()
        return {"arm_deg": rc.q_to_deg(s.get_joint_positions()),
                "grip_pct": rc.grip_to_pct(g["position"], s.grip_open, s.grip_closed),
                "grip_current_mA": abs(g["effort"]) * self.MA_PER_NM}

    def write(self, arm_deg, grip_pct: float):
        s, rc = self.sim, self.rc
        s.step(np.append(rc.deg_to_q(arm_deg), rc.pct_to_grip(grip_pct, s.grip_open, s.grip_closed)))

    def idle(self):
        """Time passes without a new command (dry run / hold): the sim keeps its targets."""
        self.sim._advance(1)

    def frame(self, cam: str) -> np.ndarray:
        return self.sim.render(cam)


# ====================================================================== recorded frames (tests, no MuJoCo)
class FakeHardware(Hardware):
    """Frames from an .npz recording (overview / wrist at the home pose + overview K / T); the arm follows commands
    with a first-order lag, the gripper current stays 0 (a grasp is never confirmed)."""
    name = "fake"
    realtime = False

    def __init__(self, rc, path, home_q, lag: float = 0.3):
        self.rc = rc
        if path:
            d = np.load(path)
            self.ov, self.wr, self._K, self._T = d["overview"], d["wrist"], d["K_overview"], d["T_overview"]
        else:                                           # joints only (keyboard teleop tests): no frames
            self.ov = self.wr = self._K = self._T = None
        self.lag = lag
        self.arm_deg = rc.q_to_deg(np.asarray(home_q, float))
        self.grip_pct = None
        self.cmd = None

    def fill_calibration(self, rc):
        if self.ov is not None:
            h, w = self.ov.shape[:2]
            if rc.overview.K is None:
                rc.overview.K, rc.overview.size = self._K, (w, h)
            if rc.overview.T is None:
                rc.overview.T = self._T
        if rc.grip_open_pct is None:
            rc.grip_open_pct, rc.grip_closed_pct = 100.0, 0.0
        if rc.current_min_mA is None:
            rc.current_min_mA = 50.0
        if self.grip_pct is None:
            self.grip_pct = rc.grip_open_pct

    def read(self) -> dict:
        return {"arm_deg": self.arm_deg.copy(), "grip_pct": float(self.grip_pct), "grip_current_mA": 0.0}

    def write(self, arm_deg, grip_pct: float):
        self.arm_deg = self.arm_deg + self.lag * (np.asarray(arm_deg, float) - self.arm_deg)
        self.grip_pct = self.grip_pct + self.lag * (float(grip_pct) - self.grip_pct)

    def frame(self, cam: str) -> np.ndarray:
        return self.ov if cam == "overview" else self.wr


def sleep_until(t: float):
    d = t - time.perf_counter()
    if d > 0:
        time.sleep(d)
