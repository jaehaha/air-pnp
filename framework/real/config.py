"""configs/real.yaml -> RealConfig (+ the EnvConfig the real env uses). No MuJoCo.

Missing REQUIRED values raise RealConfigError with every missing key listed. Backends:
  omx  : the real arm + cameras: everything REQUIRED must be set
  sim  : MuJoCo as the hardware (tests): missing calibration is filled from the simulation (fill_from_sim)
  fake : recorded frames + a simulated joint follower (tests without MuJoCo): calibration from the recording"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REAL_CONFIG = ROOT / "configs" / "real.yaml"


class RealConfigError(ValueError):
    pass


@dataclass
class CamCalib:
    size: tuple                 # (w, h) the K was measured at
    K: np.ndarray | None        # 3x3
    dist: np.ndarray
    T: np.ndarray | None        # overview: world->cam 4x4; wrist: tcp->cam 4x4 (None = from the kinematics chain)

    def K_at(self, w: int, h: int) -> np.ndarray:
        """K for frames resized to (w, h)."""
        sx, sy = w / self.size[0], h / self.size[1]
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return K


@dataclass
class RealConfig:
    raw: dict
    path: Path
    port: str
    robot_id: str
    allow_factory_calibration: bool
    current_unit_mA: float
    torque_off_on_exit: bool
    cameras: dict
    joint_names: list
    sign: np.ndarray
    offset: np.ndarray
    grip_open_pct: float | None
    grip_closed_pct: float | None
    joint_min: np.ndarray
    joint_max: np.ndarray
    max_joint_vel: float
    max_gripper_rate: float
    max_track_err: float
    tcp_z_min: float
    home_speed: float
    closure_max: float
    current_min_mA: float | None
    overview: CamCalib
    wrist: CamCalib
    kinematics: Path
    env_overrides: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ unit conversion
    def deg_to_q(self, deg) -> np.ndarray:
        return self.sign * np.deg2rad(np.asarray(deg, float)) + self.offset

    def q_to_deg(self, q) -> np.ndarray:
        return np.rad2deg((np.asarray(q, float) - self.offset) / self.sign)

    def pct_to_grip(self, pct: float, open_pos: float, closed_pos: float) -> float:
        """LeRobot gripper 0..100 -> sim gripper joint (open_pos 1.0 .. closed_pos 0.0)."""
        u = (float(pct) - self.grip_open_pct) / (self.grip_closed_pct - self.grip_open_pct)
        return float(open_pos + u * (closed_pos - open_pos))

    def grip_to_pct(self, g: float, open_pos: float, closed_pos: float) -> float:
        u = (float(g) - open_pos) / (closed_pos - open_pos)
        return float(self.grip_open_pct + u * (self.grip_closed_pct - self.grip_open_pct))

    def missing(self) -> list[str]:
        """REQUIRED keys still null (for the omx backend)."""
        out = []
        if not self.port:
            out.append("hardware.port")
        if self.grip_open_pct is None:
            out.append("joints.gripper_open_pct")
        if self.grip_closed_pct is None:
            out.append("joints.gripper_closed_pct")
        if self.current_min_mA is None:
            out.append("grasp.current_min_mA")
        if self.overview.K is None:
            out.append("calibration.overview.K")
        if self.overview.T is None:
            out.append("calibration.overview.T_world_cam")
        return out

    def validate(self, backend: str):
        miss = self.missing()
        if backend == "omx" and miss:
            raise RealConfigError(
                f"{self.path}: 실물 모드에 필요한 값이 비어 있어요: {', '.join(miss)}\n"
                f"  (python -m framework.real_check 로 측정 / 보정한 뒤 채우세요. 설명은 {self.path} 주석)")
        if self.grip_open_pct is not None and self.grip_open_pct == self.grip_closed_pct:
            raise RealConfigError("joints.gripper_open_pct 와 gripper_closed_pct 가 같아요")
        if np.any(self.sign == 0) or np.any(np.abs(np.abs(self.sign) - 1) > 1e-9):
            raise RealConfigError("joints.sign 은 +1 / -1 만 가능해요")
        if np.any(self.joint_min >= self.joint_max):
            raise RealConfigError("safety.joint_min < joint_max 이어야 해요")
        for k in ("max_joint_vel", "max_gripper_rate", "home_speed"):
            if not getattr(self, k) > 0:
                raise RealConfigError(f"safety.{k} 는 0보다 커야 해요")


def _arr(v, n=None, name=""):
    a = np.asarray(v, float)
    if n is not None and a.shape != (n,):
        raise RealConfigError(f"{name}: 길이 {n}의 리스트여야 해요 (지금 {list(np.atleast_1d(a))})")
    return a


def _calib(d: dict, name: str, T_key: str) -> CamCalib:
    K = d.get("K")
    if K is not None:
        k = _arr(K, 4, f"calibration.{name}.K")
        K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]])
    T = d.get(T_key)
    if T is not None:
        T = np.asarray(T, float)
        if T.shape != (4, 4):
            raise RealConfigError(f"calibration.{name}.{T_key}: 4x4 행렬이어야 해요")
    size = tuple(int(x) for x in d.get("size", [640, 480]))
    return CamCalib(size, K, _arr(d.get("dist", [0, 0, 0, 0, 0])), T)


def load_real_config(path=None) -> RealConfig:
    path = Path(path) if path else DEFAULT_REAL_CONFIG
    if not path.exists():
        raise RealConfigError(f"실물 설정 파일이 없어요: {path}")
    d = yaml.safe_load(path.read_text()) or {}
    hw, j, s, g, c = (d.get(k) or {} for k in ("hardware", "joints", "safety", "grasp", "calibration"))
    n = len(j.get("names", [])) or 5
    kin = Path(d.get("kinematics", "configs/omx_kinematics.json"))
    return RealConfig(
        raw=d, path=path,
        port=hw.get("port"), robot_id=hw.get("robot_id", "omx_follower"),
        allow_factory_calibration=bool(hw.get("allow_factory_calibration", False)),
        current_unit_mA=float(hw.get("current_unit_mA", 1.0)),
        torque_off_on_exit=bool(hw.get("torque_off_on_exit", False)),
        cameras=d.get("cameras") or {},
        joint_names=list(j.get("names", ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"])),
        sign=_arr(j.get("sign", [1] * n), n, "joints.sign"), offset=_arr(j.get("offset", [0] * n), n, "joints.offset"),
        grip_open_pct=None if j.get("gripper_open_pct") is None else float(j["gripper_open_pct"]),
        grip_closed_pct=None if j.get("gripper_closed_pct") is None else float(j["gripper_closed_pct"]),
        joint_min=_arr(s.get("joint_min", [-np.pi] * n), n, "safety.joint_min"),
        joint_max=_arr(s.get("joint_max", [np.pi] * n), n, "safety.joint_max"),
        max_joint_vel=float(s.get("max_joint_vel", 1.5)), max_gripper_rate=float(s.get("max_gripper_rate", 4.0)),
        max_track_err=float(s.get("max_track_err", 0.35)), tcp_z_min=float(s.get("tcp_z_min", 0.003)),
        home_speed=float(s.get("home_speed", 0.4)),
        closure_max=float(g.get("closure_max", 0.9)),
        current_min_mA=None if g.get("current_min_mA") is None else float(g["current_min_mA"]),
        overview=_calib(c.get("overview") or {}, "overview", "T_world_cam"),
        wrist=_calib(c.get("wrist") or {}, "wrist", "T_tcp_cam"),
        kinematics=kin if kin.is_absolute() else ROOT / kin,
        env_overrides=d.get("env") or {},
    )


def env_config(rc: RealConfig, config_path=None, sets=None):
    """EnvConfig = configs/env.yaml (or --config) + real.yaml `env:` + --set (no MuJoCo)."""
    from sim.config import DEFAULT_CONFIG, EnvConfig, _deep_merge, _from_dict, _load_yaml, apply_set
    d = _load_yaml(Path(config_path) if config_path else DEFAULT_CONFIG)
    d = _deep_merge(d, copy.deepcopy(rc.env_overrides))
    for s in sets or []:
        apply_set(d, s)
    return _from_dict(EnvConfig, d)
