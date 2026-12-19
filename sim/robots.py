"""Robot definition for the ROBOTIS OMX follower (LeRobot `omx_follower`).

MJCF: ROBOTIS-GIT/open_manipulator, open_manipulator_description/mujoco/omx/omx.xml (model "omx_f").
Motor table (LeRobot src/lerobot/robots/omx_follower/omx_follower.py):

    LeRobot name    ID  motor        MJCF joint       sim limits [rad] (source)
    shoulder_pan    11  XL430-W250   joint1           +-pi            (extended position mode on HW: no limit)
    shoulder_lift   12  XL430-W250   joint2           -1.868..1.658   (ROBOTIS ros2_control: dxl12 Min/Max Position Limit 830..3129)
    elbow_flex      13  XL430-W250   joint3           -1.571..1.676   (ROBOTIS ros2_control: dxl13 Min/Max Position Limit 1024..3140)
    wrist_flex      14  XL330-M288   joint4           -1.70..1.70     (LeRobot docs example [-54, 59] -> [-1.70, 1.85] rad; made symmetric, see README)
    wrist_roll      15  XL330-M288   joint5           +-pi
    gripper         16  XL330-M288   gripper_joint_1  0 (closed) .. 1.0 (open)  (ROBOTIS SRDF/GUI: close=0, open=1)

The robot model is kept behind RobotConfig so it can still be swapped, but OMX is the only robot.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets" / "robots"

DXL_RESOLUTION = 4096  # ticks / revolution (XL430, XL330)


@dataclass
class RobotConfig:
    name: str
    xml: Path
    root_body: str
    arm_joints: list[str]            # MJCF joints controlled by the arm actuators (same order as actuators)
    arm_actuators: list[str]
    lerobot_names: list[str]         # LeRobot motor names, arm joints then gripper (dataset/action order)
    joint_limits: dict               # {mjcf joint: (lo, hi)} rad; applied to the model (joint range + ctrlrange)
    gripper_actuator: str
    gripper_joint: str               # joint whose qpos is reported as "gripper position"
    gripper_open: float              # joint value for "open"   (cmd 0)
    gripper_closed: float            # joint value for "closed" (cmd 1). HW: current-limited, stalls on the object
    gripper_pregrasp: float          # joint value used while approaching a cube (partially open)
    tcp_body: str                    # body the TCP site + wrist camera are attached to
    tcp_offset: tuple                # TCP position in tcp_body frame (grasp center between the fingers)
    approach_axis: tuple             # tool axis (tcp_body frame) that points straight down at grasp
    closing_axis: tuple              # finger closing direction (tcp_body frame)
    finger_bodies: list[str]         # bodies whose collision geoms get high friction
    home_q: list[float]              # arm joint home configuration
    has_wrist_roll: bool = True      # IK can also match a gripper yaw target
    grasp_closure_max: float = 0.90  # grasp_check: closure (0 open..1 closed) must stay below this (OMX: held cube ~0.73-0.81, empty 1.0)
    grasp_effort_min: float = 0.05   # grasp_check: |actuator effort| [Nm] must exceed this (limit 0.2; held = 0.2, empty ~0)
    notes: str = ""

    # ---- LeRobot unit conversion -------------------------------------------------------------
    # LeRobot omx_follower uses factory calibration (homing_offset=0, range 0..4095, drive_mode=0), so
    # arm joints: RANGE_M100_100 -> v = (raw / 4095) * 200 - 100, gripper: RANGE_0_100 -> v = raw / 4095 * 100.
    # ROBOTIS' ros2_control maps raw 2048 -> 0 rad with the same direction. Assumed (not verified on HW):
    # MJCF joint angle = ROS joint angle, i.e. raw = 2048 + q * 4096 / (2 pi).
    def to_lerobot(self, q_arm, q_gripper, use_degrees: bool = False) -> np.ndarray:
        raw = 2048 + np.append(q_arm, q_gripper) * DXL_RESOLUTION / (2 * np.pi)
        arm = np.rad2deg(np.asarray(q_arm, float)) if use_degrees else raw[:-1] / 4095 * 200 - 100
        return np.append(arm, raw[-1] / 4095 * 100)

    def from_lerobot(self, values, use_degrees: bool = False) -> tuple[np.ndarray, float]:
        v = np.asarray(values, float)
        if use_degrees:
            q_arm = np.deg2rad(v[:-1])
        else:
            q_arm = ((v[:-1] + 100) / 200 * 4095 - 2048) * 2 * np.pi / DXL_RESOLUTION
        q_g = (v[-1] / 100 * 4095 - 2048) * 2 * np.pi / DXL_RESOLUTION
        return q_arm, float(q_g)


OMX = RobotConfig(
    name="omx",
    xml=ASSETS / "omx_f" / "omx_f.xml",
    root_body="link0",
    arm_joints=["joint1", "joint2", "joint3", "joint4", "joint5"],
    arm_actuators=["joint1", "joint2", "joint3", "joint4", "joint5"],
    lerobot_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
    joint_limits={
        "joint1": (-np.pi, np.pi),
        "joint2": (-1.868, 1.658),
        "joint3": (-1.571, 1.676),
        "joint4": (-1.70, 1.70),
        "joint5": (-np.pi, np.pi),
        "gripper_joint_1": (0.0, 1.0),
        "gripper_joint_2": (-1.0, 0.0),
    },
    gripper_actuator="gripper_joint_1",
    gripper_joint="gripper_joint_1",
    # rotary fingers: q=0 tips touching, q~0.2 -> 2.5 cm (cube), q=0.5 -> ~6 cm tip gap, q=1.0 -> fully open (HW "open")
    gripper_open=1.0,
    gripper_closed=0.0,
    gripper_pregrasp=0.5,               # ~6 cm tip gap; fingers stay inside the wrist camera view
    tcp_body="link5",
    tcp_offset=(0.078, -0.0016, 0.0),   # 1.7 cm behind the closed fingertips (x=0.0945)
    approach_axis=(1.0, 0.0, 0.0),
    closing_axis=(0.0, 1.0, 0.0),
    finger_bodies=["link6", "link7"],
    home_q=[0.0, -1.0, 0.6, 1.2, 0.0],
    notes="5-DOF with wrist roll (joint5): gripper yaw can be set independently of the base angle.",
)

ROBOTS = {OMX.name: OMX}


def get_robot(name: str | RobotConfig = "omx") -> RobotConfig:
    if isinstance(name, RobotConfig):
        return name
    if name not in ROBOTS:
        raise KeyError(f"unknown robot {name!r}; available: {list(ROBOTS)}")
    return ROBOTS[name]


def lookat_xyaxes(pos, target, up) -> np.ndarray:
    """MuJoCo camera xyaxes (6,) for a camera at `pos` looking at `target` with approx. `up`."""
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return np.concatenate([x, y])
