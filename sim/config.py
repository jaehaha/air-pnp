"""Environment configuration: nested dataclasses that mirror configs/env.yaml.

    cfg = load_config("configs/env.yaml", sets=["overview_cam.pos=0.5,0.2,0.5", "table.color=0.3,0.3,0.3,1"])

World frame: table top at z = 0. The robot base sits at robot.base_pos with yaw robot.base_yaw_deg.
Cube spawn region (spawn:) and the robot's reach (reach:) are separate; both are polar around the robot base.
"""
from __future__ import annotations

import argparse
import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "env.yaml"


@dataclass
class WristCamConfig:
    pos: list = field(default_factory=lambda: [0.045, 0.0, 0.072])     # in robot TCP-body (link5) frame
    lookat: list = field(default_factory=lambda: [0.13, 0.0, -0.005])  # point it looks at, same frame
    up: list = field(default_factory=lambda: [1.0, 0.0, 0.0])          # approx. image-up direction, same frame
    fovy: float = 85.0


@dataclass
class RobotSetupConfig:
    name: str = "omx"
    base_pos: list = field(default_factory=lambda: [0.0, 0.0, 0.0])    # world position of the robot base
    base_yaw_deg: float = 0.0                                          # rotation about z
    home_q: list | None = None                                         # None -> robot default
    wrist_cam: WristCamConfig = field(default_factory=WristCamConfig)


@dataclass
class OverviewCamConfig:
    pos: list = field(default_factory=lambda: [0.48, 0.20, 0.50])      # world position
    lookat: list = field(default_factory=lambda: [0.10, -0.02, 0.02])  # world point it looks at
    fovy: float = 50.0                                                 # vertical field of view [deg]


@dataclass
class TableConfig:
    size: list = field(default_factory=lambda: [0.70, 0.80])           # x, y [m]
    center: list = field(default_factory=lambda: [0.15, 0.0])          # x, y [m]
    color: list = field(default_factory=lambda: [0.62, 0.50, 0.38, 1.0])  # RGBA 0..1
    height: float = 0.75                                               # table top above the floor [m]
    friction: list = field(default_factory=lambda: [1.0, 0.01, 0.0005])


@dataclass
class BowlConfig:
    fixed_pos: list | None = None                                      # x, y (world) for debugging; None = random every reset
    top_diameter: float = 0.105                                        # diameter at the top rim [m] (user spec)
    bottom_diameter: float = 0.077                                     # diameter at the bottom [m] (user spec)
    height: float = 0.057                                              # real bowl ~5.7 cm (user-confirmed)
    color: list = field(default_factory=lambda: [0.40, 0.26, 0.13, 1.0])   # brown
    # random placement (center, polar around the robot base, base frame); sampled before the cubes
    spawn_radius: list = field(default_factory=lambda: [0.10, 0.26])
    spawn_angle_deg: list = field(default_factory=lambda: [-180.0, 180.0])
    base_clearance: float = 0.02                                       # min rim distance from the robot base footprint [m]
    table_margin: float = 0.02                                         # min rim distance from the table edge [m]
    overview_margin_px: int = 10                                       # whole bowl inside the overview image by this margin
    place_height: float = 0.05                                         # place pose: TCP this far above the rim (held cube clears it)


@dataclass
class CubesConfig:
    per_color: int = 2                                                 # cubes per color; every reset has all of them
    size: float = 0.025                                                # edge length [m]
    mass: float = 0.010                                                # [kg]
    friction: list = field(default_factory=lambda: [1.0, 0.01, 0.0005])
    min_spacing: float = 0.06                                          # min center distance [m]
    yaw_range_deg: list = field(default_factory=lambda: [-45.0, 45.0])
    colors: dict = field(default_factory=lambda: {                     # name -> RGBA; names = SAM3 prompts
        "red": [0.85, 0.10, 0.10, 1.0],
        "orange": [1.00, 0.50, 0.05, 1.0],
        "yellow": [0.95, 0.85, 0.10, 1.0],
        "green": [0.10, 0.65, 0.20, 1.0],
        "blue": [0.10, 0.30, 0.85, 1.0],
        "purple": [0.55, 0.20, 0.70, 1.0],
    })


def cube_color_list(cubes) -> list:
    """Fixed color of every cube body: each palette color repeated per_color times (cube i -> list[i])."""
    return [c for c in cubes.colors for _ in range(int(cubes.per_color))]


@dataclass
class SpawnConfig:
    """Where cubes are placed at reset (may be larger than what the robot can reach)."""
    radius: list = field(default_factory=lambda: [0.08, 0.26])         # from robot base [m]
    angle_deg: list = field(default_factory=lambda: [-180.0, 180.0])   # in robot base frame (0 = base +x)
    bowl_clearance: float = 0.045                                      # min cube distance from bowl rim [m]
    base_clearance: float = 0.035                                      # min cube distance from the robot base footprint [m]
    overview_margin_px: int | None = 15                                # whole cube inside the overview image by this margin (None = off)
    table_margin: float = 0.03                                         # min cube distance from the table edge [m]
    unoccluded: bool = True                                            # reject spots where the robot (home pose) hides any part of the cube
    unoccluded_by_bowl: bool = True                                    # reject spots where the bowl hides any part of the cube in the overview


@dataclass
class ReachConfig:
    """What the robot can pick: reach radius + IK for pre-grasp and grasp with the gripper pointing down."""
    radius: list = field(default_factory=lambda: [0.08, 0.23])         # from robot base [m]
    pregrasp_height: float = 0.06                                      # TCP above cube top at pre-grasp [m]
    grasp_dz: float = 0.008                                            # TCP above cube center at grasp [m]


@dataclass
class RenderConfig:
    width: int = 640
    height: int = 480


@dataclass
class SimConfig:
    control_hz: int = 30                                               # control rate = camera/dataset fps (C270: 30 fps @ 640x480)
    substeps: int = 17                                                 # physics steps per control step (timestep = 1/510 s ~ 1.96 ms)
    finger_friction: list = field(default_factory=lambda: [1.5, 0.02, 0.001])

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def timestep(self) -> float:
        return 1.0 / (self.control_hz * self.substeps)


@dataclass
class PerceptionConfig:
    segmenter: str = "hsv"                                             # "hsv" (later: "yolo_seg", "sam3")
    select_rule: str = "farthest"                                      # "farthest" = smallest mask area, "nearest" = largest
    rank_by: str = "area"                                              # "area" (mask area, flow.md rule) or "distance" (mask->3D distance to camera)
    reach_filter: bool = True                                          # drop candidates the robot can't reach (see reach:) before selecting
    min_area_px: int = 40                                              # drop blobs smaller than this
    max_area_px: int = 20000
    min_solidity: float = 0.6                                          # area / convex hull area (drops thin/ragged blobs)
    split_merged: bool = True                                          # split blobs much larger than one projected cube
    merged_ratio: float = 1.6                                          # blob area / expected single-cube area to count as merged
    grow_v_min: int | None = 40                                        # face fill: grow each seed blob (strict HSV) into adjacent darker pixels
                                                                       # with the same H/S limits and V >= this (shaded side faces); None = off
    plane_z: float | None = None                                       # mask centroid ray ∩ z = plane_z; None = cube center height
                                                                       # (visible-face centroid ~ cube center: 0.13 cm err vs 0.86 cm with the top plane)
    # bowl (prompt "bowl"): brown, same hue as orange/table but S 159-177 (orange faces S >= 194, lit table S <= 102).
    # The largest blob in range with a bowl-sized area and convex shape; pixels of any cube color are excluded.
    bowl_hsv: list = field(default_factory=lambda: [[[11, 150, 25], [18, 185, 170]]])
    bowl_area_px: list = field(default_factory=lambda: [800, 10000])
    bowl_min_solidity: float = 0.85
    bowl_center_z: float | None = None                                 # None: fit the known bowl silhouette (0.14 cm err); a number:
                                                                       # mask centroid ray ∩ z (best plane ~0.045: 0.19 cm, rim 0.057: 0.78 cm)
    # OpenCV HSV (H 0..179, S/V 0..255). Each color: list of [lo, hi] ranges, lo/hi = [H, S, V].
    hsv: dict = field(default_factory=lambda: {
        # measured on renders: table H 14-16, S <= 102; cube faces S ~200-230. S >= 160 (~midpoint) for the
        # table-like hues rejects the table and anti-aliased cube/table edge pixels (<50% cube) -> tighter masks
        "red":    [[[0, 160, 60], [7, 255, 255]], [[172, 160, 60], [179, 255, 255]]],
        # orange shares the hue of the table (H 15) and the brown bowl (H 15, S 168-174, V 43-139): seed with
        # S >= 180, V >= 100 (orange faces: S >= 194, V >= 120); darker shaded faces are added by growth (grow_v_min)
        "orange": [[[10, 180, 100], [22, 255, 255]]],
        "yellow": [[[23, 160, 60], [36, 255, 255]]],
        "green":  [[[50, 100, 50], [80, 255, 255]]],
        "blue":   [[[100, 100, 50], [125, 255, 255]]],
        "purple": [[[130, 80, 50], [160, 255, 255]]],
    })


@dataclass
class VerifyConfig:                      # grip verification after the lift (main/verify.py GripperVerifier)
    verifier: str = "gripper"            # "gripper" (gripper value + wrist cube mask) | "vlm" (later)
    hold_s: float = 0.3                  # still hold after the lift = final check window [s]
    dist_max: float = 0.5                # wrist blob center within dist_max * projected cube side of the expected point
    area_min: float = 0.8                # wrist blob area >= area_min * side^2
    lift_frac: float = 0.8               # fraction of lift frames that must be ok
    area_cv_max: float = 0.2             # hold-frame area std/mean


@dataclass
class PipelineConfig:                    # main/run_pipeline.py (flow.md steps 0-6)
    max_retries: int = 2                 # grasp retries after a failed grip check
    grasp_timeout_s: float = 8.0         # ACT-grasp timeout (env.steps(s) -> control steps)
    place_timeout_s: float = 5.0         # ACT-place timeout
    done_hold_s: float = 0.2             # a done condition must hold this long
    place_settle_s: float = 0.5          # gripper open this long = cube released and settled
    verify: VerifyConfig = field(default_factory=VerifyConfig)


@dataclass
class EnvConfig:
    robot: RobotSetupConfig = field(default_factory=RobotSetupConfig)
    overview_cam: OverviewCamConfig = field(default_factory=OverviewCamConfig)
    table: TableConfig = field(default_factory=TableConfig)
    bowl: BowlConfig = field(default_factory=BowlConfig)
    cubes: CubesConfig = field(default_factory=CubesConfig)
    spawn: SpawnConfig = field(default_factory=SpawnConfig)
    reach: ReachConfig = field(default_factory=ReachConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    render_obs: bool = True                                            # include images in env observations


# ---------------------------------------------------------------------------------------------- loading
def _from_dict(cls, d: dict, path: str = ""):
    hints = typing.get_type_hints(cls)
    obj = cls()
    for k, v in (d or {}).items():
        if k not in hints:
            valid = ", ".join(f.name for f in dataclasses.fields(cls))
            raise KeyError(f"unknown config key '{path}{k}' (valid: {valid})")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            setattr(obj, k, _from_dict(type(cur), v, f"{path}{k}."))
        elif isinstance(cur, dict) and isinstance(v, dict) and k == "hsv":
            setattr(obj, k, {**cur, **v})   # partial HSV tables override per color
        else:
            setattr(obj, k, v)
    return obj


def _parse_value(s: str):
    if "," in s:
        return [yaml.safe_load(x) for x in s.split(",") if x.strip() != ""]
    return yaml.safe_load(s)


def apply_set(d: dict, item: str) -> None:
    """Apply one 'a.b.c=value' override to a nested dict (lists as comma-separated values)."""
    if "=" not in item:
        raise ValueError(f"--set expects key=value, got {item!r}")
    key, val = item.split("=", 1)
    parts = key.strip().split(".")
    node = d
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = _parse_value(val.strip())


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_yaml(path: Path) -> dict:
    """Load YAML; a top-level `base: other.yaml` key loads that file first (relative path) and merges on top."""
    d = yaml.safe_load(path.read_text()) or {}
    base = d.pop("base", None)
    if base:
        d = _deep_merge(_load_yaml((path.parent / base).resolve()), d)
    return d


def load_config(path: str | Path | None = None, sets: list[str] | None = None) -> EnvConfig:
    """Load a YAML config (default configs/env.yaml), apply --set overrides, return EnvConfig."""
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(path)
    d = _load_yaml(path)
    for s in sets or []:
        apply_set(d, s)
    return _from_dict(EnvConfig, d)


def to_dict(cfg: EnvConfig) -> dict:
    return dataclasses.asdict(cfg)


def add_config_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="environment YAML (default: configs/env.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config keys, e.g. --set overview_cam.pos=0.5,0.2,0.5 table.color=0.3,0.3,0.3,1")


def config_from_args(args) -> EnvConfig:
    return load_config(args.config, args.set)
