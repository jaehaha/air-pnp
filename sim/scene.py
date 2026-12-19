"""Builds the MuJoCo scene (robot + table + cubes + bowl + cameras + lights) with MjSpec.

World frame: table top at z = 0, z up. Robot base at cfg.robot.base_pos / base_yaw_deg.
Cameras: "overview" (fixed), "wrist" (on the gripper), "topdown" (orthographic debug view of the table).
"""
from __future__ import annotations

import mujoco
import numpy as np

from .config import EnvConfig, cube_color_list
from .robots import RobotConfig, lookat_xyaxes


def _set_lookat(cam, pos, lookat, up):
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = list(lookat_xyaxes(pos, lookat, up))


def topdown_extent(cfg: EnvConfig) -> float:
    """Half-height [m] of the area shown by the orthographic top-down camera (covers the table)."""
    tx, ty = cfg.table.size
    aspect = cfg.render.width / cfg.render.height
    return 0.55 * max(tx, ty / aspect)


def build_spec(robot: RobotConfig, cfg: EnvConfig) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(robot.xml))
    spec.modelname = f"{robot.name}_pnp"
    spec.option.timestep = cfg.sim.timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3       # reduces slow slip of grasped objects
    spec.visual.global_.offwidth = max(cfg.render.width, 1280)
    spec.visual.global_.offheight = max(cfg.render.height, 960)
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.quality.shadowsize = 4096
    spec.stat.center = [cfg.table.center[0], cfg.table.center[1], 0.1]
    spec.stat.extent = 0.8

    wb = spec.worldbody

    # remove the red debug marker box on end_effector_link (would look like a red cube to a detector)
    for g in list(spec.geoms):
        if list(g.rgba) == [1.0, 0.0, 0.0, 1.0] and g.contype == 0:
            spec.delete(g)

    # robot appearance: slightly lighter grey so it is visible on images
    for g in spec.geoms:
        if g.rgba[0] == 0.2 and g.rgba[1] == 0.2:
            g.rgba = [0.25, 0.25, 0.27, 1.0]

    # robot base pose
    root = spec.body(robot.root_body)
    yaw = np.deg2rad(cfg.robot.base_yaw_deg)
    root.pos = list(np.asarray(cfg.robot.base_pos, float) + np.asarray(root.pos))
    root.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    # finger friction
    for bname in robot.finger_bodies:
        for g in spec.body(bname).geoms:
            if g.contype or g.conaffinity:
                g.friction = list(cfg.sim.finger_friction)
                g.condim = 4

    # real joint limits (the stock MJCF has +-2pi placeholders); actuators with inheritrange follow the joint
    for jname, (lo, hi) in robot.joint_limits.items():
        spec.joint(jname).range = [lo, hi]

    # TCP site
    tcp = spec.body(robot.tcp_body)
    tcp.add_site(name="tcp", pos=list(robot.tcp_offset), size=[0.004, 0, 0], rgba=[1, 0, 0, 0.0], group=4)

    # cameras
    wc = cfg.robot.wrist_cam
    cam = tcp.add_camera(name="wrist", pos=list(wc.pos), fovy=wc.fovy)
    _set_lookat(cam, wc.pos, wc.lookat, wc.up)
    oc = cfg.overview_cam
    cam = wb.add_camera(name="overview", pos=list(oc.pos), fovy=oc.fovy)
    _set_lookat(cam, oc.pos, oc.lookat, (0, 0, 1))
    cx, cy = cfg.table.center
    cam = wb.add_camera(name="topdown", pos=[cx, cy, 2.0], fovy=2 * topdown_extent(cfg))
    cam.proj = mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC   # fovy = visible height in meters
    _set_lookat(cam, [cx, cy, 2.0], [cx, cy, 0.0], (1, 0, 0))  # image up = world +x

    # floor + table (table top at z=0)
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.35, 0.35, 0.38],
                     rgb2=[0.30, 0.30, 0.33], width=256, height=256)
    spec.add_material(name="floor_mat", textures=["", "floor_tex"], texrepeat=[6, 6], texuniform=True)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05],
                pos=[0, 0, -cfg.table.height], material="floor_mat")
    tx, ty = cfg.table.size
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[tx / 2, ty / 2, 0.02],
                pos=[cx, cy, -0.02], rgba=list(cfg.table.color), friction=list(cfg.table.friction))
    for sx in (-1, 1):  # legs (visual only)
        for sy in (-1, 1):
            wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0,
                        size=[0.02, 0.02, (cfg.table.height - 0.04) / 2],
                        pos=[cx + sx * (tx / 2 - 0.04), cy + sy * (ty / 2 - 0.04), -0.04 - (cfg.table.height - 0.04) / 2],
                        rgba=[0.3, 0.3, 0.3, 1])

    # cubes (free bodies): per_color cubes of every color, fixed colors; positions are randomized at reset
    c = cfg.cubes
    h = c.size / 2
    for i, color in enumerate(cube_color_list(c)):
        b = wb.add_body(name=f"cube{i}", pos=[cx, cy + 0.3 + 0.05 * i, h])
        b.add_freejoint(name=f"cube{i}_joint")
        b.add_geom(name=f"cube{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], mass=c.mass,
                   rgba=list(c.colors[color]), friction=list(c.friction), condim=4, solref=[0.01, 1], priority=1)

    # bowl: tapered (bottom disk + ring of tilted wall segments), static body; env.reset moves it (model.body_pos).
    # Diameters = wall mid-surface.
    bw = cfg.bowl
    rb, rt = bw.bottom_diameter / 2, bw.top_diameter / 2
    flare = np.arctan2(rt - rb, bw.height)                  # outward wall tilt from vertical
    bxy = bw.fixed_pos if bw.fixed_pos is not None else [cx, cy]
    bowl = wb.add_body(name="bowl", pos=[bxy[0], bxy[1], 0])
    t = 0.004
    # bottom disk. VISUAL = the original 4 mm cylinder (renders / masks unchanged), no collisions.
    # COLLISION = an invisible (geom group 3) convex 64-gon prism, same radius, inner surface at z = t (unchanged),
    # extended downward into the table to BOTTOM_T thick (static vs static: no contact). Why (place diagnosis
    # 2026-12-15): a cube dropped ~7 cm landed with a few mm of soft penetration, and the general convex box-cylinder
    # collider then sometimes returned a SIDEWAYS normal with a ~4-6 cm fake depth -> lateral impulse -> cube ejected
    # from the bowl (~2-3 % of place drops). Polytope-polytope penetration is exact; a thicker cylinder or a stiffer
    # solref alone did not remove it.
    BOTTOM_T, BOTTOM_N = 0.016, 64
    r_bot = rb + t / 2
    bowl.add_geom(name="bowl_bottom_visual", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[r_bot, t / 2, 0], pos=[0, 0, t / 2], rgba=list(bw.color), contype=0, conaffinity=0)
    ang = 2 * np.pi * np.arange(BOTTOM_N) / BOTTOM_N
    ring = np.stack([r_bot * np.cos(ang), r_bot * np.sin(ang)], 1)          # vertices on the circle
    verts = np.concatenate([np.c_[ring, np.full(BOTTOM_N, t)], np.c_[ring, np.full(BOTTOM_N, t - BOTTOM_T)]])
    spec.add_mesh(name="bowl_bottom_mesh", uservert=verts.ravel().tolist())
    bowl.add_geom(name="bowl_bottom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="bowl_bottom_mesh",
                  group=3, rgba=list(bw.color))
    nseg = 24
    wall_len = bw.height / np.cos(flare)
    r_mid = (rb + rt) / 2
    seg_w = np.pi * (rt + t) / nseg + 0.001                 # half-width: segments overlap at the rim
    for k in range(nseg):
        a = 2 * np.pi * k / nseg
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]),
                           np.array([np.cos(flare / 2), 0, np.sin(flare / 2), 0]))
        bowl.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[t / 2, seg_w, wall_len / 2],
                      pos=[r_mid * np.cos(a), r_mid * np.sin(a), t / 2 + bw.height / 2],
                      quat=list(quat), rgba=list(bw.color))

    # lights
    wb.add_light(name="key", pos=[0.3, 0.4, 1.2], dir=[-0.15, -0.35, -1.0], castshadow=True,
                 diffuse=[0.65, 0.65, 0.62], specular=[0.1, 0.1, 0.1], cutoff=60, exponent=1)
    wb.add_light(name="fill", pos=[0.6, -0.4, 0.9], dir=[-0.5, 0.4, -1.0], castshadow=False,
                 diffuse=[0.30, 0.30, 0.32], specular=[0, 0, 0], cutoff=70)
    return spec
