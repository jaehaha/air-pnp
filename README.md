# air-pnp

The ROBOTIS **OMX** (LeRobot `omx_follower`) picks a 2.5 cm cube of a given color and drops it into a bowl.
The plan is in [flow.md](private/flow.md). This repo currently has the **MuJoCo simulation environment** only: no SAM3 and no ACT yet.

**Scene rule:** every reset has exactly **12 cubes, 2 each of red, orange, yellow, green, blue, purple**. Colors and the count
never change; only positions and yaw are random. Cubes spawn in a wider area than the robot can reach (`spawn:`),
so some cubes are not pickable; `reach:` defines what the robot can pick.
The **bowl position is random too** (placed first, then the cubes keep clear of it): on the table, fully inside the
overview image, clear of the robot base, and with a reachable place pose (IK for the TCP `bowl.place_height` above the
rim). `bowl.fixed_pos=x,y` pins it for debugging.

## Setup
```bash
uv venv .venv -p 3.12 && uv pip install -p .venv -r requirements.txt
# or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Rendering is headless via EGL by default (`MUJOCO_GL=egl`). Set `MUJOCO_GL=glfw` or `osmesa` to override.

## 학습 환경

ACT training and sim data generation share one conda env, **`air-pnp-train`** (`~/miniconda3/envs/air-pnp-train`).
The `.venv` above stays sim-only.

```bash
conda activate air-pnp-train
export TORCH_HOME=$PWD/checkpoints/torch_home    # offline ImageNet backbone (see below); run from the repo root
```

| Part | Version | Source |
|---|---|---|
| Python | 3.12.16 | conda |
| torch / torchvision | 2.10.0+cu128 / 0.25.0+cu128 (CUDA 12.8, includes sm_120 for the RTX 5080) | https://download.pytorch.org/whl/cu128 |
| LeRobot | 0.5.1, **editable** from `third_party/lerobot` | upstream https://github.com/huggingface/lerobot, tag `v0.5.1`, commit `1396b9fab7aecddd10006c33c47a487ffdcb54b4` |
| sim deps | mujoco 4.1.0, numpy 2.2.6, opencv-python-headless 4.13, pyyaml, imageio, pillow | `requirements.txt` |

- `third_party/` is git-ignored. Use only upstream LeRobot. Do **not** use the easytrainer copy: it is modified to encrypt saved checkpoints.
- No LeRobot extras are installed; ACT needs none.

How it was built (pin torch so pip never swaps it for another build):
```bash
conda create -n air-pnp-train python=3.12
conda activate air-pnp-train
pip install "torch==2.10.*" "torchvision==0.25.*" --index-url https://download.pytorch.org/whl/cu128
printf 'torch==2.10.0+cu128\ntorchvision==0.25.0+cu128\n' > /tmp/torch-pin.txt
git clone --depth 1 --branch v0.5.1 https://github.com/huggingface/lerobot.git third_party/lerobot
pip install -e third_party/lerobot -c /tmp/torch-pin.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -c /tmp/torch-pin.txt
```

**Offline backbone.** LeRobot ACT defaults to `resnet18` + `ResNet18_Weights.IMAGENET1K_V1`, which torchvision looks up in
`$TORCH_HOME/hub/checkpoints/`. `checkpoints/torch_home/hub/checkpoints/resnet18-f37072fd.pth` is a symlink to
`checkpoints/act/backbone/resnet18-f37072fd.pth` (sha256 `f37072fd…`; see `checkpoints/act/README.md`). With
`TORCH_HOME` set as above, nothing is downloaded. To recreate the link:
```bash
mkdir -p checkpoints/torch_home/hub/checkpoints
ln -sf $PWD/checkpoints/act/backbone/resnet18-f37072fd.pth checkpoints/torch_home/hub/checkpoints/
```
Each camera and mask image goes through the same 3-channel backbone, so store 1-channel masks repeated to 3 channels.

## Run
```bash
.venv/bin/python scripts/preview.py                         # quick look at the scene/cameras -> outputs/preview/
.venv/bin/python scripts/render_samples.py                  # sample overview/wrist renders + cameras.json -> outputs/samples/
.venv/bin/python scripts/scripted_pick.py --episodes 20     # color -> farthest reachable cube (perception) -> IK pick -> bowl
                                                            # + perceived bowl center -> place; video -> outputs/scripted_pick.mp4
                                                            # --target gt = GT cube + GT bowl
```
Every script accepts `--config <yaml>` (default `configs/env.yaml`) and `--set key=value ...`.

## Color-prompt target masking demo (flow.md step 1, HSV stand-in for SAM3)
Scene: the default scene. `configs/mask_demo.yaml` only contains `base: env.yaml` (no overrides); it exists so the demo
has its own config file to edit.
```bash
.venv/bin/python scripts/mask_demo.py --color red                 # -> outputs/mask_demo/seed0_red.png (+ _mask.png/.npy)
.venv/bin/python scripts/mask_demo.py --color red --debug         # + GT target ring, mask->3D point, idx:area labels
.venv/bin/python scripts/mask_demo.py --color red --seed 7        # another random scene
.venv/bin/python scripts/mask_demo.py --interactive               # type colors; r = new scene, q = quit
.venv/bin/python scripts/mask_demo.py --batch 50                  # accuracy vs GT; failures -> outputs/mask_demo/batch_failures/
```
The image shows the target cube's faces filled in cyan (the mask covers the lit top and the shaded side faces),
thin outlines for the other candidates (white = reachable, gray = unreachable), the binary mask, and a zoom.
Pipeline (no GT used; `perception/pipeline.py: TargetFinder`, also used by scripted_pick): strict HSV seed + connected
components, grown into the darker shaded faces, holes filled (`perception/segment.py`, swappable `Segmenter`)
-> mask centroid ray ∩ cube-center plane = 3D
(`perception/select.py`) -> reachability filter (`reach:` radius + IK for pre-grasp and grasp; `planning/reach.py`)
-> farthest = smallest mask area among the reachable ones ("farthest" is a priority; any reachable cube of the
prompted color is a correct pick, and "no reachable {color} cube" is correct when none is reachable).
Options under `perception:`: `select_rule` (farthest/nearest), `rank_by` (area/distance), `reach_filter`, `plane_z`,
`grow_v_min` (shaded-face growth, null = off), and per-color `hsv` ranges (OpenCV H 0..179, S/V 0..255).
Orange shares its hue with the table and the brown bowl; the S/V floors in `sim/config.py` separate them.

**Bowl perception** (prompt `"bowl"`, `TargetFinder.find_bowl`): the brown bowl's own HSV range (`perception.bowl_hsv`)
-> largest bowl-sized convex blob, holes filled, cube-colored pixels removed -> mask of rim + inner/outer walls + bottom.
Center: fit of the known bowl shape's projected silhouette (convex hull of the projected rim and bottom circles) to the
mask (`perception/bowl.py`); `perception.bowl_center_z=<z>` uses the mask centroid ray ∩ plane z instead.
scripted_pick (perception) uses the perceived bowl center for the coarse move above the bowl, then releases.

## ACT demo recording (LeRobot dataset)

Scripted expert → LeRobot v0.5.1 datasets for ACT-grasp / ACT-place. Spec: [docs/act_data_spec.md](docs/act_data_spec.md).
Run it in the training env:

```bash
P=~/miniconda3/envs/air-pnp-train/bin/python
$P scripts/record_demos.py --policy grasp --episodes 10 --out data/act_grasp_test   # --seed N = first scene seed
$P scripts/record_demos.py --policy place --episodes 10 --out data/act_place_test
$P scripts/record_demos.py --check data/act_grasp_test   # load with LeRobotDataset, episode0_check.mp4, exact open-loop replay
```

- 30 fps (= `sim.control_hz`, the real C270's rate at 640×480), 640×480. One env.step = one frame.
- Features: overview / wrist RGB plus overview_mask / wrist_mask (GT segmentation, 0/255 × 3 channels, AV1; threshold > 127), observation.state (6), action (6, joint targets, gripper 1 open … 0 closed), debug.*.
- Per-episode metadata goes to `meta/air_pnp_episodes.jsonl`. Failed episodes are kept with `success=false`.

## 환경 수정하기

All environment parameters are in **`configs/env.yaml`**: overview camera, wrist camera mount, robot base position/rotation,
table, bowl, cubes (size/colors/spacing), cube spawn area (`spawn:`), robot reach (`reach:`), and resolution. Units are meters and degrees.
World frame: table top at z = 0, robot base at the origin by default, +x points forward from the robot.

You can edit the file directly, or override keys from the command line without touching it
(lists are comma-separated, no spaces): `--set overview_cam.pos=0.45,0.30,0.55 table.color=0.3,0.3,0.3,1`

**1. Preview** (takes a few seconds): renders the overview, the wrist camera at home and at pre-grasp, and a top-down debug view.
The top-down view shows the robot base, spawn area (blue), reach (green), bowl and its keep-out, the overview camera
position + field of view, and the cubes (filled dot = reachable).
```bash
.venv/bin/python scripts/preview.py
# result: outputs/preview/preview.png  (top-left overview | top-right top-down / bottom wrist@home | wrist@pre-grasp)
```

**2. Change the overview camera** (position, look-at point, vertical field of view):
```bash
.venv/bin/python scripts/preview.py --set overview_cam.pos=0.45,0.30,0.55 overview_cam.lookat=0.12,0,0 overview_cam.fovy=55
```

**2-1. Set the overview camera with the mouse in the viewer** (needs a display):
```bash
.venv/bin/python scripts/camera_tool.py                       # edits configs/env.yaml (my config: --config configs/my_env.yaml)
```
The viewer opens looking through the current overview camera. Left drag = rotate, right drag = pan, scroll = zoom.
Press **F9** to print the current view as `overview_cam` values, and **F10** to save it into the config (this also re-renders `outputs/preview/`).
Check the result with `preview.py`.

**3. Move the robot base** (position + rotation about z). The spawn area and reach move with the base.
```bash
.venv/bin/python scripts/preview.py --set robot.base_pos=0.05,0.02,0 robot.base_yaw_deg=15
```

**4. Change the table color** (RGBA, 0..1):
```bash
.venv/bin/python scripts/preview.py --set table.color=0.25,0.25,0.25,1
```

**5. Keep the changes in your own config and use it for everything**:
```bash
cp configs/env.yaml configs/my_env.yaml        # then edit configs/my_env.yaml
.venv/bin/python scripts/preview.py --config configs/my_env.yaml
.venv/bin/python scripts/scripted_pick.py --config configs/my_env.yaml --episodes 20
.venv/bin/python scripts/scripted_pick.py --config configs/my_env.yaml --set spawn.radius=0.08,0.24 --episodes 50 --no-video
```

**6. Interactive viewer** (needs a display). `preview.py` writes the scene with the current cube layout to `outputs/preview/scene.xml`:
```bash
.venv/bin/python -m mujoco.viewer --mjcf=outputs/preview/scene.xml
# or open it straight from the preview:
.venv/bin/python scripts/preview.py --viewer
```
In the viewer, open the camera menu to switch between `overview`, `wrist` and `topdown`.

Other useful keys: `cubes.per_color`, `cubes.min_spacing`, `cubes.colors.<name>=r,g,b,a`, `bowl.pos=x,y`,
`bowl.top_diameter`, `bowl.bottom_diameter`, `bowl.height` (real bowl: top 10.5 cm, bottom 7.7 cm, height 5.7 cm),
`bowl.fixed_pos=x,y`, `bowl.spawn_radius=rmin,rmax`, `bowl.spawn_angle_deg=a0,a1`, `bowl.place_height`,
`spawn.radius=rmin,rmax`, `spawn.angle_deg=a0,a1`, `reach.radius=rmin,rmax`, `render.width=1280 render.height=960`,
`robot.wrist_cam.pos=x,y,z robot.wrist_cam.lookat=x,y,z robot.wrist_cam.fovy=85`.
An unknown key is an error that lists the valid keys.

## Layout
```
configs/env.yaml   all environment parameters (edit this)
configs/mask_demo.yaml   color-masking demo config (base: env.yaml, no overrides)
sim/
  assets/robots/omx_f/   official ROBOTIS MJCF + meshes (Apache-2.0, see LICENSE.ROBOTIS, SOURCE_COMMIT)
  config.py      dataclasses mirroring env.yaml; load_config(), --config/--set handling
  robots.py      OMX RobotConfig: joint limits, gripper, TCP, LeRobot names + unit conversion
  scene.py       MjSpec scene: table, robot (base pose), 12 colored cubes, bowl, lights, overview/wrist/topdown cameras
  env.py         PickPlaceEnv: reset/step, joints, gripper, FK/IK, GT cube poses, rendering, camera K/extrinsics, XML export
perception/
  segment.py     Segmenter interface + HSV color segmenter (connected components, area/solidity filter, merge split)
  select.py      target selection (farthest/nearest), pixel ray, ray ∩ plane, projection
  pipeline.py    TargetFinder: color prompt -> segment -> 3D -> reach filter -> target; find_bowl -> bowl mask + center
  bowl.py        bowl center by silhouette fit of the known bowl shape
planning/
  reach.py       reachability check (reach radius + IK for pre-grasp and grasp)
  ik.py          DLS IK on the TCP site: position + gripper pointing straight down + gripper yaw (wrist roll)
  trajectory.py  min-jerk joint interpolation, Cartesian straight lines via IK (optional yaw interpolation)
  motions.py     grasp / place motion generators -> action lists (approach, grasp, move_above_bowl, release, go_home)
scripts/         preview.py, camera_tool.py, render_samples.py, scripted_pick.py, mask_demo.py
checkpoints/ data/ outputs/   (git-ignored)
```

## Env API (short)
```python
from sim import PickPlaceEnv
env = PickPlaceEnv("configs/env.yaml", sets=["spawn.radius=0.08,0.24"])   # or PickPlaceEnv() for the default config
obs, info = env.reset(seed=0)   # 12 cubes at random non-overlapping positions/yaws; obs has qpos, gripper, overview, wrist images
env.cube_poses()                # [{'id','color','pos','quat','yaw'}] ground truth (cube i always has color env.cube_colors[i])
env.cube_reachable(i)           # GT: reach radius + IK for pre-grasp and grasp
env.farthest_reachable_cube("red")   # GT target rule: reachable red cube farthest from the overview camera (or None)
env.bowl_xy; env.bowl_place_pos()    # GT bowl center (random per reset) and the place pose (TCP target) above it
env.step(np.append(q_arm, grip))  # 5 joint targets [rad] + gripper JOINT target (1.0 open .. 0.0 closed; = ACT action); 30 Hz
env.control_hz, env.control_dt, env.steps(seconds)   # 30 Hz control (17 physics substeps of 1/510 s)
env.grip_open, env.grip_closed, env.grip_pregrasp   # gripper joint values; gripper_cmd_to_joint(c) / gripper_joint_to_cmd(q)
env.get_joint_positions(); env.get_gripper_state()   # {'position','velocity','closure','effort','effort_limit'}
env.render_segmentation("wrist"); env.cube_mask(i, "wrist"); env.bowl_mask("overview")   # GT masks, aligned with render()
env.grasp_check()               # gripper-value check: stopped before full close + effort
env.fk(q); env.ik(xyz, yaw=cube_yaw)             # TCP pose / IK with the gripper pointing straight down
env.render("overview" | "wrist" | "topdown", w, h); env.camera_intrinsics(); env.camera_extrinsics()   # OpenCV convention
env.robot.to_lerobot(q_arm, q_gripper)           # sim radians -> LeRobot omx_follower action units
env.cube_in_bowl(i); env.save_xml("scene.xml")
```

## OMX model notes
- **Model**: `omx.xml` (model `omx_f`) from ROBOTIS-GIT/open_manipulator. LeRobot's `omx_follower` points to the same repo.
- **Joints**:

  | LeRobot | ID | Motor | MJCF |
  |---|---|---|---|
  | `shoulder_pan` | 11 | XL430-W250 | `joint1` |
  | `shoulder_lift` | 12 | XL430-W250 | `joint2` |
  | `elbow_flex` | 13 | XL430-W250 | `joint3` |
  | `wrist_flex` | 14 | XL330-M288 | `joint4` |
  | `wrist_roll` | 15 | XL330-M288 | `joint5` (roll about the tool axis) |
  | `gripper` | 16 | XL330-M288 | `gripper_joint_1` (`gripper_joint_2` mimics it) |

  This matches the MJCF actuator classes (XL430 for joints 1–3, XL330 for the rest).
- **Joint limits**: the stock MJCF has ±2π placeholders. The sim replaces them:
  - joint2 −1.868..1.658 rad and joint3 −1.571..1.676 rad. These are the ROBOTIS ros2_control motor position limits (830..3129 and 1024..3140 ticks).
  - joint4 ±1.70 rad. This is a guess based on LeRobot's docs example `wrist_flex: [-54, 59]`, which is ≈ −1.70..1.85 rad. It is made symmetric because the sign mapping is unverified.
  - joint1 and joint5 ±π. On the hardware they run in extended position mode with no limit.
  - LeRobot's own note says the range differs slightly from arm to arm, so measure yours: `lerobot-find-joint-limits`.
- **Gripper**: two rotary fingers. Joint value 0 = closed (tips touching) and 1.0 = open, from the ROBOTIS SRDF and GUI.
  The sim approaches the cube at 0.5 (about a 6 cm gap), so the fingers stay inside the wrist camera view.
  On hardware the gripper runs in current-based position mode (goal current 600), so it stalls on the cube.
  The sim models this as a 0.2 Nm force limit. A held 2.5 cm cube reads q ≈ 0.19–0.27 with |effort| = 0.2; an empty close reads q = 0 with effort ≈ 0.
  `grasp_check` requires closure < 0.90 (q > 0.1) and |effort| > 0.05.
- **LeRobot units** (`to_lerobot` / `from_lerobot`):
  - LeRobot uses factory calibration (range 0..4095, homing 0). Arm joints are mapped to −100..100 (or degrees with `use_degrees`); the gripper is mapped to 0..100.
  - The sim assumes raw tick 2048 = 0 rad with the same direction as the MJCF. This is the ROBOTIS ros2_control convention and has **not** been verified on hardware.
  - Under that assumption the gripper reads closed ≈ 50.0, holding a cube ≈ 54, open ≈ 65.9.
- **Reach** with the gripper pointing straight down: the 6 cm pre-grasp height (TCP z = 0.085) is reachable for r ≈ 0.06–0.24 m from the base.
  `reach.radius` is 0.08–0.23 m. Cubes spawn at r 0.08–0.26 m all around the base, ≥ 6 cm apart, ≥ 3.5 cm from the base hull
  (12×15 cm), away from the bowl and the table edge, fully inside the overview image, and no part of the cube hidden by the robot (home pose) or the bowl
  (`spawn.unoccluded`, `spawn.unoccluded_by_bowl`; ray tests to the cube's corners/edges with a 3 mm margin).
  Over 100 resets (random bowl): 8.6 reachable cubes on average (min 5); a given color has no reachable cube 7.7% of the time.
- **Wrist camera**: LeRobot's docs only show a single `front` OpenCV camera (640×480 @ 30 fps); no wrist mount is specified.
  The sim mounts it on top of the gripper motor (link5 frame pos (0.045, 0, 0.072), looking at (0.13, 0, −0.005), fovy 85).
  At pre-grasp the target cube is centered between the fingers, about one cube length past the fingertips in the image.
  It can't sit exactly between the tips: the cube is ~5 cm beyond them along the view direction. The motor top covers the bottom ~15% of the image.
- Cube mass 10 g, friction 1.0 (fingers 1.5), elliptic cones and noslip.
