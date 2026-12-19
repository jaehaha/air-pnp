# ACT demo data spec (air-pnp)

Source: downloader's spec (relayed by manager, 2026-12-13); fps changed to 30 by user decision the same day. Implemented by `scripts/record_demos.py`.

## Format

- LeRobotDataset v0.5.1, **fps 30** = env control rate (`sim.control_hz: 30`, `sim.substeps: 17` → physics timestep 1/510 s ≈ 1.96 ms; was 2 ms at 50 Hz). One `env.step` per frame. Matches the real camera: /dev/video0 is a Logitech C270, 640×480 YUYV, max 30 fps.
- All motion durations (planning/motions.py MotionParams) and pipeline limits (`pipeline.*_s`) are in seconds, so real-time timing is the same at any rate.
- **ACT chunk_size (note only; training config not changed):** at 30 fps the default `chunk_size: 100` = 3.3 s, longer than a whole place episode (1.9 s) and most of a grasp episode (4.2 s). For the ~2 s horizon intended at 50 fps (100 frames), use **chunk_size ≈ 60** (and `n_action_steps` ≤ 60).
- Task string: one fixed string per policy:
  - `"grasp the masked cube"`
  - `"place into the masked bowl"`
- Video encoding: LeRobot default (libsvtav1, crf 30, g 2, preset 12, yuv420p).

## Features

| key | dtype / shape | content |
|---|---|---|
| `observation.images.overview`, `.wrist` | video (480, 640, 3) uint8 RGB, names [height, width, channels] | camera images |
| `observation.images.overview_mask`, `.wrist_mask` | video (480, 640, 3) uint8 | binary 0/255 repeated to 3 channels. AV1 is lossy, so **threshold > 127 at load**. (`--mask-storage image` = lossless PNG alternative.) |
| `observation.state` | float32 (6) | [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]: arm in sim rad; gripper = joint position (1 open … 0 closed). Sim units kept; the to_lerobot mapping is unverified on hardware. |
| `action` | float32 (6) | same names/units: the joint targets actually applied by `env.step` (after clipping, `env.clip_action`) |
| `debug.target_pos` (3), `debug.tcp_pos` (3), `debug.gripper_effort` (1), `debug.wrist_T` (16) | float32 | analysis only. Must be `debug.*`, NOT `observation.*` / `action.*` (LeRobot would treat them as inputs). wrist_T = world→wrist-cam 4×4 (OpenCV), row-major. |
| `debug.bowl_pos` (3), `debug.phase` (1) | float32 | extras: GT bowl center (rim z); phase index into `meta/air_pnp_info.json` `phases` |

Observation = state before the step; action = the command of that step.

## Masks (user rule)

- **Both** cameras show the target **cube** mask from step 1 through the grasp and lift, until grasp verification says "held". Verification is the gripper value now; a VLM may be added later.
- Then **both** switch to the **bowl** mask. If the bowl is not visible in the wrist cam, the wrist mask is empty; there is no special handling.
- ACT-grasp: cube / cube for the whole episode, lift included.
- ACT-place: bowl / bowl. The wrist mask may be empty. Bowl masks are hole-filled, like the HSV bowl mask (a cube inside the bowl doesn't cut a hole).
- Sim source: MuJoCo GT segmentation (`env.render_segmentation`), which gives the held cube's visible overview pixels even when partly hidden.
  - At deployment, the held cube in the overview needs method A (FK projection), because HSV tracking fails under the gripper.

## Side file `meta/air_pnp_episodes.jsonl` (keyed by episode_index)

- seed, policy, color, target_id
- success, grasp_check, final gripper state
- start offset applied, ik_ok
- perceived vs GT target pos/yaw and errors; perceived vs GT bowl xy and error
- GT poses of all cubes + the bowl at start
- mask source (gt-seg / hsv / tracked A/B), per-frame mask-lost counts
- `start_sim_state`: exact qpos/qvel/ctrl, for open-loop replay

`meta/air_pnp_env.yaml` holds a copy of env.yaml. `meta/air_pnp_info.json` holds its sha256, the --set overrides, the overview K and extrinsics, the wrist K, the phases and the motion params.

## Episode bounds

- **ACT-grasp**
  - Start: pre-grasp pose + offset (xy ±2 cm, z ±1 cm), neutral wrist roll (no yaw alignment).
  - Recorded: descend → align yaw (2 cm above the grasp pose) → descend → close → lift → hold.
  - End: after the lift hold. Success = GT cube z > h + 3 cm AND grasp_check. Timeout 6 s. Expected 3.5–4.5 s (currently 4.2 s = 126 frames).
- **ACT-place**
  - Start: ~5 cm above the rim (bowl.place_height) + offset xy ±3 cm, holding the cube.
  - Recorded: scripted align to the perceived bowl center (1 s) → open.
  - End: the gripper has been open 0.8 s and the cube has settled (speed < 1 cm/s). Success = cube_in_bowl. The retreat is not recorded. Expected 2–3 s (currently 1.9 s = 57 frames).
- Failures are saved with success=False.

## Size

Measured at 30 fps on the 10-episode test sets (4 AV1 streams, 640×480): grasp 1.8 MB/episode (126 frames), place 0.97 MB/episode (57 frames). Estimate for 500 episodes: **grasp ~0.9 GB, place ~0.5 GB**. Recording time on one process: ~29 s per grasp episode and ~14 s per place episode, so ~4 h for 500 grasp and ~2 h for 500 place. (At 50 fps it was 2.9 / 1.6 MB and 46 / 22 s per episode.) Temporary PNGs are ~200 MB per episode before encoding; LeRobot deletes them after encoding.
