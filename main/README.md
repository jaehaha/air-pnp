# main/: full pipeline (private/flow.md steps 0–6) with grasp verification

## Run

```bash
# today: scripted grasp/place stand-ins, runs end to end in the sim .venv
.venv/bin/python main/run_pipeline.py --color red --seed 0
.venv/bin/python main/run_pipeline.py --episodes 10 --seed 0 --video outputs/pipeline.mp4   # random color per episode

# grasp-verification tests (fault on the first attempt -> detected -> retry)
.venv/bin/python main/run_pipeline.py --episodes 10 --fault offset      # grasp 3 cm off target
.venv/bin/python main/run_pipeline.py --episodes 10 --fault drop        # open right after the lift
.venv/bin/python main/run_pipeline.py --episodes 2 --fault offset --fault-attempts 99   # hits --max-retries

# with trained ACT policies (needs lerobot + torch -> air-pnp-train env)
~/miniconda3/envs/air-pnp-train/bin/python main/run_pipeline.py --color red --policy-mode act
```

Options:
- `--color`, `--seed`, `--episodes N` (seeds seed..seed+N-1)
- `--video out.mp4` (overview | wrist), `--log-json out.json` (per-attempt results)
- `--policy-mode {scripted,act}`, `--fault {none,offset,drop}`, `--fault-attempts`
- `--config` / `--set key=value` (as in every script)
- `--max-retries`, `--verifier {gripper,vlm}`: override the config (default: the config value)

### Config: `pipeline:` in `configs/env.yaml` (`sim/config.py` PipelineConfig)

| Key | Default | Meaning |
|---|---|---|
| `max_retries` | 2 | grasp retries after a failed grip check |
| `grasp_timeout_s` / `place_timeout_s` | 8.0 / 5.0 | closed-loop timeouts [s] |
| `done_hold_s` | 0.2 | a done condition must hold this long [s] |
| `place_settle_s` | 0.5 | gripper open this long = released and settled |
| `verify.verifier` | gripper | `gripper` or `vlm` (stub) |
| `verify.hold_s`, `dist_max`, `area_min`, `lift_frac`, `area_cv_max` | 0.3, 0.5, 0.8, 0.8, 0.2 | GripperVerifier thresholds (below) |

E.g. `--set pipeline.max_retries=1 pipeline.verify.hold_s=0.5`. The CLI flags win over `--set`.
All durations are in seconds. `env.steps(s)` converts them to control steps at `sim.control_hz` (30 Hz now; 1 step = 1 camera frame).
The video is written at `control_hz / 2` fps, because it records every 2nd step.

A failed step stops the episode with a message, e.g.:
- `STOP at step 1: no reachable red cube (...)`
- `STOP at step verify: cube not held after 3 attempts (max retries 2)`

## Steps (`run_pipeline.py`)

| Step | Function | Calls |
|---|---|---|
| 0 color prompt | `step0_prompt` | checks the name against `cubes.colors` / `perception.hsv` |
| 1 mask cube | `step1_mask_cube` | `env.render("overview")` → `TargetFinder.find(rgb, color)` (reachable only, smallest mask area) |
| 2 above cube | `step2_move_above_cube` | `motions.approach(yaw=None)`: 6 cm above the cube top, no yaw alignment |
| 3 grasp | `step3_grasp` | closed loop `run_policy` with the grasp policy; done = TCP lifted + gripper commanded closed and still |
| 4 mask bowl | `step4_mask_bowl` | `TargetFinder.find_bowl(rgb)`; the bowl is static, so this runs once, at the first grasp done |
| verify | `verify_grasp` | `GraspVerifier` (`verify.py`): lift frames + 0.3 s still hold → held / not held |
| (retry) | `retry_reset` | not held → open, `motions.go_home`, back to step 1, at most `pipeline.max_retries` times |
| 5 above bowl | `step5_move_above_bowl` | `motions.move_above_bowl(perceived center)` (bowl.place_height above the rim) |
| 6 place | `step6_place` | closed loop with the place policy; done = gripper commanded open and open for 0.5 s |

After step 6 the arm goes home. Success = the cube is in the bowl (checked with ground truth, for scoring only).

Ground truth is still used in five places, all marked `GT` in the code:
- the cube yaw (not perceived yet);
- the pre-close wrist cube mask and the wrist bowl mask (`masks.py` stubs);
- fault injection;
- scoring (held / in bowl).

## Grasp verification (`verify.py`)

`GraspVerifier` interface: `begin`, `observe(env, tracker, "lift" | "hold")`, `decide() -> {"held", ...}`, `hold_s`.

**`GripperVerifier`** (default) combines the wrist-cam cube mask with the gripper value, and uses no GT.
- A frame is ok when the HSV cube blob is near the expected in-hand point and at least in-hand size.
  - The expected point is the projection of TCP − grasp_dz into the wrist cam.
  - Thresholds are relative to the projected cube edge `side`: distance ≤ 0.5·side, area ≥ 0.8·side².
- `vision` needs ≥ 80% of the lift frames ok, every hold frame ok, and a stable area (CV ≤ 0.2).
- `gripper` needs `env.grasp_check()` true in every hold frame.
- All thresholds come from `pipeline.verify`; `make_verifier(cfg.pipeline.verify)` builds the verifier.
- held = `vision` AND `gripper`.

At 30 Hz, the windows hold this many frames:
- the lift window: ~25 frames (≈0.8 s);
- the hold window: 9 frames (0.3 s). It was 15 frames at 50 Hz.

Results at 30 Hz, scripted, seeds 0–9:

| Run | Success | Attempts | Decision = GT |
|---|---|---|---|
| no fault | 10/10 | 10 | 10/10 |
| `--fault drop` | 10/10 | 20 | 20/20 |
| `--fault offset` | 10/10 | 21 | 21/21 |

In the offset run, seed 5 needed two retries. After the pushed first attempt, the second (unfaulted) grasp also missed, and GT confirms it. The third attempt held.

The table below is from the earlier 50 Hz run: 56 attempts, decision = GT 56/56; `vision` alone and `gripper` alone also each matched 56/56. The 30 Hz runs give the same ranges (held area 1.59–1.83, dist 0.02–0.08).

| Case | n | area / side² | dist / side |
|---|---|---|---|
| held | 30 | 1.57–1.88 (~11.6k px) | 0.02–0.08 |
| not held: offset | 16 | 0.62–0.72 | 1.32–1.66 |
| not held: drop | 10 | 0.03–0.71 | 0.82–1.42 |

`side` is about 83 px at 640×480. For drop, the lift frames still look held (the cube falls afterwards); the hold window catches it.

**`VLMVerifier`** is a stub: `decide()` raises with a message.

## Masks (`masks.py`, `MaskTracker`)

Both cameras show the target **cube** until the verifier says "held". Then both switch to the **bowl** (`switch_to_bowl()`).

| Phase | Overview | Wrist |
|---|---|---|
| cube, before the close | step-1 mask (held) | GT seg (TODO: private/flow.md A/B) |
| cube, after the close | **method A**: cube silhouette from gripper FK (TCP pose × TCP→cube offset fixed at the close) | HSV blob between the fingers (`WristCubeTracker`) |
| bowl | step-4 mask | GT seg (TODO); empty when the bowl is out of view, and left empty |

The method-A silhouette covers 96–100% of the visible GT cube pixels. Its IoU is only 0.2–0.36, because the fingers hide most of the cube and the silhouette is the full cube.

## Policies (`policies.py`)

Interface: `reset(ctx)` per phase, `act(obs) -> action(6)` every control step (`sim.control_hz`, 30 Hz).
`action = [5 arm joint targets (rad), gripper joint (1.0 open .. 0.0 closed)]`. This is the env.step / LeRobot / ACT layout.

| Mode | Grasp | Place |
|---|---|---|
| `scripted` | `ScriptedGraspPolicy`: `motions.grasp(p_start, yaw_start)`: align the yaw at hover, descend, close, lift, hold | `ScriptedPlacePolicy`: `motions.release` |
| `act` | `PostCloseLift(ACTPolicyRunner(checkpoints/act/grasp_v3/))` | `ACTPolicyRunner(checkpoints/act/place_v2/)` (relative actions, no latch) |

Default stack (decided 2026-12-15): grasp_v3 + post-close lift, place_v2, mv-to-cube_v2, mv-to-bowl. The two mv
checkpoints (`policies.MV_TO_CUBE_CKPT`, `MV_TO_BOWL_CKPT`) run as run_pipeline steps 2 and 5, and in
`scripts/eval_full_chain.py`. grasp_v4 is not used: all v4 variants close about 1.5 cm off the cube.

**Prompt (`--prompt random|reachable`).** Without `--color`, `random` (default; runtime behavior) draws any palette
color, so a color with no reachable cube is a step-1 refusal (a failure). `reachable` (for evals) draws only among
colors with a reachable perceived cube at home (overview HSV + reach filter, no GT). A seed with none is skipped,
not counted. **Bowl (step 4)** is perceived with the arm at home right after step 1; at the grasp done the arm can
hide it (dev seed 120902). Not found -> again at the grasp done, then after go-home: the retry's go-home if the
cube is not held, else `carry_home` (home with the gripper closed) and look there (`log['bowl_where']`).

**Steps 2 / 5 (`--mv-mode learned|scripted`).** The default is learned with `--policy-mode act`, else scripted
(the sim `.venv` has no torch). Learned mirrors `scripts/eval_full_chain.py`:
- Step 2, mv-to-cube_v2 (`step2_learned`):
  - Done = the runtime wrist done (`planning.mv.WristTargetMask`, 0.15 window) on 3 frames + joint speed < 0.15 rad/s.
    The speed gate is dropped after 4 s.
  - Then flush the queue, hold 5 frames, and re-check with a 0.20 window: pass hands off, fail resumes mv.
  - Timeout 10 s: the scripted approach takes over (`mv_fallback`).
- Regrasp: a failed-grip exit re-runs step 2 + 3 from the current pose, up to 2 times (`MAX_REGRASPS`). Only after
  that does the normal open / home / step-1 retry run.
- Step 5, mv-to-bowl (`step5_learned`):
  - Done = `planning.to_bowl.RuntimeDone` (FK TCP near the place pose over the perceived bowl + still). It is
    relaxed after 6 s.
  - Timeout 10 s: scripted `move_above_bowl` (`log['mtb']['fallback']`).
- Masks: step 2 = step-1 overview mask + runtime wrist mask; step 5 = the pipeline tracker, already on the bowl.
- Constants: the `MV_*` / `MTB_*` / `MAX_REGRASPS` block at the top of run_pipeline.py.

Checkpoints are LeRobot `pretrained_model` dirs: `config.json`, `model.safetensors`, `policy_pre/postprocessor*.json`.
If one is missing, `--policy-mode act` exits and names the expected paths. It never falls back to scripted.

**Post-close lift.** `--grasp-post-close-lift auto|on|off` (run_pipeline / eval_policies;
`--post-close-lift` in scripts/eval_act_grasp.py and scripts/eval_chain.py; a bare flag means on) wraps the ACT grasp
policy in `policies.PostCloseLift`.
- `on` is the default, also for grasp_v3, whose data does record the lift.
- `auto` turns it on only for close-only checkpoints. Those are grasp_v4+, whose data has no lift: the dataset's
  `air_pnp_info.json` has `lift_recorded: false`, see `policies.close_only_ckpt`. For v1–v3, `auto` means off.
- Trigger: the policy has commanded the gripper closed (cmd > 0.9) for K steps, the gripper is still (|vel| < 0.05),
  and its position is in (0.15, 0.55]: something between the fingers, but not a near-open stall.
  K is 20. grasp_v4 data keeps the whole close phase, 21–30 closed frames.
  If the policy re-opens first, the count restarts and the policy keeps running (retry).
- Then a scripted Cartesian lift replaces the policy: `planning.motions.post_close_lift`, 6 cm over 0.8 s, closed,
  yaw kept, + 0.3 s hold. Parameters are in `M.PostCloseLiftParams`.
- Failed grip: the same trigger, but the position is outside (0.15, 0.55], i.e. closed on nothing or a near-open
  stall. A scripted exit runs instead: `M.failed_grip_exit`, open to the pre-grasp opening, rise 4 cm. Then `.exit`
  is set to "failed_grip", and the caller decides what happens:
  - run_pipeline: returns not done, so the normal retry runs.
  - scripts/eval_chain.py: re-runs mv-to-cube + grasp, up to `--max-regrasps 2` times.
  - scripts/eval_act_grasp.py: counts it as a failure.
  It is logged as `failed_grip` / `failed_grip_*` / `regrasps`.
- Logged: hand-off step and gripper position (`post_close_lift` / `handoff_*` row fields, `handoffs` in the summary).
- Why: grasp_v3 often closes on the cube and then never starts the lift. Server, 200 hover seeds: 106/200 without
  the hand-off, 182/200 with it.

**ACT chunk execution (cross-fade).** `ACTPolicyRunner(path, replan_every=None, blend_steps=0)`.
- `replan_every=None`: LeRobot's queue. A new chunk every `n_action_steps`, with a jump at each chunk switch.
- `replan_every=k`: predict a chunk every k steps. The first `blend_steps` = W actions of the new chunk are blended into the rest of the old one (new weight 1/(W+1) … W/(W+1)), then the new chunk runs alone.
- `reset()` clears the plan.

Defaults are in `policies.RUNNER_DEFAULTS`:

| Policy | Default | Why |
|---|---|---|
| grasp | off (queue, grasp_v3 n_action_steps 30) | decided 2026-12-15: the chosen stack was evaluated this way (v3 + lift rt 92%). Before that, k=20 W=10 |
| place | off | place_v2 is relative: the runner re-plans every n_action_steps (15) itself |

Flags in `run_pipeline.py` and `eval_policies.py`: `--grasp-replan-every K`, `--grasp-blend-steps W`, `--place-replan-every K`, `--place-blend-steps W`. K = 0 turns it off. `eval_policies` records the settings used in `summary.json` (`act_runner`).
With it off, the actions are bit-identical to the runner before the cross-fade patch (checked on CPU, 70 steps).

ACT observation keys. Images are uint8 HxWx3, at the checkpoint's `input_features` size.
- `observation.images.overview`, `observation.images.wrist`
- `observation.images.overview_mask`, `observation.images.wrist_mask`: 0/255, repeated to 3 channels
- `observation.state`: float32 (6,) = 5 arm joints + the gripper joint

## Evaluation (`eval_policies.py`)

```bash
.venv/bin/python main/eval_policies.py --policies scripted --episodes 20                     # baseline (sim .venv)
~/miniconda3/envs/air-pnp-train/bin/python main/eval_policies.py --policies scripted act --episodes 50
~/miniconda3/envs/air-pnp-train/bin/python main/eval_policies.py --policies act --modes grasp --grasp-ckpt <dir>
```

| Mode | What runs | Success |
|---|---|---|
| `pipeline` | `run_episode` end to end (verification + retries); prompt = a color with a GT-reachable cube | cube in bowl |
| `grasp` | isolated grasp policy from the demo start distribution, with GT cube masks (as recorded) | lifted + grasp_check |
| `grasp` setup | reused from `scripts/record_demos.py`: pre-grasp + xy ±2 / z ±1 cm, neutral roll | |
| `place` | isolated place policy from the demo setup: carried above the perceived bowl + xy ±3 cm, GT bowl masks | cube in bowl |

For `place`, also check `cube_center_err_cm` and `released_in_time`. "In bowl" alone is too easy: an untrained ACT that leaves the gripper half-open still scores 3/3. Compare scripted 0.56 cm and 10/10 released with the untrained ACT's 1.58 cm and 0/3.

- **Seeds:** `--seed0 100000` and up (demo recordings use seeds < 100000). It refuses seeds found in any `data/*/meta/air_pnp_episodes.jsonl`.
- **Output:** `outputs/eval/<timestamp>/summary.json`, with per mode × policy:
  - success rate and failure categories;
  - retries and verify-vs-GT agreement;
  - wall/sim time per episode and mean per-phase durations;
  - per-episode rows.
  Failure videos go to `fail_<mode>_<policy>_seed<S>.mp4` (`--videos`, default 3 per mode × policy).
- **Failure categories (pipeline):** no target, approach (IK), grasp, grasp verify, bowl not found, approach bowl (IK), place.
- **Speed:** scripted is ~1 s per pipeline episode (11.2 s of sim time). ACT with 4 images at 240×320 runs ~8 control steps/s, about 25 s per episode; 640×480 will be slower.
