# framework: 명령 → 학습된 pick-and-place

A command in Korean or English ("빨간 큐브 그릇에 넣어", "pick the red cube", "전부") is parsed into a Task and carried
out by the learned policies of `main/`: ACT mv-to-cube_v2 → grasp_v3 (+ post-close lift) → mv-to-bowl → place_v2.
At runtime no ground truth is used (see "GT-free" below).

## 실행 (대화형 프로그램)

```bash
./run_framework.sh                   # 랜덤 장면 (seed 출력), 디스플레이가 있으면 MuJoCo viewer 창
./run_framework.sh --seed 120903     # 그 장면으로 고정
./run_framework.sh --no-viewer --video out.mp4 --log-json out.json
./run_framework.sh --web             # 브라우저 웹 뷰어 (서버에 SSH로 접속한 맥 등에서 보기)
```

**웹 뷰어 (`--web`)**: MuJoCo web viewer (`mujoco.studio`, gfx='web') instead of the window. It listens on
127.0.0.1 only (private), never on 0.0.0.0 / ::, so it is reached through an SSH tunnel:

```bash
# on the Mac
ssh -L 8080:localhost:8080 <user>@<host>
# then open http://localhost:8080 in the browser
```

`--web-port N` (default 8080; taken → the next free port, up to +9). The port actually used and the matching
`ssh -L` command are printed at start. `--pace X`: run at most X × real time so the motion can be watched (default 1;
0 = as fast as possible). The viewer gets a copy of the sim state, so the browser (closing the tab, no connection,
mouse perturbation, its reset button) cannot change the run; pacing only sleeps. A viewer error prints a message and
the program goes on without it. New scene (`r`) republishes the model.

`--web-camera {overview,topdown,wrist,free}` (default overview): the start camera. A scene camera is set on the
viewer side (a `ViewerPlugin` on the first `PostModelEvent`: `ux.set_camera` → mjCAMERA_FIXED + fixedcamid, which
the browser adopts as a new camera generation); `free` = the viewer's own free camera. It is set once: a new scene
(`r`) keeps the current camera, and a camera the user switches or moves in the browser is not forced back.

`run_framework.sh` sets the train-env python (`AIR_PNP_PY` overrides it), `TORCH_HOME=checkpoints/torch_home`,
`MUJOCO_GL=egl` (camera rendering) and runs `python -m framework.play`; every flag of `python -m framework` works too.
No display (`DISPLAY` unset) or the viewer fails to start → a message and the program continues headless; closing
the viewer window mid-run does the same.

The prompt shows the cubes left outside the bowl per color, from the overview camera (no GT;
`[닿지 않음 N]` = out of the arm's reach), then reads:

| 입력 | 동작 |
|---|---|
| 색 한 단어: `빨강` `빨간` `red` `노랑` `yellow` `보라색` ... | 그 색 큐브 하나를 그릇에 |
| 문장: `파란 큐브 그릇에 넣어`, `put the red cube in the bowl`, `빨간 거랑 노란 거` | as in the command table below |
| `전부` / `빨간 거 전부` / `all` | every reachable cube (of that color), one by one |
| `새 장면` / `reset` / `r` | new random scene (seed printed) |
| `help` / `?` | usage |
| `q` / `종료` | quit |

After each command one line: `==> 성공 / 일부 성공 / 거절 / 실패: <reason>`. Ctrl-C during a command stops it
(the arm may be left mid-motion: `r` for a new scene).

## 실물 모드 (`--real`, framework/real/)

```bash
./run_framework.sh --real --dry-run          # 토크 끔: 카메라 / 인식 / 정책 추론만, 보낼 명령은 출력
./run_framework.sh --real                    # 실물 OMX (홈 자세로 이동하기 전에 확인 질문)
python -m framework.real_check --help        # 모터 / 카메라 / HSV 점검, 카메라 보정 (토크 끔)
```

Same parser, skills, executor, policies and perception as the simulation; only the env changes.
`framework/real/env.py` `RealEnv` has the `PickPlaceEnv` interface main/ and framework/ use, on a hardware backend:

| 부분 | 실물에서 |
|---|---|
| `step(action)` | `[5 arm rad, gripper]` → safety filter → LeRobot `omx_follower` motor bus (deg / 0..100), paced to `sim.control_hz` (30 Hz = training fps) |
| joints / gripper state | `Present_Position` / `Present_Current` → sim units (`configs/real.yaml` `joints.sign/offset`, `gripper_open_pct/closed_pct`) |
| `grasp_check` | closure < `grasp.closure_max` and gripper current > `grasp.current_min_mA` |
| `render` | LeRobot OpenCV cameras (undistorted if `dist` ≠ 0), resized like the sim renders |
| camera K / T | `calibration.overview` (K, T_world_cam); wrist = FK of the measured joints × mounting (`T_tcp_cam`, default: the sim mount) |
| `kin`, `ik`, `tcp_pose`, reach | `framework/real/kinematics.py` `NumpyKinematics`: the chain exported from the MuJoCo model (`configs/omx_kinematics.json`); FK / IK / wrist camera identical to MuJoCo (max diff 8e-16, IK 60/60 same) |
| GT (`cube_poses`, `cube_in_bowl`, `bowl_xy`, masks, `model`) | `GTUnavailable` (any call is an error); `--score` refused |

MuJoCo is never imported on `--real` (omx / fake backends): `planning.ik/mv/to_bowl` import it on first use
(`planning/lazy_mujoco.py`), `sim.PickPlaceEnv` is loaded on first access, `run_pipeline` / `framework.app` import it
where the sim env is built.

Safety: joint limits (`safety.joint_min/max` ∩ model range), per-step change ≤ `max_joint_vel / control_hz` from the
last command (re-sync to the measured joints past `max_track_err`), a command whose TCP would go below
`tcp_z_min` is replaced by a hold, gripper range + rate limit, `--dry-run` (torque off, nothing written), confirmation
before the slow move home (`home_speed`), Ctrl-C → hold the current pose → shutdown (asks before going home).
The counts are printed at exit (`안전 필터: ...`).

Backends (`--backend`): `omx` (default, the robot), `sim` (MuJoCo as the hardware: the whole real stack against the
simulation; calibration filled from the sim), `fake` (`--fake-frames` from `python -m framework.real.fake --record`;
no MuJoCo, no devices). Tests: `python -m unittest framework.tests.test_real` (no MuJoCo, no hardware).

Docker / Jetson: `deploy/jetson/README.md`.

## Usage

The learned policies need the train env (torch):

```bash
export MUJOCO_GL=egl TORCH_HOME=checkpoints/torch_home
PY=~/miniconda3/envs/air-pnp-train/bin/python

# one command (fresh scene for --seed)
$PY -m framework "빨간 큐브 그릇에 넣어" --seed 0 [--video out.mp4] [--viewer] [--score] [--log-json out.json]

# REPL: commands one after another in the SAME scene (cubes already in the bowl stay there); quit with q / 종료
$PY -m framework --seed 0
printf '빨간 큐브 넣어\n파란 거\nq\n' | $PY -m framework --seed 0       # scripted session

# batch eval (fresh scene per seed, same color draw as main/run_pipeline --prompt reachable, GT for scoring only)
$PY -m framework.eval_commands --seed 120900 --episodes 20 --out outputs/eval/framework/dev20.jsonl

# parser tests (no sim, any python)
.venv/bin/python -m unittest framework.tests.test_parser -v
```

| flag | meaning |
|---|---|
| `--score` | evaluation: also read GT (cube in bowl, held, yaw / bowl / xy errors, wrist-mask IoU vs GT segmentation) and print it next to the runtime result. GT never feeds a decision. |
| `--video` | overview \| wrist video (main/run_pipeline's Recorder) |
| `--viewer` | MuJoCo passive viewer (GUI) synced every 2 control steps |
| `--policy-mode scripted` | planned motions instead of ACT (debugging in `.venv` without torch); `--mv-mode` as in run_pipeline |
| `--parser` | command parser (only `rule` for now) |
| `--grasp-*`, `--place-*`, `--mv-*`, `--mtb-*`, `--max-retries`, `--set` | as in main/run_pipeline (same defaults) |

Exit code 0 when every command succeeded.

## Commands (framework/parser.py, `RuleParser`)

Rule-based, no LLM or network. Result: `Task(colors=[...], goal="bowl", all=bool)` or a Korean error message and no motion.

| input | Task / message |
|---|---|
| `빨간 큐브 그릇에 넣어`, `파란거 집어서 넣어줘`, `pick the red cube`, `red` | colors=[red] / [blue] |
| `빨간 거랑 파란 거`, `red and yellow` | colors in mention order, one cube each |
| `전부`, `모두 넣어`, `다 넣어`, `all`, `everything` | all=True, every color |
| `빨간 거 전부`, `all the blue cubes` | all=True for those colors |
| `분홍색 넣어`, `pink` | "분홍색 큐브는 없어요. 가능한 색: …" |
| `큐브 넣어`, `hello` | "어떤 색 큐브를 옮길지 모르겠어요 …" |
| `상자에 넣어`, `on the table` | "큐브는 그릇에만 넣을 수 있어요" |
| `꺼내`, `stack`, `넣지 마`, `빨간 거 말고`, `왼쪽 빨간 큐브` | refused (other action / negation / exclusion / spatial choice not supported) |

Color words: 빨강·빨간·붉은·레드·red, 주황·오렌지·orange, 노랑·노란·옐로·yellow, 초록·녹색·연두·그린·green,
파랑·파란·블루·blue, 보라·퍼플·바이올렛·purple·violet (Korean stems match with any suffix: 빨간색, 빨강이랑).

Pluggable: `CommandParser.parse(text) -> ParseResult(task, error)`; register another implementation (e.g. an LLM
parser) in `parser.PARSERS` and select it with `--parser`.

## Architecture

```
command ─▶ parser.RuleParser ─▶ Task ─▶ executor.run_task ─▶ per cube: executor.pick_place ─▶ skills ─▶ main/
                                                                 │
                         status line (Korean) + StepResult{step, ok, reason, sim_s, wall_s, data} per skill
                         PickResult per cube, CommandResult per command (success | partial | refusal | fail | parse_error)
```

| file | role |
|---|---|
| `parser.py` | Task, ParseResult, CommandParser interface, RuleParser |
| `skills.py` | Robot (shared context), the skills, StepResult, SkillFailed(kind refusal \| fail) |
| `executor.py` | pick_place (run_pipeline.run_episode's retry / fallback policy), run_task, summarize, execute |
| `perception_rt.py` | GT-free yaw estimate, wrist bowl mask, RuntimeMaskTracker |
| `app.py` | flags, policies (main/policies defaults), env, Recorder (+ viewer) |
| `__main__.py` | one-shot / REPL CLI |
| `eval_commands.py` | batch eval with --score |

### Skills (framework/skills.py)

| skill | wraps (main/run_pipeline unless noted) |
|---|---|
| `detect_bowl` | TargetFinder.find_bowl (= step 4); not found → `perception_rt.find_bowl_with_cubes` (cubes in the bowl). Every command at home; not found → previous estimate, else at the grasp done, else carry_home |
| `perceive` | TargetFinder.find (= step 1) minus cubes already inside the perceived bowl; yaw from the mask |
| `mv_to_cube` | step2_learned (ACT mv-to-cube_v2, runtime wrist done + settle; 10 s timeout → scripted approach) |
| `grasp` | step3_grasp (ACT grasp_v3 + PostCloseLift) |
| `verify` | verify_grasp (main/verify.py: gripper value + wrist HSV cube mask) |
| `mv_to_bowl` | step5_learned (ACT mv-to-bowl until RuntimeDone; 10 s timeout → scripted move_above_bowl) |
| `place` | step6_place (ACT place_v2) |
| `go_home`, `carry_home`, `retry_reset` | motions.go_home / run_pipeline.carry_home (closed) / retry_reset (open + home) |
| `confirm` | after go_home (no GT): one cube of that color fewer outside the perceived bowl than at `perceive`, and at least one inside it |

Retry and fallback policy per cube = main/run_pipeline.run_episode: failed-grip exit → step 2 + 3 again from where the
arm is (≤ 2 regrasps); not held → open, home, perceive again (≤ `pipeline.max_retries`); learned moves time out into the
scripted moves. A failure mid-motion opens the gripper and goes home, so the next command starts from home.

Results:
- refusal (no motion): "빨간 큐브를 찾지 못했어요", "빨간 큐브가 팔이 닿지 않는 곳에 있어요", "빨간 큐브는 이미 그릇에 있어요"
- fail: the skill and reason, e.g. "3번 시도했지만 빨간 큐브를 잡지 못했어요"
- "all": "N개를 그릇에 넣었어요, M개 실패 (…). 남은 것: …" (each color stops at its first refusal or failure)

## GT-free

main/run_pipeline still reads GT in three places on its runtime path. The framework replaces all three
(`perception_rt.py`); main/ itself is unchanged.

| main/ (GT stub) | framework (runtime) |
|---|---|
| cube yaw: the GT cube nearest the perceived position | `estimate_yaw`: the overview mask outline back-projected to the cube-top plane, `cv2.minAreaRect`, folded to the 90° symmetry. Used only for the post-close overview silhouette (method A). |
| wrist cube mask before the close: GT segmentation | `planning.mv.WristTargetMask`: HSV blob of the target color nearest the projection of the perceived target (the mv-to-cube mask; the previous mask is kept when the fingers hide the cube, as main's stub does) |
| wrist bowl mask (mv-to-bowl, place): GT segmentation | `WristBowlMask`: the overview bowl HSV range (`perception.bowl_hsv`) on the wrist image, wrist-scale area filter, holes filled, cube-colored pixels removed (held cube, cubes already in the bowl) |

Also no GT: the cube identity (main uses the GT cube id for its wrist stub and scoring) and the success check
(`confirm` instead of `env.cube_in_bowl`). `--score` adds the GT numbers next to the runtime ones.

REPL scenes (cubes already in the bowl):
- `perceive` excludes perceived cubes within the bowl top radius + 5 mm of the perceived bowl center.
- The bowl is re-detected every command. `find_bowl` fails once ≥ 2 cubes are inside: it removes cube pixels before
  its 0.85 solidity test (solidity 0.91 / 0.83 / 0.73 with 1 / 2 / 4 cubes). `find_bowl_with_cubes` counts the cube
  pixels inside the bowl's hull for the test and the silhouette fit (center error 0.12 cm with 1–4 cubes); the policy
  mask still excludes them. main/perception is unchanged.
- `confirm` checks that the cube left the outside (count of that color outside the bowl drops by one). Counting cubes
  inside fails when a cube lands on a same-color cube: the overview sees one merged blob.

Known limitation: place_v2 releases at the bowl center every time, so cubes stack (z 1.6, 4.1, 6.6, 9.1 cm in a
5.7 cm deep bowl). From the 3rd cube on, the cube rests on the stack above the rim. `env.cube_in_bowl` (z < rim)
then says no, while the runtime `confirm` and the xy test (`gt_target_in_bowl_xy` under `--score`) say yes. A place
target offset per cube would need place / mv-to-bowl support (both are trained to the bowl center).

## Results (local, 2026-12-15)

- Parser: 9 unit tests (Korean / English / multi / all / refusals) pass.
- 20 dev seeds 120900–120919, one-shot, GT-free, colors = run_pipeline --prompt reachable's draw:
  framework 20/20 (GT), the runtime `confirm` agrees with GT 20/20; main/run_pipeline (GT stubs) on the same seeds and
  colors 20/20. Retries 1 (120917 grasp timeout → succeeded on attempt 2), regrasps 0, fallbacks 0.
- Yaw vs GT (20 targets): median 1.5°, p90 6.2°, max 8.6°. Over every cube of 30 scenes (360): median 0.9°, p90 3.6°,
  p99 12.6°, max 23.4°.
- Wrist masks vs GT segmentation (frames where the target covers ≥ 0.5% of the image): pre-close cube IoU mean 0.987
  (min 0.980), bowl IoU mean 0.948 (min 0.914).
- REPL (3 sessions, 2–4 commands each, seeds 120907 / 120903 / 120917): every pick ended in the bowl region, refusals
  were correct, and bowl re-detection with cubes inside worked (0.10–0.17 cm). The two cubes above the rim in seed
  120903 (stacking, see above) count as in the bowl by xy only.
