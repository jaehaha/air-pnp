# Jetson Orin Nano 배포 (Docker)

## 빠른 시작

```bash
# 1. 코드 받기
git clone https://github.com/jaehaha/air-pnp.git
cd air-pnp

# 2. (선택) .env: 장치 경로를 바꾸거나 다른/비공개 체크포인트 저장소를 쓸 때만
#    기본 체크포인트는 공개 저장소 realwogus/air-pnp-act 라서 토큰 없이 받습니다
cp deploy/jetson/.env.example deploy/jetson/.env

# 3. 이미지 빌드 (Jetson에서, 처음 한 번; 수십 분)
docker compose -f deploy/jetson/docker-compose.yml build

# 4-a. 시뮬레이션 (브라우저 웹 뷰어)
docker compose -f deploy/jetson/docker-compose.yml run --rm sim
#      맥에서: ssh -L 8080:localhost:8080 <user>@<jetson>  → 브라우저 http://localhost:8080

# 4-b. 실물 OMX (먼저 아래 "실물 투입 전" 확인)
docker compose -f deploy/jetson/docker-compose.yml run --rm real --dry-run   # 토크 끔: 보낼 명령만 출력
docker compose -f deploy/jetson/docker-compose.yml run --rm real             # 실제 동작 (홈 이동 전 확인 질문)
```

처음 실행할 때 `entrypoint.sh`가 체크포인트 4개(grasp_v3, place_v2, mv-to-cube_v2, mv-to-bowl)를
`HF_CKPT_REPO`(기본 공개 저장소 `realwogus/air-pnp-act`)에서 `checkpoints/act`(도커 볼륨 `ckpt`)로 받습니다. 다음부터는 받지 않습니다.
ACT 백본(ResNet18) 가중치도 처음 한 번 `checkpoints/torch_home`에 받습니다(인터넷 필요).
`HF_TOKEN`은 실행할 때 환경변수로만 쓰이고 이미지나 볼륨에 저장되지 않습니다.

명령 프롬프트에서 색 이름(`빨강`, `red`, ...)이나 문장, `전부`를 입력합니다. `help`로 사용법, `q`로 종료.

## 노트북(Windows) → Jetson: SSH 터미널 UI

모니터 없이 노트북을 이더넷으로 직결하고 Windows Terminal/PowerShell의 `ssh`로 제어합니다.

```bash
ssh <user>@<jetson>                    # 노트북 → Jetson
command -v tmux && tmux new -A -s pnp  # (권장) tmux가 있으면 그 안에서: SSH가 끊겨도 작업이 계속됩니다
cd air-pnp
docker compose -f deploy/jetson/docker-compose.yml run --rm tui
```

- 화면: 왼쪽 작업 목록(그룹별), 오른쪽 로그(+ 표·패널), 아래 입력줄.
  - **점검**: 연결 확인 (전부) · Config
  - **인식**: 인식만
  - **동작**: 홈 이동 · 그리퍼 열기 · 그리퍼 닫기 · 키보드 조종
  - **Policy Step**: choose · Approach_to_obj · Pick · Check · Approach_to_bowl · Place
  - **전체**: 전체 1회 (한 색) · 실물 대화형
  - **시뮬·마스킹**: 시뮬 · 마스킹

  키: `↑↓` 선택, `Enter` 옵션 폼 열고 시작, `s` 중지, `i` 색 명령·y/n 입력(빨강, r, q …), `d` 장치,
  `?` 도움말, `q` 종료, `Space` 실물 비상 정지.
- 로그 스크롤: 마우스 휠, `[` `]` 5줄, `Shift+↑↓` 1줄, `PgUp/PgDn` 반 화면, `Home`/`g` 맨 위, `End`/`G` 최신.
  스크롤 중에는 새 로그가 와도 보던 위치가 유지되고, 작업이 끝난 뒤에도 볼 수 있어요. 제목줄에 `120–140/400` 처럼 위치가 나와요.
  마우스 캡처 중에는 텍스트 복사를 `Shift+드래그`로 하세요(`m` = 마우스 캡처 끄기/켜기).
  `w` = 선택한 작업의 전체 로그를 `outputs/tui_logs/<작업>_<시각>.log`로 저장(오류 공유용, 버퍼 2000줄).
- 마스킹은 영상 없이 색별 개수 · 중심 픽셀 · 픽셀 수 · fps를 텍스트로 갱신합니다.
- 영상이 필요하면 화면에 나온 포트로 노트북에서 한 번 더 접속합니다: `ssh -L 8080:localhost:8080 <user>@<jetson>`
  (시뮬 8080, 마스킹 8082 …) → 노트북 브라우저 `http://localhost:8080`.
- TUI를 끝내면(`q`, Ctrl-C, SSH 끊김) TUI가 띄운 프로세스가 모두 정리됩니다. 계속 돌려야 하면 tmux 안에서 실행하세요
  (`tmux`가 없으면 Jetson 관리자에게 설치 여부를 확인하세요. 다시 붙기: `tmux attach -t pnp`).
- **연결 확인** (실물 디버깅의 첫 단계): `Enter` 한 번으로 아래를 차례로 전부 확인합니다. 하나가 실패해도 끝까지 가고,
  앞 단계 결과가 필요한 단계는 `SKIP(이유)`가 됩니다. 단계마다 시간 제한이 있어 장치가 멈춰도 다음으로 넘어가요.
  완전히 읽기 전용입니다: 토크를 바꾸지 않고, 모터에 아무것도 쓰지 않습니다(캘리브레이션도 일치/불일치만 보고).

  | # | 단계 | 확인 내용 |
  |---|---|---|
  | 1 | 환경 | python, lerobot, dynamixel_sdk, cv2, torch + CUDA, 사용자 그룹(dialout / video) |
  | 2 | 설정 | `configs/real.yaml` REQUIRED·TODO 값, 값 검사, kinematics JSON, 홈 자세 |
  | 3 | 시리얼 | `/dev/serial/by-id`, 설정 포트의 존재·권한, 다른 프로세스가 쓰는지, 열기 |
  | 4 | 모터 버스 | ID 11–16 ping·모델, 위치(raw)·토크·온도·전압·전류·하드웨어 오류 |
  | 5 | 캘리브레이션 | LeRobot 캘리브레이션 파일 ↔ 모터 값 일치, 현재 자세 → sim 관절 → TCP, 홈과의 차이 |
  | 6 | 카메라 | 영상 노드(메타데이터 노드 video-index1은 제외), 고정 이름(by-id / by-path)과 USB Bus, overview / wrist 열기, 실제 해상도·fps, 프레임 저장, 두 카메라 동시 열기(각 20프레임) |
  | 7 | 인식(HSV) | 각 프레임의 큐브·그릇 HSV 검출 (오버레이·마스크 PNG) |
  | 8 | 보정 투영 | overview K / T가 있으면 닿는 반경·베이스 투영 이미지, 없으면 SKIP |
  | 9 | 체크포인트 | 정책 4개 파일 존재 + 로드(GPU가 있으면 GPU; 폼에서 `정책 로드까지 = no`면 파일만) |

  두 카메라를 따로 열면 되는데 동시에 열면 한쪽이 0프레임이면(6단계 '동시 열기' FAIL): 같은 USB 컨트롤러의 대역폭이 부족한 거예요. 한 카메라를 다른 USB 컨트롤러 포트로 옮기세요(`lsusb -t`로 Bus 확인).

  결과: `outputs/connection_check/`에 바로 저장됩니다(실행할 때마다 이전 결과를 지우고 덮어씀).
  - `summary.txt`: PASS / WARN / FAIL / SKIP 표
  - `summary.json`
  - `steps/NN_<단계>.log`
  - `images/`

  TUI 오른쪽에는 진행 중인 단계와 표가 나옵니다. 직접 실행: `python -m framework.real.conncheck`
  (`--port`, `--camera overview=/dev/video0`, `--no-policy-load`).
- **Config** (`configs/real.yaml` 값 채우기, 연결 확인 2단계 '설정'이 FAIL일 때):
  - 실행하면 오른쪽에 채울 값 목록이 나옵니다. 필수 값이 먼저 나오고 그다음 권장 값이 나옵니다. 상태는 비어 있음 / 설정됨 / 이번에 측정함 / 저장함 / 건너뜀 중 하나로 표시돼요.
  - 조작
    - `Enter`: 다음 빈 항목으로 들어가거나, 항목 안에서 "다음"으로 넘어갑니다.
    - `i`: 번호, 값, y/n을 입력합니다. 이 입력줄에서 `s` = 그 항목 건너뛰기, `d` = 미리보기, `w` = 저장, `c` = 연결 확인, `q` = 끝.
  - 항목:

    | # | 항목 | real.yaml 키 | 방법 |
    |---|---|---|---|
    | 1 | 카메라 지정 | `cameras.overview / wrist` | 영상 카메라마다 스냅샷 PNG를 찍고(`outputs/config_wizard/snapshots/`) 번호로 고릅니다(메타데이터 노드는 번호 없이 회색으로). 해상도와 MJPG도 정합니다. 고정 이름으로 저장돼요: 시리얼이 유일하면 by-id, 시리얼이 같은 카메라가 둘이거나 by-id가 없으면 by-path(USB 포트 기준: 포트를 바꿔 꽂으면 다시 지정). 끝에 두 카메라 동시 열기 검사를 해요 |
    | 2 | 시리얼 포트 | `hardware.port` | `/dev/serial/by-id` 경로로 바꿉니다(USB를 다시 꽂아도 같은 이름) |
    | 3 | 그리퍼 열림/닫힘 % | `joints.gripper_open_pct / closed_pct` | A(기본): 토크를 끄고 손으로 끝까지 열고 Enter, 끝까지 닫고 Enter. B: 그리퍼만 토크를 켜고(전류 제한) 천천히 양 끝까지 움직여 잽니다(`yes` 확인 필요) |
    | 4 | 잡기 전류 | `grasp.current_min_mA` | 그리퍼만 토크를 켜서 빈손으로 닫고, 큐브를 쥐고 닫습니다. 두 전류의 가운데 값을 제안해요(`yes` 확인 필요) |
    | 5 | overview 보정 | `calibration.overview.size / K / dist / T_world_cam` | 체커보드를 N장 찍고(2초 간격) 내부 보정을 합니다. 보드를 테이블에 평평하게 두고 코너 0의 world x,y와 yaw를 입력하면 외부 보정을 합니다. 끝나면 재투영 오차, 카메라 위치, `projection.png`가 나와요 |
    | 6 | 관절 sign/offset | `joints.sign / offset` | 팔 토크를 끕니다(먼저 물어봐요. 팔을 받치세요). 관절마다 시뮬의 + 방향(글로 설명)으로 손으로 돌려 sign을 정하고, 팔을 시뮬 홈 자세로 맞추면 offset을 계산해요 |
    | 7 | HSV | `env.perception` | live_mask를 웹으로 띄웁니다(`ssh -L` 안내가 나와요). 'save yaml'로 만든 `outputs/live_mask/hsv.yaml`을 병합해요 |

  - 저장(`w`)
    1. diff 미리보기가 나옵니다.
    2. `y`로 확인합니다.
    3. `configs/real.yaml.bak.<시각>`으로 백업합니다.
    4. 바뀐 키의 줄만 고칩니다(주석과 순서 유지).
    5. 연결 확인을 다시 할지 물어봐요.
  - 안전
    - 기본은 토크 끔입니다. 움직이는 것은 그리퍼뿐이고, 움직이기 전에 `yes`를 물어요.
    - `Space` = 즉시 정지: 그리퍼가 그 자리에 멈추고 토크가 꺼집니다.
    - 끝낼 때 그리퍼 토크를 끄고, 다른 관절은 건드리지 않아요.
  - 결과: `outputs/config_wizard/`에 실행마다 덮어씁니다.
    - `log.txt`
    - `measurements.json`
    - `diff.txt`
    - `snapshots/`, `board/`
    - `extrinsics_board.png`, `projection.png`
  - 직접 실행: `python -m framework.real.config_wizard`. 장치 없이 흐름만 보려면 `--backend sim`을 쓰세요(숨은 보정값이 있는 에뮬레이션).
- **단계별 실행** (인식 / 동작 / Policy Step / 전체): 실물 파이프라인을 한 단계씩 실행하며 어디서 안 되는지 찾습니다.
  - 옵션(항목끼리 공유):
    - `backend` omx / sim / fake
    - `dry-run`: yes면 모터에 아무것도 쓰지 않고 보낼 명령만 출력
    - `목표 색`
    - `앞 단계부터`: auto = omx는 지금 자세에서 그 단계만, sim / fake는 앞 단계부터 같이
    - `정책`: act / scripted
  - 순서 예: 연결 확인 → 홈 이동 → choose → Approach_to_obj → Pick → Check → Approach_to_bowl → Place.
    - **choose**: 움직이지 않고 모든 색의 후보 큐브와 그릇을 마스킹해서 보여주고, 목표 색에서 집을 물체를 고릅니다.
      - 같은 규칙: 도달 가능하고 그릇 밖인 큐브
      - `choose_masked.png`: 고른 물체는 흰 테두리 + TARGET
      - `choose_mask_only.png`
      - 로그: 후보 표와 글자 지도 (`@` = 고른 물체)
    - 이름 대응: Approach_to_obj = mv-to-cube, Pick = grasp(+들기·재시도), Check = verify, Approach_to_bowl = mv-to-bowl,
      Place = place.
    각 단계는 인식 결과(목표 큐브·그릇)를 `outputs/stages/state.json`에 남기고, 다음 단계가 그것을 이어서 씁니다
    (omx에서는 팔이 앞 단계가 끝난 자리에서 시작). 끝날 때 "홈 자세로 돌아갈까요? [y/N]"에 `n`이면 그 자리에 머뭅니다.
  - 움직이는 항목(dry-run이 아닐 때): 확인 창에 `yes` → 프로그램이 첫 동작 전에 한 번 더 물어요(`i` → `y`).
    안전 필터(관절 한계·속도 제한·바닥·재동기)는 실물 구동과 같고, `Space` / `s` = SIGINT → 자세 유지.
  - 결과: `outputs/stages/<시각>_<단계>/`
    - `result.json`: 단계별 성공/실패·사유·데이터
    - `log.txt`
    - 시작·끝 프레임과 인식 오버레이 이미지

    로그에는 `[stage] 결과: 성공 ✓ / 실패 ✗ — 사유`와 이미지 경로가 남아요.
    직접 실행: `python -m framework.real.stage <단계> --backend omx --color red [--dry-run]`.
- 실물 순서:
  1. **연결 확인** → **인식만** → (dry-run=yes로) **전체 1회**: 인식과 보낼 명령만 확인합니다.
  2. **실물 대화형**: `Enter` → backend `omx` → `Enter` → 확인 창에 정확히 `yes` 입력(그 외는 취소)
     → 프로그램이 "홈 자세로 천천히 이동할까요? [y/N]"를 한 번 더 물어요: `i` → `y` → `Enter` (2단계 확인)
     → `i`로 색 명령(빨강 …). 실물 구동 중에는 상단 바가 빨간 "Space = 비상 정지"로 바뀝니다.
  3. **정지**: `Space`(어느 화면, 입력줄에서도) 또는 `s` = 즉시 Ctrl-C(SIGINT) → 현재 자세 유지
     → "홈 자세로 천천히 돌아갈까요? [Y/n]"에 `i`로 `y`/`n`. 여기서 `Space`를 한 번 더 누르면 홈 복귀 없이
     자세를 유지한 채 끝납니다. 종료 후 토크는 유지됩니다(`hardware.torque_off_on_exit: false`, 팔이 처지지 않게).
  - 실물 구동 중 TUI를 끝내거나 SSH가 끊기면(tmux 밖): SIGINT → 홈 복귀 질문에 자동으로 `n` → 자세 유지·토크 유지로 종료.
  - 실물 구동 중 입력줄에는 공백 없는 명령만 쓰세요(빨강, red, r, q): `Space`는 항상 정지 키입니다.
  - 웹 런처에는 실물 구동이 없습니다(정지 키가 네트워크·브라우저를 거치지 않도록 TUI에서만).
- 모터 연결·홈 자세 테스트 (실물 구동 전에):
  1. **연결 확인**: 4·5단계가 모터 응답·위치·토크·온도·전압·하드웨어 오류와 홈 자세와의 차이를 보여줍니다(읽기 전용).
  2. **키보드 조종**: `Enter` → 옵션(빈칸 = `configs/real.yaml` 값) → `yes` → 같은 연결 확인 후 토크를 켜고 현재 자세를 유지합니다
     (카메라는 열지 않음). 실행 중 `Enter` = 조종 키 켜기(상단 바 표시), `Esc` = 끄기.
     - 관절: `q/a` J1, `w/s` J2, `e/d` J3, `r/f` J4, `t/g` J5 (+/−, 한 번 = 관절 스텝). 누르고 있으면 계속, 떼면 바로 멈춤.
     - 그리퍼 끝(TCP): `↑↓` x(앞뒤), `←→` y(좌우), `u/j` 또는 `PgUp/PgDn` z(위아래). 그리퍼: `o/c` 한 칸, `O/C` 끝까지
       (`joints.gripper_open_pct / closed_pct`가 비어 있으면 그리퍼는 안 움직임).
     - `h` = 홈 자세(`configs/env.yaml robot.home_q`, null이면 로봇 기본값 [0, -1.0, 0.6, 1.2, 0] rad)로 홈 속도로 천천히.
     - `Space` = 그 자리 정지(프로그램은 계속), `s`(조종 키 꺼진 상태) = 종료: SIGINT → 자세 유지, 토크 유지.
     - 파라미터: `+/-` 조종 속도, `,/.` 홈 속도, `[/]` 스텝(관절 deg·TCP mm 함께). 속도는 `safety.max_joint_vel`을 넘지 않습니다.
       `P` = `configs/real.yaml`에 저장(`teleop.jog_speed / step_deg / step_mm`, `safety.home_speed`: 실물 구동의 홈 속도도 바뀜).
       `i`로 직접 입력도 돼요: `jog_speed=0.4`, `home_speed=0.3`, `step_deg=2`, `step_mm=5`, `home`, `status` (공백 없이).
     - 안전은 실물 구동과 같습니다: 관절 한계, 바닥(`tcp_z_min`) 아래로 안 감, 명령과 실제가 크게 벌어지면 멈춤(재동기).
       시작할 때 관절이 한계 밖이면 저절로 끌어오지 않고, 그 관절은 한계 안쪽으로만 움직입니다.
  - 키보드 조종·단계 실행·실물 대화형·연결 확인은 같은 시리얼 포트를 쓰므로 `omx`에서는 동시에 못 켭니다(TUI가 막아요).
    웹 런처에는 없습니다.
- 짧게: `./tui.sh` 만 쳐도 돼요. Jetson 호스트처럼 LeRobot이 없으면 `air-pnp-jetson` 이미지로 위 compose 명령을 대신 실행해요(`--docker` 강제, `--host` 호스트 python 강제).
- `tui` / `launcher` / `mask` 는 카메라·OMX가 안 꽂혀 있어도 시작해요(`/dev` 마운트). 나중에 꽂은 장치도 바로 보여요. `real` / `check` 는 `.env` 의 장치가 있어야 시작해요.

## 구성

| 파일 | 내용 |
|---|---|
| `Dockerfile` | 베이스 `dustynv/pytorch:2.7-r36.4.0-cu128-24.04` (JetPack 6 / L4T r36.4, Ubuntu 24.04, Python 3.12, CUDA torch 2.7). torch는 베이스 그대로 고정(pip constraints), torchvision은 Jetson 인덱스에서. LeRobot은 공식 `huggingface/lerobot` 커밋 `1396b9f`를 받아 설치. MuJoCo는 시뮬용(`INSTALL_MUJOCO=0`이면 빼고 빌드; 실물 모드는 MuJoCo 없이 동작) |
| `Dockerfile.dockerignore` | 빌드에 넣을 것만 허용: `sim/ main/ framework/ perception/ planning/ configs/ run_framework.sh` |
| `entrypoint.sh` | 체크포인트 확인 / 다운로드 → `./run_framework.sh "$@"` |
| `docker-compose.yml` | `sim`(웹 뷰어), `real`(`--real`), `check`(`python -m framework.real_check`). `runtime: nvidia`, `network_mode: host`, 볼륨 `ckpt`, `hf-cache`(LeRobot 캘리브레이션 포함), `configs/real.yaml`·`outputs/` 바인드 |
| `.env.example` | `HF_TOKEN`, `HF_CKPT_REPO`, 장치 경로(`OMX_PORT`, `OVERVIEW_CAM`, `WRIST_CAM`) |

빌드 인자: `--build-arg BASE_IMAGE=...`, `JETSON_PIP_INDEX=...`, `LEROBOT_COMMIT=...`, `INSTALL_MUJOCO=0|1`.

## 실물 투입 전

`configs/real.yaml`은 호스트 파일이 그대로 컨테이너에 연결됩니다(다시 빌드할 필요 없음). `null`인 REQUIRED 값이 있으면
`--real`이 시작하지 않고 빠진 키를 알려줍니다. 점검 / 보정 도구는 토크를 켜지 않습니다:

```bash
C="docker compose -f deploy/jetson/docker-compose.yml run --rm check"
$C --motors --watch 20          # 관절값: LeRobot deg / %, 시뮬 rad, TCP. 손으로 홈 자세 [0,-1.0,0.6,1.2,0] 맞춰 sign/offset 확인
$C --cameras                    # outputs/real_check/{overview,wrist}.png
$C --capture-board 20           # 체커보드 사진 20장 → $C --calib-intrinsics outputs/real_check/board
$C --calib-extrinsics --board-origin 0.15,-0.06 --board-yaw 0   # 테이블에 둔 보드로 T_world_cam
$C --projection                 # 잡을 수 있는 반경 / 베이스를 overview에 그려 확인
$C --hsv                        # 색 마스크 미리보기 (outputs/real_check/hsv_overlay.png)
```

실시간 HSV 마스크 뷰어(브라우저에서 HSV 조정, `save yaml` → `outputs/live_mask/hsv.yaml`을 `configs/real.yaml`의 `env:`에 붙여넣기):
`docker compose -f deploy/jetson/docker-compose.yml run --rm mask [--camera wrist] [--color red]` → 노트북 `ssh -L 8081:localhost:8081 <user>@<jetson>` → http://localhost:8081

웹 런처(시뮬 · 마스킹 · real_check · `--real --dry-run`을 한 페이지에서 시작/중지/로그): `docker compose -f deploy/jetson/docker-compose.yml run --rm launcher` → 노트북 `ssh -L 8000:localhost:8000 <user>@<jetson>` → http://localhost:8000 (로컬은 `./launcher.sh`)

채울 값과 이유는 `configs/real.yaml` 주석과 `framework/README.md`의 "실물 모드"에 있습니다.

안전장치: 시작할 때 홈 자세로 천천히 이동하기 전에 확인 질문, 스텝당 관절 변화 제한(`safety.max_joint_vel`), 관절
한계 클리핑, TCP가 테이블 아래로 가는 명령은 정지, `--dry-run`(토크 끔), Ctrl-C → 현재 자세 유지 후 종료
(홈 복귀 여부를 물음). 종료 후에도 기본은 토크 유지(`hardware.torque_off_on_exit: false`: 팔이 처지지 않게).
