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

- 화면: 왼쪽 작업 목록(시뮬 · 마스킹 · 점검 motors/cameras/hsv/projection · 실물 dry-run · 실물 구동), 오른쪽 로그,
  아래 입력줄. 키: `↑↓` 선택, `Enter` 옵션 폼 열고 시작, `s` 중지, `i` 색 명령·y/n 입력(빨강, r, q …), `d` 장치,
  `?` 도움말, `q` 종료, `Space` 실물 비상 정지.
- 마스킹은 영상 없이 색별 개수 · 중심 픽셀 · 픽셀 수 · fps를 텍스트로 갱신합니다.
- 영상이 필요하면 화면에 나온 포트로 노트북에서 한 번 더 접속합니다: `ssh -L 8080:localhost:8080 <user>@<jetson>`
  (시뮬 8080, 마스킹 8082 …) → 노트북 브라우저 `http://localhost:8080`.
- TUI를 끝내면(`q`, Ctrl-C, SSH 끊김) TUI가 띄운 프로세스가 모두 정리됩니다. 계속 돌려야 하면 tmux 안에서 실행하세요
  (`tmux`가 없으면 Jetson 관리자에게 설치 여부를 확인하세요. 다시 붙기: `tmux attach -t pnp`).
- 실물 순서:
  1. **실물 dry-run** (토크 끔): 인식과 보낼 명령만 확인합니다.
  2. **실물 구동**: `Enter` → backend `omx` → `Enter` → 확인 창에 정확히 `yes` 입력(그 외는 취소)
     → 프로그램이 "홈 자세로 천천히 이동할까요? [y/N]"를 한 번 더 물어요: `i` → `y` → `Enter` (2단계 확인)
     → `i`로 색 명령(빨강 …). 실물 구동 중에는 상단 바가 빨간 "Space = 비상 정지"로 바뀝니다.
  3. **정지**: `Space`(어느 화면, 입력줄에서도) 또는 `s` = 즉시 Ctrl-C(SIGINT) → 현재 자세 유지
     → "홈 자세로 천천히 돌아갈까요? [Y/n]"에 `i`로 `y`/`n`. 여기서 `Space`를 한 번 더 누르면 홈 복귀 없이
     자세를 유지한 채 끝납니다. 종료 후 토크는 유지됩니다(`hardware.torque_off_on_exit: false`, 팔이 처지지 않게).
  - 실물 구동 중 TUI를 끝내거나 SSH가 끊기면(tmux 밖): SIGINT → 홈 복귀 질문에 자동으로 `n` → 자세 유지·토크 유지로 종료.
  - 실물 구동 중 입력줄에는 공백 없는 명령만 쓰세요(빨강, red, r, q): `Space`는 항상 정지 키입니다.
  - 웹 런처에는 실물 구동이 없습니다(정지 키가 네트워크·브라우저를 거치지 않도록 TUI에서만).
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
