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

채울 값과 이유는 `configs/real.yaml` 주석과 `framework/README.md`의 "실물 모드"에 있습니다.

안전장치: 시작할 때 홈 자세로 천천히 이동하기 전에 확인 질문, 스텝당 관절 변화 제한(`safety.max_joint_vel`), 관절
한계 클리핑, TCP가 테이블 아래로 가는 명령은 정지, `--dry-run`(토크 끔), Ctrl-C → 현재 자세 유지 후 종료
(홈 복귀 여부를 물음). 종료 후에도 기본은 토크 유지(`hardware.torque_off_on_exit: false`: 팔이 처지지 않게).
