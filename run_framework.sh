#!/usr/bin/env bash
# 대화형 실행: 랜덤 장면을 띄우고, 색을 입력하면 그 큐브를 그릇에 넣어요.
#   ./run_framework.sh                  랜덤 장면 (seed 출력), 디스플레이가 있으면 MuJoCo viewer 창
#   ./run_framework.sh --seed 120903    그 장면으로 고정
#   ./run_framework.sh --no-viewer --video out.mp4
#   ./run_framework.sh --web            브라우저 웹 뷰어 (이 컴퓨터 127.0.0.1:8080 에서만 열림, 사용 중이면 다음 포트)
#        맥에서 보기: ssh -L 8080:localhost:8080 <user>@<host>  → 브라우저에서 http://localhost:8080
#        (실제 포트와 ssh 명령은 시작할 때 출력됨; --web-port N, --pace 1.0 = 실시간 속도, 0 = 최대 속도)
#        --web-camera overview(기본)|topdown|wrist|free : 시작 카메라 (이후 브라우저에서 바꿀 수 있음)
#   ./run_framework.sh --real           실물 OMX + 카메라 (configs/real.yaml; 홈 이동 전 확인 질문)
#   ./run_framework.sh --real --dry-run 토크 끔: 카메라 / 인식 / 정책만 돌고 보낼 명령은 출력만
#        점검·보정: python -m framework.real_check --help ;  Jetson 컨테이너: deploy/jetson/README.md
# 다른 옵션: ./run_framework.sh --help   (python -m framework.play)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
# python: AIR_PNP_PY > the air-pnp-train conda env > python3 / python on PATH (containers: deploy/jetson)
if [ -n "${AIR_PNP_PY:-}" ]; then
  PY="$AIR_PNP_PY"
elif [ -x "$HOME/miniconda3/envs/air-pnp-train/bin/python" ]; then
  PY="$HOME/miniconda3/envs/air-pnp-train/bin/python"
else
  PY="$(command -v python3 || command -v python || true)"
fi
if [ -z "$PY" ] || ! command -v "$PY" >/dev/null 2>&1; then
  echo "python을 찾지 못했어요 (AIR_PNP_PY=/path/to/python 으로 지정)" >&2
  exit 1
fi
export TORCH_HOME="${TORCH_HOME:-$PWD/checkpoints/torch_home}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"          # 카메라 렌더링(오프스크린); viewer 창은 GLFW로 따로 열림
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "$PY" -m framework.play "$@"
