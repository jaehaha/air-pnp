#!/usr/bin/env bash
# Container entrypoint: make sure the 4 ACT checkpoints are in checkpoints/act (a volume), then run
# ./run_framework.sh with the container's arguments.
# HF_TOKEN comes from the environment (docker compose: .env) and is never written into the image or the volume.
set -euo pipefail
cd /app
REPO="${HF_CKPT_REPO:-realwogus/air-pnp-act}"            # <hf-user>/<repo> with grasp_v3/ place_v2/ mv-to-cube_v2/ mv-to-bowl/ (set in .env)
NEED=(grasp_v3 place_v2 mv-to-cube_v2 mv-to-bowl)
missing=()
for d in "${NEED[@]}"; do
  if [ ! -f "checkpoints/act/$d/config.json" ] || ! ls "checkpoints/act/$d/"*.safetensors >/dev/null 2>&1; then
    missing+=("$d")
  fi
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "[entrypoint] 체크포인트 없음: ${missing[*]} → $REPO 에서 받습니다 (checkpoints/act 볼륨에 저장)"
  if [ -z "$REPO" ]; then
    echo "[entrypoint] HF_CKPT_REPO 가 없어요. deploy/jetson/.env 에 HF_CKPT_REPO=<hf-user>/<repo> 를 넣으세요." >&2
    exit 1
  fi
  if [ -z "${HF_TOKEN:-}" ]; then
    unset HF_TOKEN                   # public repo: no token needed (set HF_TOKEN in .env only for a private repo)
  fi
  mkdir -p checkpoints/act
  includes=()
  for d in "${missing[@]}"; do includes+=(--include "$d/*"); done
  hf download "$REPO" --local-dir checkpoints/act "${includes[@]}"
  for d in "${missing[@]}"; do
    if [ ! -f "checkpoints/act/$d/config.json" ]; then
      echo "[entrypoint] 다운로드 후에도 checkpoints/act/$d/config.json 이 없어요" >&2
      exit 1
    fi
  done
fi
unset HF_TOKEN                       # not needed past this point
if [ "${1:-}" = "launcher" ]; then   # web launcher (compose service `launcher`): ./launcher.sh [--port N]
  shift
  exec ./launcher.sh "$@"
fi
if [ "${1:-}" = "tui" ]; then        # SSH terminal UI (compose service `tui`, needs a tty): ./tui.sh
  shift
  exec ./tui.sh "$@"
fi
exec ./run_framework.sh "$@"
