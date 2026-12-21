#!/usr/bin/env bash
# SSH terminal UI for every tool of this repo: ./tui.sh   (keys: ↑↓ Enter s i d ? q)
# Same python choice as run_framework.sh (AIR_PNP_PY first). Run it inside tmux to survive SSH drops.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [ -z "${AIR_PNP_PY:-}" ]; then
  if [ -x "$HOME/miniconda3/envs/air-pnp-train/bin/python" ]; then
    AIR_PNP_PY="$HOME/miniconda3/envs/air-pnp-train/bin/python"
  else
    AIR_PNP_PY="$(command -v python3 || command -v python || true)"
  fi
fi
# On the Jetson host (no LeRobot there): run the same TUI in the prebuilt container instead.
#   ./tui.sh --docker  force the container   ./tui.sh --host  force this machine's python
MODE=auto
case "${1:-}" in --docker) MODE=docker; shift ;; --host) MODE=host; shift ;; esac
if [ "$MODE" != host ] && [ ! -f /.dockerenv ]; then
  if [ "$MODE" = docker ] || { [ -n "$AIR_PNP_PY" ] && ! "$AIR_PNP_PY" -c "import lerobot" >/dev/null 2>&1; } \
       || [ -z "$AIR_PNP_PY" ]; then
    if command -v docker >/dev/null 2>&1 && docker image inspect air-pnp-jetson:latest >/dev/null 2>&1; then
      echo "[tui.sh] LeRobot 없는 호스트 → 컨테이너로 실행 (docker compose run --rm tui)" >&2
      exec docker compose -f deploy/jetson/docker-compose.yml run --rm tui "$@"
    fi
    [ "$MODE" = docker ] && { echo "air-pnp-jetson 이미지가 없어요: docker compose -f deploy/jetson/docker-compose.yml build sim" >&2; exit 1; }
    echo "[tui.sh] 주의: $AIR_PNP_PY 에 lerobot이 없어요(모터/정책 작업 실패). 이미지가 있으면 컨테이너로 실행돼요." >&2
  fi
fi
if [ -z "$AIR_PNP_PY" ] || ! command -v "$AIR_PNP_PY" >/dev/null 2>&1; then
  echo "python을 찾지 못했어요 (AIR_PNP_PY=/path/to/python 으로 지정)" >&2
  exit 1
fi
case "${LC_ALL:-${LC_CTYPE:-${LANG:-}}}" in      # Hangul input/output needs a UTF-8 locale
  *UTF-8*|*utf8*|*UTF8*|*utf-8*) ;;
  *) export LC_ALL=C.UTF-8 ;;
esac
export AIR_PNP_PY
exec "$AIR_PNP_PY" -m framework.tui "$@"
