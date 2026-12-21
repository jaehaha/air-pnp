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
