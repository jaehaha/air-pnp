#!/usr/bin/env bash
# Web launcher for every tool of this repo: ./launcher.sh [--port 8000]  → http://localhost:8000/ (127.0.0.1 only)
# Over SSH: ssh -L 8000:localhost:8000 <user>@<host>. Same python choice as run_framework.sh (AIR_PNP_PY first).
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
export AIR_PNP_PY
exec "$AIR_PNP_PY" -m framework.launcher "$@"
