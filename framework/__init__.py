"""Command -> learned pick-and-place (see framework/README.md).  python -m framework "빨간 큐브 그릇에 넣어" --seed 0"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "main"):                  # main/ modules import each other by bare name (run_pipeline, masks)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
