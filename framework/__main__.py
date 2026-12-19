"""python -m framework "빨간 큐브 그릇에 넣어" --seed 0 [--video out.mp4] [--viewer] [--score]   one command
   python -m framework --seed 0                                                               REPL (same scene)

Runs with the air-pnp-train env (torch) for the learned policies:
   MUJOCO_GL=egl TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python -m framework ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import ROOT  # noqa: F401  (sets sys.path for main/)
from .app import add_args, build_robot, save_video
from .executor import execute
from .parser import make_parser

QUIT = {"q", "quit", "exit", "종료", "끝", "그만"}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m framework", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", help="one command (omit for the REPL)")
    add_args(ap)
    args = ap.parse_args(argv)

    R = build_robot(args)
    parser = make_parser(args.parser, R.env.cfg.cubes.colors)
    R.reset_scene(args.seed)
    results = []
    try:
        if args.command is not None:
            results.append(execute(R, parser, args.command))
        else:
            print(f"장면 seed {args.seed}. 명령을 입력하세요 (예: \"빨간 큐브 그릇에 넣어\", \"전부\"; 종료: q)")
            while True:
                try:
                    line = input("명령> ")
                except EOFError:
                    break
                line = line.strip()
                if not line:
                    continue
                if line.lower() in QUIT:
                    break
                results.append(execute(R, parser, line))
    finally:
        if getattr(R, "viewer", None) is not None:
            R.viewer.close()
        save_video(args, R)
        if args.log_json:
            Path(args.log_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.log_json).write_text(json.dumps({"seed": args.seed, "results": [r.to_dict() for r in results]},
                                                      indent=1, default=_json_default, ensure_ascii=False))
    return 0 if results and all(r.ok for r in results) else 1


def _json_default(o):
    import numpy as np
    if isinstance(o, np.ndarray):
        return None if o.dtype == bool else o.tolist()      # masks are dropped
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


if __name__ == "__main__":
    sys.exit(main())
