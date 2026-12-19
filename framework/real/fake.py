"""Frames for framework.real.hardware.FakeHardware (tests of --real without devices or MuJoCo):

    python -m framework.real.fake --record outputs/real_fake/scene.npz --seed 120900     # needs MuJoCo (sim env)
    ./run_framework.sh --real --dry-run --backend fake --fake-frames outputs/real_fake/scene.npz

Saves the overview and wrist renders at the home pose and the overview K / T (as a calibration would give)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def record(out, seed: int):
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "main")]
    from sim import PickPlaceEnv
    env = PickPlaceEnv()
    env.reset(seed=seed)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, overview=env.render("overview"), wrist=env.render("wrist"),
                        K_overview=env.camera_intrinsics("overview"), T_overview=env.camera_extrinsics("overview"),
                        seed=seed)
    print(f"wrote {out} (seed {seed})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", required=True)
    ap.add_argument("--seed", type=int, default=120900)
    a = ap.parse_args()
    record(a.record, a.seed)
