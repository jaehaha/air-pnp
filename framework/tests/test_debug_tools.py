"""Real-robot debugging tools without devices: the connection check runs to the end and writes its results when
nothing is connected; the stage / check job builders; keyboard teleop never moves a joint on its own.

    python -m unittest framework.tests.test_debug_tools"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from framework import procs
from framework.real.config import DEFAULT_REAL_CONFIG, env_config, load_real_config


def _nodev_config(tmp: Path) -> Path:
    """configs/real.yaml with a serial port and cameras that do not exist."""
    import re
    s = DEFAULT_REAL_CONFIG.read_text()
    s = re.sub(r"(?m)^(  port:)\s*\S+", r"\1 /dev/ttyACM_missing_for_test", s)
    s = re.sub(r"index_or_path: [^,]+,", "index_or_path: /dev/video_missing_for_test,", s)
    p = tmp / "real.yaml"
    p.write_text(s)
    return p


class TestConnectionCheck(unittest.TestCase):
    def test_runs_to_the_end_without_devices(self):
        from framework.real.conncheck import Check
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            args = argparse.Namespace(real_config=str(_nodev_config(tmp)), port=None, camera=None,
                                      no_policy_load=True, out_root=str(tmp / "cc"))
            from unittest import mock
            with contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch("framework.real.vdev.nodes", return_value=[]):   # never touch real /dev/video*
                code = Check(args).run()
            self.assertEqual(code, 1)                                  # missing port / cameras = FAIL
            out = tmp / "cc"                      # results are written straight here (overwritten every run)
            self.assertFalse((tmp / "cc" / "latest").exists())       # no per-run folders / latest link any more
            for f in ("summary.txt", "summary.json", "steps/03_serial.log", "steps/09_checkpoints.log"):
                self.assertTrue((out / f).exists(), f)
            st = {s["key"]: s["status"] for s in json.loads((out / "summary.json").read_text())["steps"]}
            self.assertEqual(len(st), 9)
            self.assertTrue(all(st.values()))                          # every step got a result
            self.assertEqual(st["serial"], "FAIL")
            self.assertEqual(st["motors"], "SKIP")
            self.assertEqual(st["calibration"], "SKIP")
            self.assertEqual(st["cameras"], "FAIL")
            self.assertEqual(st["perception"], "SKIP")
            self.assertIn("SKIP", (out / "summary.txt").read_text())


class TestBuilders(unittest.TestCase):
    def test_stage_argv(self):
        cmd, meta, env = procs.build("stage", {"stage": "grasp", "backend": "sim", "color": "blue", "dry_run": "yes",
                                               "prep": "no", "policy": "scripted", "seed": "7"})
        self.assertEqual(cmd[1:4], ["-m", "framework.real.stage", "grasp"])
        for a in ("--dry-run", "--confirm-stdin", "--seed"):
            self.assertIn(a, cmd)
        self.assertEqual(cmd[cmd.index("--color") + 1], "blue")
        self.assertEqual(meta["stage"], "grasp")
        cmd, _, _ = procs.build("stage", {"stage": "home", "backend": "omx", "dry_run": "no"})
        self.assertNotIn("--dry-run", cmd)
        self.assertNotIn("--seed", cmd)
        with self.assertRaises(ValueError):
            procs.build("stage", {"stage": "fly"})
        with self.assertRaises(ValueError):
            procs.build("stage", {"stage": "home", "color": "pink"})

    def test_conncheck_and_real_run_argv(self):
        cmd, _, _ = procs.build("conncheck", {"policy_load": "no"})
        self.assertEqual(cmd[1:], ["-m", "framework.real.conncheck", "--no-policy-load"])
        cmd, _, _ = procs.build("real_run", {"backend": "sim", "dry_run": "yes"})
        self.assertIn("--dry-run", cmd)
        cmd, _, _ = procs.build("real_run", {"backend": "sim"})
        self.assertNotIn("--dry-run", cmd)
        self.assertEqual(set(procs.STAGES), set(__import__("framework.real.stage", fromlist=["STAGES"]).STAGES))


class TestTeleopSafety(unittest.TestCase):
    def test_out_of_limit_joint_is_not_pulled_in(self):
        from framework.real.hardware import FakeHardware
        from framework.real.teleop import PARAMS, Teleop
        rc = load_real_config()
        cfg = env_config(rc)
        start = np.array([rc.joint_max[0] + 0.2, -1.0, 0.6, 1.2, 0.0])      # J1 beyond its limit
        hw = FakeHardware(rc, None, start, lag=1.0)
        hw.fill_calibration(rc)
        t = Teleop(rc, cfg, hw, start, {k: v[0] for k, v in PARAMS.items()})
        with contextlib.redirect_stdout(io.StringIO()):
            t.start()
            for _ in range(30):                                        # holding: nothing moves
                t.tick()
                t.read()
            self.assertAlmostEqual(float(t.q_cmd[0]), float(start[0]), places=6)
            t.handle("j 0 +")                                          # further out: refused
            for _ in range(15):
                t.tick()
                t.read()
            self.assertLessEqual(float(t.q_cmd[0]), float(start[0]) + 1e-9)
            q0 = t.q_cmd.copy()
            t.handle("j 0 -")                                          # back inside: allowed, speed-limited
            for _ in range(5):
                prev = t.q_cmd.copy()
                t.tick()
                t.read()
                self.assertLessEqual(float(np.abs(t.q_cmd - prev).max()), rc.max_joint_vel * t.dt + 1e-9)
            self.assertLess(float(t.q_cmd[0]), float(q0[0]))


if __name__ == "__main__":
    unittest.main()
