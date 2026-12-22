"""TUI 'Config' (framework.real.config_wizard) without devices: saving edits only the changed lines of
configs/real.yaml (comments, order kept); the steps find the emulated arm's hidden calibration; the save writes a
backup; the TUI job builder. Every write goes to a temporary copy.

    python -m unittest framework.tests.test_config_wizard"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from framework import procs
from framework.real import config_wizard as W
from framework.real.config import DEFAULT_REAL_CONFIG, load_real_config


def _comments(text: str) -> list[str]:
    return [m.group(0).strip() for m in re.finditer(r"#.*$", text, re.M)]


class TestYamlLines(unittest.TestCase):
    UPD = {("joints", "gripper_open_pct"): 82.0, ("joints", "gripper_closed_pct"): 18.5,
           ("grasp", "current_min_mA"): 150.0, ("hardware", "port"): "/dev/serial/by-id/usb-ROBOTIS_X-if00",
           ("calibration", "overview", "K"): [600.1, 600.2, 320.0, 240.0],
           ("calibration", "overview", "T_world_cam"): [[1.0, 0.0, 0.0, 0.1], [0.0, -1.0, 0.0, 0.0],
                                                        [0.0, 0.0, -1.0, 0.8], [0.0, 0.0, 0.0, 1.0]],
           ("cameras", "overview"): {"index_or_path": "/dev/v4l/by-id/usb-cam-video-index0", "width": 640,
                                     "height": 480, "fps": 30, "fourcc": "MJPG"},
           ("joints", "sign"): [1, -1, 1, -1, 1], ("joints", "offset"): [0.05, -0.1, 0.08, 0.0, -0.03],
           ("env", "perception"): {"hsv": {"red": [[[0, 120, 70], [8, 255, 255]]]},
                                   "bowl_hsv": [[[11, 150, 25], [18, 185, 170]]]}}

    def test_only_changed_lines_comments_kept(self):
        old = DEFAULT_REAL_CONFIG.read_text()
        new = W.apply_updates(old, self.UPD)
        self.assertEqual(_comments(old), _comments(new))                  # every comment, in order
        d_old, d_new = yaml.safe_load(old), yaml.safe_load(new)
        self.assertEqual(d_new["joints"]["gripper_open_pct"], 82.0)
        self.assertEqual(d_new["calibration"]["overview"]["T_world_cam"][2][3], 0.8)
        self.assertEqual(d_new["env"]["perception"]["hsv"]["red"], [[[0, 120, 70], [8, 255, 255]]])
        self.assertEqual(d_new["cameras"]["wrist"], d_old["cameras"]["wrist"])
        self.assertEqual(list(d_new), list(d_old))                         # key order
        lo, ln = old.split("\n"), new.split("\n")
        keys = ("port:", "overview:", "sign:", "offset:", "gripper_open_pct:", "gripper_closed_pct:",
                "current_min_mA:", "K:", "T_world_cam:", "perception:")
        changed = [a for a in lo if a not in ln]
        self.assertTrue(changed)
        for a in changed:                                                  # no other line touched
            self.assertTrue(a.strip().startswith(keys), a)
        self.assertIn("  gripper_open_pct: 82.0         # REQUIRED", ln)   # comment column kept

    def test_missing_key_and_flow_mapping(self):
        text = "a:\n  b: 1   # keep\n  c: {x: 1, y: 2}  # flow\n# end\n"
        new = W.apply_updates(text, {("a", "c", "y"): 5, ("a", "d"): [1, 2], ("e",): "s"})
        self.assertEqual(yaml.safe_load(new), {"a": {"b": 1, "c": {"x": 1, "y": 5}, "d": [1, 2]}, "e": "s"})
        self.assertIn("# keep", new)
        self.assertIn("# flow", new)
        self.assertIn("# end", new)

    def test_lerobot_units(self):
        cal = {"homing_offset": 0, "range_min": 1000, "range_max": 3000, "drive_mode": 0}
        self.assertAlmostEqual(W.lerobot_norm(2000, cal, "deg"), 0.0)
        self.assertAlmostEqual(W.lerobot_norm(2000 + 4095 / 4, cal, "deg"), 90.0)
        self.assertAlmostEqual(W.lerobot_norm(1500, cal, "pct"), 25.0)
        self.assertAlmostEqual(W.lerobot_unnorm(25.0, cal), 1500.0)


def _wizard(tmp: Path, answers: list[str]):
    cfg = tmp / "real.yaml"
    cfg.write_text(DEFAULT_REAL_CONFIG.read_text())
    a = argparse.Namespace(backend="fake", real_config=str(cfg), seed=0, fake_frames=None, out=str(tmp / "out"),
                           hsv_yaml=str(tmp / "hsv.yaml"), conncheck_out=None, echo=False)
    w = W.Wizard(a)
    rc = load_real_config(cfg)
    frame = np.zeros((48, 64, 3), np.uint8)
    w.dev = W.EmuDev("fake", rc, {"overview": frame, "wrist": frame}, None, None, W.DEFAULT_HOME)
    return w, cfg, io.StringIO("\n".join(answers) + "\n")


class TestWizardEmulated(unittest.TestCase):
    def test_finds_the_hidden_calibration_and_saves(self):
        answers = ["3", "a", "", "",                                   # gripper by hand
                   "4", "yes", "", "", "", "", "",                     # current: empty / cube / remove / accept
                   "6", "y", "", "", "", "", "", "",                   # arm torque off, 5 joints, home
                   "w", "y", "n", "q"]                                  # save (no connection check), quit
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            w, cfg, stdin = _wizard(tmp, answers)
            old = cfg.read_text()
            dev = w.dev
            with contextlib.redirect_stdout(io.StringIO()) as out, _stdin(stdin):
                self.assertEqual(w.run(), 0)
            log = out.getvalue()
            new = yaml.safe_load(cfg.read_text())
            j = new["joints"]
            self.assertEqual(j["gripper_open_pct"], dev.true_open)
            self.assertEqual(j["gripper_closed_pct"], dev.true_closed)
            self.assertEqual(j["sign"], dev.true_sign.astype(int).tolist())
            np.testing.assert_allclose(j["offset"], dev.true_off, atol=0.03)    # "by eye" home pose
            self.assertGreater(new["grasp"]["current_min_mA"], 20)
            self.assertLess(new["grasp"]["current_min_mA"], 300)
            self.assertEqual(_comments(old), _comments(cfg.read_text()))
            baks = list(tmp.glob("real.yaml.bak.*"))
            self.assertEqual(len(baks), 1)
            self.assertEqual(baks[0].read_text(), old)
            self.assertFalse(dev.torque_grip)                                     # gripper torque off afterwards
            self.assertIn("✓ 저장", log)
            self.assertTrue((tmp / "out" / "measurements.json").exists())
            self.assertTrue((tmp / "out" / "diff.txt").exists())

    def test_skip_and_quit_without_saving(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            w, cfg, stdin = _wizard(tmp, ["3", "a", "", "", "6", "s", "q", "q"])
            old = cfg.read_text()
            with contextlib.redirect_stdout(io.StringIO()) as out, _stdin(stdin):
                self.assertEqual(w.run(), 0)
            self.assertEqual(cfg.read_text(), old)                                 # nothing written
            self.assertFalse(list(tmp.glob("real.yaml.bak.*")))
            self.assertIn("joints", w.skipped)
            self.assertIn("건너뜀", out.getvalue())


@contextlib.contextmanager
def _stdin(f):
    old = sys.stdin
    sys.stdin = f
    try:
        yield
    finally:
        sys.stdin = old


class TestCameraItem(unittest.TestCase):
    def test_metadata_hidden_and_together_fails(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            w, cfg, stdin = _wizard(tmp, ["1", "1", "", "", "2", "", "", "q", "q"])
            w.dev.together_ok = False                                  # the second camera gets 0 frames
            with contextlib.redirect_stdout(io.StringIO()) as out, _stdin(stdin):
                w.run()
            log = out.getvalue()
            self.assertIn("fake:meta: (메타데이터 노드, 영상 아님", log)
            self.assertNotIn("3) fake:meta", log)                     # not a numbered choice
            self.assertIn("✗ 동시 열기", log)
            self.assertIn("USB 컨트롤러", log)
            self.assertEqual(w.updates[("cameras", "wrist")]["index_or_path"], "fake:wrist")


class TestBuilder(unittest.TestCase):
    def test_config_job(self):
        cmd, _, _ = procs.build("config", {"backend": "sim", "seed": "3"})
        self.assertEqual(cmd[1:], ["-m", "framework.real.config_wizard", "--backend", "sim", "--no-echo",
                                   "--seed", "3"])
        cmd, _, _ = procs.build("config", {"backend": "omx", "seed": "3"})
        self.assertNotIn("--seed", cmd)
        with self.assertRaises(ValueError):
            procs.build("config", {"backend": "nope"})


if __name__ == "__main__":
    unittest.main()
