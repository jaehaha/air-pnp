"""framework.real without hardware and without MuJoCo:  .venv/bin/python -m unittest framework.tests.test_real -v"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "main")]


def _block_mujoco():
    sys.modules.setdefault("mujoco", None)          # any `import mujoco` now raises ImportError


class TestRealNoMujoco(unittest.TestCase):
    def test_imports_without_mujoco(self):
        code = ("import sys; sys.modules['mujoco'] = None; sys.path[:0] = ['.', 'main']\n"
                "import framework.real.env, framework.real.run, framework.real.hardware, framework.real_check\n"
                "import framework.play, framework.app, run_pipeline\n"
                "assert sys.modules.get('mujoco') is None\nprint('ok')")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])


class TestReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _block_mujoco()
        from framework.real.config import env_config, load_real_config
        from framework.real.env import GTUnavailable, RealEnv
        from framework.real.hardware import FakeHardware
        cls.GTUnavailable = GTUnavailable
        cls.tmp = tempfile.TemporaryDirectory()
        npz = Path(cls.tmp.name) / "f.npz"
        K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])           # looking straight down from 1 m
        T[2, 3] = 1.0
        np.savez(npz, overview=np.zeros((480, 640, 3), np.uint8), wrist=np.zeros((480, 640, 3), np.uint8),
                 K_overview=K, T_overview=T)
        cls.rc = load_real_config()
        cls.cfg = env_config(cls.rc)
        cls.home = np.array([0.0, -1.0, 0.6, 1.2, 0.0])

        def make(dry=False):
            rc = load_real_config()
            hw = FakeHardware(rc, npz, cls.home, lag=1.0)
            hw.fill_calibration(rc)
            rc.validate("fake")
            return RealEnv(env_config(rc), rc, hw, dry_run=dry, say=lambda *a, **k: None).connect()
        cls.make = staticmethod(make)

    def test_required_values_for_omx(self):
        from framework.real.config import RealConfigError
        with self.assertRaises(RealConfigError) as cm:
            self.rc.validate("omx")
        for key in ("gripper_open_pct", "current_min_mA", "overview.K", "T_world_cam"):
            self.assertIn(key, str(cm.exception))

    def test_unit_round_trip(self):
        rc = self.make().rc
        q = np.array([0.3, -0.7, 0.4, 1.1, -0.2])
        np.testing.assert_allclose(rc.deg_to_q(rc.q_to_deg(q)), q, atol=1e-12)
        self.assertAlmostEqual(rc.pct_to_grip(rc.grip_to_pct(0.37, 1.0, 0.0), 1.0, 0.0), 0.37)

    def test_gt_is_unavailable(self):
        env = self.make()
        for f in (lambda: env.cube_poses(), lambda: env.cube_in_bowl(0), lambda: env.bowl_xy,
                  lambda: env.cube_mask(0), lambda: env.bowl_mask(), lambda: env.model, lambda: env.bowl_place_pos()):
            with self.assertRaises(self.GTUnavailable):
                f()

    def test_rate_limit_and_joint_clip(self):
        env = self.make()
        q0 = env.get_joint_positions()
        env.step(np.append(q0 + [1.0, 0, 0, 0, 0], 1.0))                 # 1 rad jump in one step
        dq = env.get_joint_positions() - q0
        self.assertAlmostEqual(dq[0], env.rc.max_joint_vel * env.control_dt, places=6)
        self.assertEqual(env.stats["rate_limited"], 1)
        q, _, why = env.safe_command(np.append(q0 + [10.0, 0, 0, 0, 0], 1.0))
        self.assertIn("joint_clipped", why)
        self.assertLessEqual(q[0], env.hi[0] + 1e-12)

    def test_floor_hold(self):
        env = self.make()
        r = env.kin.ik([0.18, 0.0, -0.03])                                # TCP below the table
        q_low = r.q
        env.rc.max_joint_vel = 100.0                                      # let the step reach it at once
        q, _, why = env.safe_command(np.append(q_low, 1.0))
        if env.kin.fk(q_low)[0][2] < env.rc.tcp_z_min:
            self.assertIn("floor_holds", why)
            np.testing.assert_allclose(q, env.get_joint_positions())

    def test_dry_run_writes_nothing(self):
        env = self.make(dry=True)
        q0 = env.get_joint_positions()
        for _ in range(5):
            env.step(np.append(q0 + 0.2, 0.0))
        np.testing.assert_allclose(env.get_joint_positions(), q0)
        self.assertEqual(env.stats["steps"], 5)

    def test_wrist_extrinsics_follow_fk(self):
        env = self.make()
        T = env.camera_extrinsics("wrist")
        cam_pos = -T[:3, :3].T @ T[:3, 3]
        tcp = env.tcp_pose()[0]
        self.assertLess(np.linalg.norm(cam_pos - tcp), 0.15)              # camera rides on the gripper
        self.assertGreater(tcp[2], 0.05)                                  # home pose above the table


if __name__ == "__main__":
    unittest.main()
