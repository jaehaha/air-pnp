"""USB cameras without devices (a fake /dev + /sys tree, mock captures): metadata nodes are not cameras; two
cameras with the same serial get by-path names; opening both at once reports the USB bus and never hangs.

    python -m unittest framework.tests.test_vdev"""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from framework.real import vdev

SERIAL = "200901010001"


def fake_tree(root: Path, by_id_both=False):
    """Two C270 (same serial) on USB bus 1, ports 1-3 and 1-8: video0/1 and video2/3 (index0 = frames, 1 = meta)."""
    (root / "dev" / "v4l" / "by-id").mkdir(parents=True)
    (root / "dev" / "v4l" / "by-path").mkdir(parents=True)
    for n, port in ((0, "3"), (1, "3"), (2, "8"), (3, "8")):
        (root / "dev" / f"video{n}").write_text("")
        usb = root / "sys" / "devices" / "pci0000:00" / "usb1" / f"1-{port}"
        intf = usb / f"1-{port}:1.0"
        intf.mkdir(parents=True, exist_ok=True)
        for k, v in (("busnum", "1"), ("devnum", port), ("serial", SERIAL), ("idVendor", "046d"),
                     ("idProduct", "0825"), ("speed", "480"), ("product", "C270 HD WEBCAM")):
            (usb / k).write_text(v + "\n")
        cls = root / "sys" / "class" / "video4linux" / f"video{n}"
        cls.mkdir(parents=True)
        (cls / "name").write_text("C270 HD WEBCAM\n")
        (cls / "index").write_text(f"{n % 2}\n")
        os.symlink(os.path.relpath(intf, cls), cls / "device")
        idx = n % 2
        bp = root / "dev" / "v4l" / "by-path"
        os.symlink(f"../../video{n}", bp / f"pci-0000:02:00.0-usb-0:{port}:1.0-video-index{idx}")
        os.symlink(f"../../video{n}", bp / f"pci-0000:02:00.0-usbv2-0:{port}:1.0-video-index{idx}")
    bi = root / "dev" / "v4l" / "by-id"                    # udev: one link name -> only the last camera
    os.symlink("../../video2", bi / f"usb-046d_C270_HD_WEBCAM_{SERIAL}-video-index0")
    os.symlink("../../video3", bi / f"usb-046d_C270_HD_WEBCAM_{SERIAL}-video-index1")


class TestNodes(unittest.TestCase):
    def test_metadata_and_stable_names(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_tree(root)
            ns = vdev.nodes(str(root), cap=None)
            cap = {os.path.basename(x["dev"]): x for x in ns}
            self.assertTrue(cap["video0"]["capture"] and cap["video2"]["capture"])
            self.assertFalse(cap["video1"]["capture"] or cap["video3"]["capture"])
            for n, port in (("video0", "3"), ("video2", "8")):
                x = cap[n]
                self.assertTrue(x["dup_serial"])
                self.assertTrue(x["stable"].endswith(f"pci-0000:02:00.0-usb-0:{port}:1.0-video-index0"), x["stable"])
                self.assertIn("포트를 바꿔 꽂으면", x["stable_why"])
                self.assertEqual(x["usb"]["bus"], "1")
            self.assertTrue(cap["video2"]["by_id"])                 # has a by-id link, still by-path (same serial)
            self.assertIs(vdev.find(str(root / "dev" / "v4l" / "by-path" /
                                        "pci-0000:02:00.0-usb-0:8:1.0-video-index0"), ns), cap["video2"])

    def test_querycap_decides(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_tree(root)
            ns = vdev.nodes(str(root), cap=lambda dev: not dev.endswith("video0"))   # QUERYCAP wins over sysfs
            cap = {os.path.basename(x["dev"]): x["capture"] for x in ns}
            self.assertFalse(cap["video0"])
            self.assertTrue(cap["video1"])

    def test_unique_serial_keeps_by_id(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_tree(root)
            (root / "sys" / "devices" / "pci0000:00" / "usb1" / "1-8" / "serial").write_text("OTHER\n")
            x = next(x for x in vdev.nodes(str(root), cap=None) if x["dev"].endswith("video2"))
            self.assertEqual(x["stable_why"], "by-id")


class Cap:
    def __init__(self, frames=True, hang=False):
        self.frames, self.hang = frames, hang

    def isOpened(self):
        return True

    def read(self):
        if self.hang:
            time.sleep(60)
        time.sleep(0.001)
        return (self.frames, None)

    def release(self):
        pass


class TestTogether(unittest.TestCase):
    def test_second_camera_starves(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_tree(root)
            ns = vdev.nodes(str(root), cap=None)
            paths = {"overview": str(root / "dev" / "video0"), "wrist": str(root / "dev" / "video2")}
            caps = {paths["overview"]: Cap(), paths["wrist"]: Cap(frames=False)}
            r = vdev.open_together(paths, 20, opener=lambda p, w, h, f: caps[p], timeout=5)
            self.assertEqual((r["overview"]["frames"], r["wrist"]["frames"]), (20, 0))
            ok, line = vdev.together_report(paths, r, 20, ns)
            self.assertFalse(ok)
            self.assertIn("USB 컨트롤러", line)
            self.assertIn("Bus 1", line)

    def test_stuck_read_times_out(self):
        paths = {"a": "/x/a", "b": "/x/b"}
        caps = {"/x/a": Cap(), "/x/b": Cap(hang=True)}
        t0 = time.time()
        r = vdev.open_together(paths, 5, opener=lambda p, w, h, f: caps[p], timeout=1.0)
        self.assertLess(time.time() - t0, 5)
        self.assertEqual(r["a"]["frames"], 5)
        self.assertIn("시간 초과", r["b"]["err"])
        with self.assertRaises(TimeoutError):
            vdev.call_timeout(time.sleep, 0.2, 5)
        self.assertEqual(vdev.call_timeout(lambda: 3, 1.0), 3)


class TestOpenFailure(unittest.TestCase):
    def test_device_still_held_is_not_bandwidth(self):
        """The individual check left a capture open: both opens fail -> '열 수 없음' + holders, no USB advice."""
        held = {"/x/a", "/x/b"}

        class Held(Cap):
            def __init__(self, p):
                super().__init__()
                self.p = p

            def isOpened(self):
                return self.p not in held

        calls = []

        def opener(p, w, h, f):
            calls.append(p)
            return Held(p)
        paths = {"overview": "/x/a", "wrist": "/x/b"}
        r = vdev.open_together(paths, 5, opener=opener, timeout=3)
        self.assertEqual(calls.count("/x/a"), 2)                     # retried once
        self.assertFalse(r["overview"]["opened"])
        ok, line = vdev.together_report(paths, r, 5, [])
        self.assertFalse(ok)
        self.assertIn(vdev.OPEN_NOTE, line)
        self.assertNotIn("USB 컨트롤러", line)
        held.clear()                                                 # released: both stream
        r = vdev.open_together(paths, 5, opener=opener, timeout=3)
        self.assertEqual(vdev.together_report(paths, r, 5, [])[0], True)

    def test_index_and_self_holder(self):
        self.assertEqual(vdev.src(0), 0)
        self.assertEqual(vdev.src("2"), 2)
        self.assertEqual(vdev.dev_path("2"), "/dev/video2")
        self.assertEqual(vdev.src("/dev/v4l/by-path/x-video-index0"), "/dev/v4l/by-path/x-video-index0")
        with tempfile.NamedTemporaryFile() as f:                    # this process holds it
            self.assertIn("이 검사 프로세스 자신", vdev.holders_text(f.name))


if __name__ == "__main__":
    unittest.main()
