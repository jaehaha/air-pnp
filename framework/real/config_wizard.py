"""Config: fill the values configs/real.yaml still needs, one item at a time (TUI '점검 › Config').

    python -m framework.real.config_wizard [--backend omx|sim|fake] [--real-config configs/real.yaml]

Items, in order (REQUIRED first, then the recommended TODO values):
  1 카메라 지정       cameras.overview / wrist: pick from /dev/v4l/by-id (a snapshot PNG of each), resolution, MJPG
  2 시리얼 포트       hardware.port: the /dev/serial/by-id path of the configured port (survives re-plugging)
  3 그리퍼 열림/닫힘   joints.gripper_open_pct / gripper_closed_pct
                     A (default): torque off, open / close the gripper by hand, Enter = read the %
                     B: gripper torque on (current limit), slow sweep to each end ('yes' first; Space = stop)
  4 잡기 전류         grasp.current_min_mA: gripper closes empty, then on a cube ('yes' first; Space = stop);
                     suggestion = halfway between the two currents
  5 overview 보정     calibration.overview size / K / dist / T_world_cam: checkerboard frames -> intrinsics ->
                     extrinsics (board flat on the table) -> projection check image (framework.real_check functions)
  6 관절 sign/offset  joints.sign / offset: torque off, move each joint by hand in its sim + direction (explained
                     in text), then the whole arm to the sim home pose
  7 HSV              env.perception: live_mask on the web (ssh -L), then its saved YAML merged into real.yaml
Commands (stdin, one line): a number = that item, Enter = the next unfinished one, d = preview (diff), w = save
(diff -> y -> configs/real.yaml.bak.<time> -> write), c = connection check, q = quit.

Safety: nothing moves unless an item asks 'yes'; only the gripper is ever driven (current limited, slow);
Ctrl-C / SIGINT (TUI Space) stops it at once (gripper goal = present, gripper torque off). Arm torque is only
switched off (item 6, after a question) and never switched on. On exit: gripper torque off, other joints untouched.

Saving edits only the lines of the keys that change (comments, order and the rest kept; checked by re-parsing).
Results (overwritten each run): outputs/config_wizard/ (log.txt, measurements.json, diff.txt, snapshots/, board/).
Backends sim / fake: an emulated arm with a hidden calibration (what the steps must find) + simulated / recorded
camera frames (a synthetic checkerboard for item 5): the whole flow without devices."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import difflib
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

from .config import DEFAULT_REAL_CONFIG, ROOT, RealConfigError, load_real_config
from .vdev import META_NOTE

OUT = ROOT / "outputs" / "config_wizard"
DEFAULT_HOME = [0.0, -1.0, 0.6, 1.2, 0.0]
BOARD, SQUARE = (9, 6), 0.025


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# ====================================================================== YAML: edit only the changed lines
def flow(v) -> str:
    """One-line YAML (flow style) for a value."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        x = float(v)
        return str(int(x)) + ".0" if x.is_integer() and abs(x) < 1e15 else repr(round(x, 6))
    if isinstance(v, str):
        if re.fullmatch(r"[A-Za-z0-9_./+\-]+", v) and yaml.safe_load(v) == v:
            return v
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(flow(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {flow(x)}" for k, x in v.items()) + "}"
    raise TypeError(f"YAML에 쓸 수 없는 값: {v!r}")


def _content(line: str) -> bool:
    t = line.strip()
    return bool(t) and not t.startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _split_comment(rest: str) -> tuple[str, str]:
    """'  value   # comment' -> ('  value', '   # comment') (a # inside quotes / brackets is not a comment)."""
    depth, q = 0, None
    for i, ch in enumerate(rest):
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "#" and depth <= 0 and (i == 0 or rest[i - 1] in " \t"):
            j = i
            while j > 0 and rest[j - 1] in " \t":
                j -= 1
            return rest[:j], rest[j:]
    return rest.rstrip(), ""


def _scope_end(lines, i) -> int:
    """End (exclusive) of the block under the key on line i: up to the next content line not indented deeper."""
    ind = _indent(lines[i])
    j, last = i + 1, i + 1
    while j < len(lines):
        if _content(lines[j]):
            if _indent(lines[j]) <= ind:
                break
            last = j + 1
        j += 1
    return last


def _find_key(lines, start, end, key, indent=None):
    pat = re.compile(r"^(\s*)" + re.escape(key) + r":(\s|$)")
    child = None
    for i in range(start, end):
        if not _content(lines[i]):
            continue
        ind = _indent(lines[i])
        if child is None:
            child = ind if indent is None else indent
        if ind == child and pat.match(lines[i]):
            return i
    return None


def _set_line(lines, i, key, value, block=False):
    """Replace the value on line i (key: value  # comment), dropping a block value below it (comment lines kept)."""
    line = lines[i]
    ind = _indent(line)
    m = re.match(r"^(\s*)" + re.escape(key) + r":(.*)$", line)
    val_part, comment = _split_comment(m.group(2))
    end = _scope_end(lines, i)
    kept = [ln for ln in lines[i + 1:end] if not _content(ln)]     # comments / blank lines inside the old block
    if block and isinstance(value, dict) and value:
        head = f"{' ' * ind}{key}:"
        body = yaml.safe_dump(json.loads(json.dumps(value)), default_flow_style=None, sort_keys=False,
                              allow_unicode=True, width=120).rstrip("\n").split("\n")
        new = [head + (comment if comment else "")] + [" " * (ind + 2) + b for b in body]
    else:
        gap = re.match(r"\s*", m.group(2)).group(0) if val_part.strip() else " "
        head = f"{' ' * ind}{key}:{gap or ' '}{flow(value)}"
        if comment:
            col = len(line) - len(comment.lstrip(" \t"))             # keep the comment column when it fits
            pad = max(1, col - len(head)) if len(m.group(1)) + len(key) + 1 + len(val_part) <= col else 1
            head += " " * pad + comment.lstrip(" \t")
        new = [head]
    lines[i:end] = new + kept


def yaml_set(text: str, path, value, block=False) -> str:
    """configs/real.yaml with the value at `path` (tuple of keys) replaced in place: only that key's line(s)
    change, comments / order / everything else stay. A key inside a one-line {flow} mapping: that mapping is
    re-written (as flow). A missing key is appended to its parent block."""
    lines = text.split("\n")
    start, end, indent = 0, len(lines), None
    for depth, key in enumerate(path):
        i = _find_key(lines, start, end, key, indent)
        if i is None:                                            # missing: add it at the end of the parent block
            ind = (indent if indent is not None else
                   (_indent(lines[start - 1]) + 2 if start > 0 else 0))
            rest = path[depth:]
            v = value
            for k in reversed(rest[1:]):
                v = {k: v}
            j = end
            while j > start and not _content(lines[j - 1]):
                j -= 1
            lines.insert(j, f"{' ' * ind}{rest[0]}: {flow(v)}" if not (block and isinstance(v, dict)) else
                         f"{' ' * ind}{rest[0]}: {{}}")
            if block and isinstance(v, dict):
                _set_line(lines, j, rest[0], v, block=True)
            return "\n".join(lines)
        if depth == len(path) - 1:
            _set_line(lines, i, key, value, block)
            return "\n".join(lines)
        val, _ = _split_comment(lines[i].split(":", 1)[1])
        if val.strip():                                          # a flow mapping: update it as a whole
            cur = yaml.safe_load(val) or {}
            sub = cur
            for k in path[depth + 1:-1]:
                sub = sub.setdefault(k, {})
            sub[path[-1]] = value
            _set_line(lines, i, key, cur)
            return "\n".join(lines)
        start, end, indent = i + 1, _scope_end(lines, i), None
    return "\n".join(lines)


def _deep_set(d, path, value):
    for k in path[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[path[-1]] = value


def apply_updates(text: str, updates: dict) -> str:
    """All updates {path tuple: value} -> new text; checked: the result parses to the old data + exactly these
    values (anything else changed = ValueError, nothing written)."""
    new = text
    want = copy.deepcopy(yaml.safe_load(text) or {})
    for path, v in updates.items():
        block = path == ("env", "perception")
        new = yaml_set(new, path, v, block=block)
        _deep_set(want, path, yaml.safe_load(flow(v)) if not block else json.loads(json.dumps(v)))
    got = yaml.safe_load(new) or {}
    if got != want:
        raise ValueError("YAML 줄 교체 검사 실패 (다른 값이 바뀜): 저장하지 않아요")
    return new


# ====================================================================== motor units (LeRobot omx_follower)
def lerobot_norm(raw: float, cal: dict, mode: str, res: int = 4096) -> float:
    """LeRobot MotorsBus._normalize for one value. cal = {homing_offset, range_min, range_max, drive_mode};
    raw = Present_Position as the motor reports it WITH this calibration's homing offset."""
    lo, hi = cal["range_min"], cal["range_max"]
    if mode == "deg":
        return (raw - (lo + hi) / 2) * 360 / (res - 1)
    v = (min(hi, max(lo, raw)) - lo) / (hi - lo) * 100
    return 100 - v if cal.get("drive_mode") else v


def lerobot_unnorm(pct: float, cal: dict) -> float:
    lo, hi = cal["range_min"], cal["range_max"]
    v = 100 - pct if cal.get("drive_mode") else pct
    return lo + v / 100 * (hi - lo)


FACTORY = {"homing_offset": 0, "range_min": 0, "range_max": 4095, "drive_mode": 0}


# ====================================================================== devices
class Stop(Exception):
    pass


class Dev:
    """What the steps need from the robot (LeRobot units: arm deg, gripper 0..100 %, current mA)."""
    name = "base"
    emulated = False

    def describe(self) -> list[str]:
        return []

    def read(self) -> dict:                                         # {"deg": (5,), "pct": float, "mA": float}
        raise NotImplementedError

    def arm_torque(self) -> list[bool]:
        return [False] * 5

    def arm_torque_off(self):
        ...

    def grip_torque(self) -> bool:
        return False

    def grip_start(self, limit_mA: float):
        """Gripper torque on (current-limited), goal = present."""

    def grip_goal(self, pct: float):
        ...

    def grip_raw(self) -> float:                                   # motor ticks (direction / stall)
        return self.read()["pct"]

    def grip_goal_raw(self, raw: float):
        ...

    def grip_release(self):
        """Gripper goal = present, torque off, current limit restored."""

    def hand(self, what: str, **kw):
        """Emulated backends: what the person does by hand (real arm: nothing)."""

    def cameras(self) -> list[dict]:
        """vdev.nodes() style: every video node (capture or metadata) with its stable path."""
        return []

    def together(self, cams: dict, n: int, w: int, h: int, fourcc: str) -> dict:
        """vdev.open_together: every camera open at once, n frames each."""
        return {k: {"frames": n, "fps": 30.0, "err": None} for k in cams}

    def snapshot(self, path: str, w: int, h: int, fourcc: str) -> tuple[np.ndarray, dict]:
        raise NotImplementedError

    def serial_ports(self) -> list[tuple[str, str]]:
        return []

    def close(self):
        ...


class OmxDev(Dev):
    """The real OMX over the LeRobot bus. Raw register access only (no LeRobot calibrate / configure): readings in
    the units the real run will see (its calibration: the file when it matches the motors, else the factory values
    it writes on its first connect when allow_factory_calibration)."""
    name = "omx"

    def __init__(self, rc):
        from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig
        self.rc = rc
        self.robot = OmxFollower(OmxFollowerConfig(port=rc.port, id=rc.robot_id, use_degrees=True,
                                                   disable_torque_on_disconnect=False))
        self.bus = self.robot.bus
        self.bus.connect()                                        # handshake: every motor answers, right model
        motor_cal = self.bus.read_calibration()
        file_cal = self.robot.calibration
        self.motor_home = {m: c.homing_offset for m, c in motor_cal.items()}
        if file_cal and file_cal == motor_cal:
            self.cal = {m: vars(c) for m, c in file_cal.items()}
            self.cal_src = f"LeRobot 파일 = 모터 ({rel(self.robot.calibration_fpath)})"
        elif rc.allow_factory_calibration:
            self.cal = {m: dict(FACTORY) for m in motor_cal}
            self.cal_src = ("공장 기본값 (파일이 없거나 모터와 달라서: 실물 실행이 처음 연결할 때 이 값을 모터에 써요 · "
                            "allow_factory_calibration: true). 이 기준으로 읽어요")
        else:
            self.cal = {m: vars(c) for m, c in motor_cal.items()}
            self.cal_src = "모터 값 (파일과 달라요: allow_factory_calibration: false 라 실물 실행은 시작을 거부해요)"
        self.g_cur0 = None                                       # Goal_Current before we changed it
        self.g_mode0 = None

    def describe(self):
        return [f"포트 {self.rc.port} · 모터 {len(self.bus.motors)}개 응답", f"관절 값 기준: {self.cal_src}"]

    def _raw(self, reg, motors=None):
        return self.bus.sync_read(reg, motors, normalize=False)

    def _eff(self, m, raw):                                      # raw with the calibration we read with
        return raw - self.motor_home[m] + self.cal[m]["homing_offset"]

    def read(self):
        pos = self._raw("Present_Position")
        cur = self._raw("Present_Current", ["gripper"])["gripper"]
        deg = [lerobot_norm(self._eff(n, pos[n]), self.cal[n], "deg") for n in self.rc.joint_names]
        return {"deg": np.array(deg), "pct": lerobot_norm(self._eff("gripper", pos["gripper"]), self.cal["gripper"], "pct"),
                "mA": abs(float(cur)) * self.rc.current_unit_mA}

    def arm_torque(self):
        t = self._raw("Torque_Enable")
        return [bool(t[n]) for n in self.rc.joint_names]

    def arm_torque_off(self):
        for n in self.rc.joint_names:
            self.bus.write("Torque_Enable", n, 0)

    def grip_torque(self):
        return bool(self.bus.read("Torque_Enable", "gripper", normalize=False))

    def grip_start(self, limit_mA):
        b = self.bus
        b.write("Torque_Enable", "gripper", 0)
        if self.g_cur0 is None:
            self.g_cur0 = int(b.read("Goal_Current", "gripper", normalize=False))
            self.g_mode0 = int(b.read("Operating_Mode", "gripper", normalize=False))
        if self.g_mode0 != 5:                                    # current-based position (= the real run's mode)
            b.write("Operating_Mode", "gripper", 5)
        b.write("Goal_Current", "gripper", int(round(limit_mA / self.rc.current_unit_mA)))
        b.write("Goal_Position", "gripper", int(b.read("Present_Position", "gripper", normalize=False)), normalize=False)
        b.write("Torque_Enable", "gripper", 1)

    def grip_raw(self):
        return float(self.bus.read("Present_Position", "gripper", normalize=False))

    def grip_goal_raw(self, raw):
        self.bus.write("Goal_Position", "gripper", int(round(raw)), normalize=False)

    def grip_goal(self, pct):
        raw = lerobot_unnorm(pct, self.cal["gripper"]) + self.motor_home["gripper"] - self.cal["gripper"]["homing_offset"]
        self.grip_goal_raw(raw)

    def grip_release(self):
        b = self.bus
        try:
            b.write("Goal_Position", "gripper", int(b.read("Present_Position", "gripper", normalize=False)),
                    normalize=False)
        finally:
            b.write("Torque_Enable", "gripper", 0)
            if self.g_cur0 is not None:
                b.write("Goal_Current", "gripper", self.g_cur0)
                self.g_cur0 = None

    def cameras(self):
        from . import vdev
        return vdev.nodes()

    def together(self, cams, n, w, h, fourcc):
        import gc
        from . import vdev
        gc.collect()                                             # the snapshots' captures are released
        time.sleep(0.5)
        return vdev.open_together(cams, n, w, h, fourcc, timeout=10.0)

    def snapshot(self, path, w, h, fourcc):
        from . import vdev
        return vdev.call_timeout(_cv2_snapshot, 8.0, path, w, h, fourcc)

    def serial_ports(self):
        return [(p, os.path.realpath(p)) for p in sorted(glob.glob("/dev/serial/by-id/*"))]

    def close(self):
        try:
            if self.grip_torque() or self.g_cur0 is not None:
                self.grip_release()
        except Exception as e:                                   # noqa: BLE001
            print(f"[config] 그리퍼 토크 끄기 실패: {e}", flush=True)
        try:
            self.bus.disconnect(disable_torque=False)            # the arm's torque: as it is
        except Exception:                                        # noqa: BLE001
            pass


def _cv2_snapshot(path, w, h, fourcc):
    import cv2
    from .vdev import src
    path = src(path)
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2) if isinstance(path, int) or path.startswith("/dev/") else cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"열지 못했어요: {path} (다른 프로그램이 쓰는 중이거나 권한 없음)")
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        frame, t0, n = None, None, 0
        for k in range(20):                                       # warm-up (exposure) + fps over the last frames
            ok, f = cap.read()
            if ok:
                frame = f
                if k == 5:
                    t0 = time.perf_counter()
                elif k > 5:
                    n += 1
        if frame is None:
            raise RuntimeError(f"프레임이 안 와요: {path}")
        fps = n / (time.perf_counter() - t0) if t0 and n else 0.0
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        info = {"w": frame.shape[1], "h": frame.shape[0], "fps": round(fps, 1),
                "fourcc": "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00")}
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), info
    finally:
        cap.release()


class EmuDev(Dev):
    """sim / fake: an emulated OMX whose readings come from a HIDDEN calibration (what items 3, 4 and 6 must
    find: sign, offset, gripper %, cube current) + camera frames (sim render / recorded) with a synthetic
    checkerboard when the 'person' holds one. hand() = what the person does by hand."""
    emulated = True

    def __init__(self, name, rc, frames, K, T, home):
        self.name, self.rc = name, rc
        self.true_sign = np.array([1, -1, 1, -1, 1], float)
        self.true_off = np.array([0.05, -0.10, 0.08, 0.0, -0.03])
        self.true_open, self.true_closed = 82.0, 18.0          # gripper % at sim open (1.0) / closed (0.0)
        self.home = np.asarray(home, float)
        self.q = self.home + np.array([0.3, 0.2, -0.2, 0.1, 0.4])   # wherever the arm was left
        self.g = 0.6                                            # sim gripper joint (1 open .. 0 closed)
        self.torque_arm, self.torque_grip, self.goal = [True] * 5, False, None
        self.limit = 0.0
        self.cube = False
        self.frames, self.K, self.T = frames, K, T
        self.board = None
        self.together_ok = True                                 # tests: False = the second camera gets 0 frames

    def describe(self):
        return [f"{self.name}: 에뮬레이션 (숨은 보정값: sign {self.true_sign.astype(int).tolist()}, offset "
                f"{self.true_off.tolist()}, 그리퍼 열림 {self.true_open:g}% / 닫힘 {self.true_closed:g}%)"]

    def _pct(self, g):
        return self.true_closed + g * (self.true_open - self.true_closed)

    def _g(self, pct):
        return (pct - self.true_closed) / (self.true_open - self.true_closed)

    def _cube_g(self):
        return 0.45                                             # fingers stop on a 2.5 cm cube

    def _tick(self):
        """Gripper torque on: follow the goal (rate limited), stopped by the ends / the cube; current."""
        if not self.torque_grip or self.goal is None:
            return 0.0
        lo = self._cube_g() if self.cube else 0.0
        tgt = float(np.clip(self._g(self.goal), lo, 1.0))
        self.g += float(np.clip(tgt - self.g, -0.02, 0.02))
        lead = abs(self._g(self.goal) - self.g)
        return float(min(self.limit, 15 + 2500 * lead))           # stalled far from the goal -> the limit

    def read(self):
        mA = self._tick()
        deg = np.rad2deg((self.q - self.true_off) / self.true_sign)
        return {"deg": deg, "pct": self._pct(self.g), "mA": mA}

    def arm_torque(self):
        return list(self.torque_arm)

    def arm_torque_off(self):
        self.torque_arm = [False] * 5

    def grip_torque(self):
        return self.torque_grip

    def grip_start(self, limit_mA):
        self.torque_grip, self.goal, self.limit = True, self._pct(self.g), float(limit_mA)

    def grip_raw(self):
        self._tick()
        return self._pct(self.g) * 10.0

    def grip_goal_raw(self, raw):
        self.goal = raw / 10.0

    def grip_goal(self, pct):
        self.goal = float(pct)

    def grip_release(self):
        self.torque_grip, self.goal = False, None

    def hand(self, what, **kw):
        if what == "joint+":
            if not self.torque_arm[kw["i"]]:
                self.q[kw["i"]] += 0.35
        elif what == "home":
            if not any(self.torque_arm):
                self.q = self.home + np.random.default_rng(1).normal(0, 0.01, 5)   # by eye: ~0.6 deg off
        elif what in ("grip_open", "grip_close") and not self.torque_grip:
            self.g = 1.0 if what == "grip_open" else 0.0
        elif what == "cube":
            self.cube = bool(kw["on"])
        elif what == "board":
            self.board = kw["pose"]

    def place_flat(self, origin, yaw_deg, board, square):
        """The 'person' lays the board flat so that OpenCV's corner 0 is at `origin` and corner 0 -> 1 points at
        yaw_deg (as the extrinsics step asks): render once, see which board corner OpenCV calls 0 / 1, re-place."""
        import cv2
        from ..real_check import _board_points, _find
        R, p = _rot(0, 0, np.deg2rad(yaw_deg)), np.array([origin[0], origin[1], 0.0])
        for _ in range(2):
            self.board = (R, p)
            img = render_board(self.frames["overview"], self.K, self.T, board, square, R, p)
            ok, c = _find(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), board)
            if not ok:
                return
            w = _board_points(board, square) @ R.T + p
            pc = w @ self.T[:3, :3].T + self.T[:3, 3]
            uv = pc @ np.asarray(self.K).T
            uv = uv[:, :2] / uv[:, 2:]
            c = c.reshape(-1, 2)
            i0, i1 = (int(np.argmin(np.linalg.norm(uv - c[k], axis=1))) for k in (0, 1))
            d = w[i1] - w[i0]
            rot = np.deg2rad(yaw_deg) - np.arctan2(d[1], d[0])
            Rz = _rot(0, 0, rot)
            R = Rz @ R
            p = np.array([origin[0], origin[1], 0.0]) + Rz @ (p - w[i0])

    def cameras(self):
        return [{"dev": f"{self.name}:{c}", "name": "에뮬레이션", "capture": True, "why_meta": "", "usb": {},
                 "stable": f"{self.name}:{c}", "stable_why": "에뮬레이션", "dup_serial": False}
                for c in ("overview", "wrist")] + [
                {"dev": f"{self.name}:meta", "name": "에뮬레이션", "capture": False, "why_meta": "video-index1 (UVC 메타데이터)",
                 "usb": {}, "stable": f"{self.name}:meta", "stable_why": "", "dup_serial": False}]

    def together(self, cams, n, w, h, fourcc):
        return {k: {"frames": n if (self.together_ok or k == next(iter(cams))) else 0, "fps": 30.0, "err": None}
                for k in cams}

    def snapshot(self, path, w, h, fourcc):
        cam = path.split(":", 1)[1] if ":" in path else path
        if cam not in self.frames:
            raise RuntimeError(f"카메라 없음: {path}")
        rgb = np.asarray(self.frames[cam]).copy()
        if cam == "overview" and self.board is not None and self.K is not None:
            rgb = render_board(rgb, self.K, self.T, BOARD, SQUARE, *self.board)
        return rgb, {"w": rgb.shape[1], "h": rgb.shape[0], "fps": 30.0, "fourcc": fourcc or "-"}


def render_board(rgb, K, T_world_cam, board, square, R_wb, p_wb):
    """Draw a checkerboard (inner corners `board`, OpenCV corner 0 at the board origin) at world pose (R_wb, p_wb)
    into the image through K / T (tests: the emulated camera)."""
    import cv2
    nx, ny = board
    img = rgb.copy()

    def proj(pts_b):
        pw = (np.asarray(pts_b, float) @ np.asarray(R_wb).T) + p_wb
        pc = pw @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
        uv = pc @ np.asarray(K).T
        return (uv[:, :2] / uv[:, 2:3]).astype(np.float32)

    m = 1.0
    quad = proj([[(-1 - m) * square, (-1 - m) * square, 0], [(nx + m) * square, (-1 - m) * square, 0],
                 [(nx + m) * square, (ny + m) * square, 0], [(-1 - m) * square, (ny + m) * square, 0]])
    cv2.fillConvexPoly(img, np.round(quad * 16).astype(np.int32), (245, 245, 245), cv2.LINE_AA, 4)
    for i in range(-1, nx):
        for j in range(-1, ny):
            if (i + j) % 2:
                continue
            q = proj([[i * square, j * square, 0], [(i + 1) * square, j * square, 0],
                      [(i + 1) * square, (j + 1) * square, 0], [i * square, (j + 1) * square, 0]])
            cv2.fillConvexPoly(img, np.round(q * 16).astype(np.int32), (15, 15, 15), cv2.LINE_AA, 4)
    return img


def _rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def make_dev(a, rc):
    if a.backend == "omx":
        return OmxDev(rc)
    from .config import env_config
    if a.backend == "sim":
        from sim import PickPlaceEnv
        cfg = env_config(rc)
        env = PickPlaceEnv(cfg)
        env.reset(seed=a.seed)
        w, h = cfg.render.width, cfg.render.height
        frames = {"overview": env.render("overview"), "wrist": env.render("wrist")}
        K, T = env.camera_intrinsics("overview", w, h), env.camera_extrinsics("overview")
        home = env.home_q
    else:
        d = np.load(a.fake_frames)
        frames = {"overview": d["overview"], "wrist": d["wrist"]}
        K, T = d["K_overview"], d["T_overview"]
        from sim.robots import get_robot
        cfg = env_config(rc)
        home = cfg.robot.home_q if cfg.robot.home_q is not None else get_robot(cfg.robot.name).home_q
    return EmuDev(a.backend, rc, frames, K, T, home)


# ====================================================================== the wizard
class Tee:
    """stdout -> also log.txt (without the TUI's '[stats]' lines)."""

    def __init__(self, real, path: Path):
        self.real, self.f = real, open(path, "a", encoding="utf-8")

    def write(self, s):
        self.real.write(s)
        if not s.startswith("[stats] "):
            self.f.write(s)
        return len(s)

    def flush(self):
        self.real.flush()
        self.f.flush()

    def isatty(self):
        return False


class Quit(Exception):
    pass


class Back(Exception):
    """'s' inside an item: skip (back to the list)."""


DIRS = {0: ("앞", "뒤"), 1: ("왼쪽", "오른쪽"), 2: ("위", "아래")}


def _dir_text(v, unit="cm", scale=100.0, min_frac=0.3) -> str:
    """World vector -> '앞 3.1 cm, 위 1.2 cm' (x = robot front, y = robot left, z = up)."""
    v = np.asarray(v, float)
    big = np.abs(v).max()
    parts = []
    for k in np.argsort(-np.abs(v)):
        if abs(v[k]) >= min_frac * big and abs(v[k]) * scale >= 0.2:
            parts.append(f"{DIRS[k][0 if v[k] > 0 else 1]} {abs(v[k]) * scale:.1f} {unit}")
    return ", ".join(parts) or "거의 안 움직임"


def _axis_text(a) -> str:
    a = np.asarray(a, float)
    k = int(np.argmax(np.abs(a)))
    side = DIRS[k][0 if a[k] > 0 else 1]
    where = {"위": "위에서 내려다볼 때", "아래": "아래에서 올려다볼 때", "앞": "로봇 앞에서 로봇 쪽을 볼 때",
             "뒤": "로봇 뒤에서 볼 때", "왼쪽": "로봇의 왼쪽 옆에서 볼 때", "오른쪽": "로봇의 오른쪽 옆에서 볼 때"}[side]
    return f"{where} 반시계 방향"


class Wizard:
    STATUS = {"empty": "비어 있음", "set": "설정됨", "todo": "기본값(TODO)", "measured": "이번에 측정함", "saved": "저장함",
              "skipped": "건너뜀", "fail": "실패"}

    def __init__(self, a):
        self.a = a
        self.path = Path(a.real_config) if a.real_config else DEFAULT_REAL_CONFIG
        self.text = self.path.read_text()
        self.out = Path(a.out)
        if self.out.exists():                                   # overwritten each run: only our own folder
            if any(self.out.iterdir()) and not (self.out.name == "config_wizard" or (self.out / "log.txt").exists()):
                raise SystemExit(f"--out {self.out}: 비어 있지 않은 다른 폴더예요 (지우지 않아요)")
            shutil.rmtree(self.out)
        (self.out / "snapshots").mkdir(parents=True)
        self.updates: dict[tuple, object] = {}
        self.meas: dict = {"started": dt.datetime.now().isoformat(timespec="seconds"), "backend": a.backend,
                           "config": rel(self.path), "items": {}}
        self.skipped, self.failed, self.saved_keys = set(), set(), set()
        self.cur, self.step, self.dev, self.dev_err = None, "", None, None
        self.lm = None                                          # live_mask process
        self.items = [
            ("cameras", "카메라 지정", True, [("cameras", "overview", "index_or_path"), ("cameras", "wrist", "index_or_path")],
             self.it_cameras),
            ("port", "시리얼 포트", True, [("hardware", "port")], self.it_port),
            ("gripper", "그리퍼 열림/닫힘 %", True, [("joints", "gripper_open_pct"), ("joints", "gripper_closed_pct")],
             self.it_gripper),
            ("current", "잡기 전류 (mA)", True, [("grasp", "current_min_mA")], self.it_current),
            ("overview", "overview 보정 K·T", True, [("calibration", "overview", "K"),
                                                    ("calibration", "overview", "T_world_cam")], self.it_overview),
            ("joints", "관절 sign/offset", False, [("joints", "sign"), ("joints", "offset")], self.it_joints),
            ("hsv", "HSV (인식 색)", False, [("env", "perception")], self.it_hsv),
        ]

    # ------------------------------------------------------------------ config state
    def data(self) -> dict:
        d = copy.deepcopy(yaml.safe_load(self.text) or {})
        for p, v in self.updates.items():
            _deep_set(d, p, json.loads(json.dumps(v)))
        return d

    def get(self, path, d=None):
        d = self.data() if d is None else d
        for k in path:
            if not isinstance(d, dict) or k not in d:
                return None
            d = d[k]
        return d

    def rc_now(self):
        """RealConfig of the file + the values measured so far (a temp copy: outputs/config_wizard/real.pending.yaml)."""
        p = self.out / "real.pending.yaml"
        p.write_text(apply_updates(self.text, self.updates) if self.updates else self.text)
        return load_real_config(p)

    def item_state(self, it) -> tuple[str, str]:
        key, _, req, paths, _ = it
        if key in self.failed and not any(p[:2] == q[:2] for p in self.updates for q in paths):
            return "fail", ""
        if any(tuple(p) in self.updates or tuple(p[:2]) in self.updates for p in paths):
            return "measured", self.value_text(it)
        if key in self.saved_keys:
            return "saved", self.value_text(it)
        if key in self.skipped:
            return "skipped", self.value_text(it)
        vals = [self.get(p) for p in paths]
        if any(v is None or v == {} for v in vals):
            return "empty", self.value_text(it)
        if key in ("joints", "cameras") and self.TODO_DEFAULT.get(key) == vals:
            return "todo", self.value_text(it)
        return "set", self.value_text(it)

    TODO_DEFAULT = {"joints": [[1, 1, 1, 1, 1], [0.0, 0.0, 0.0, 0.0, 0.0]], "cameras": [0, 2]}

    def value_text(self, it) -> str:
        key = it[0]
        g = self.get
        if key == "cameras":
            return " / ".join(f"{os.path.basename(str(g(('cameras', c, 'index_or_path'))))}" for c in ("overview", "wrist"))
        if key == "port":
            return str(g(("hardware", "port")))
        if key == "gripper":
            return f"열림 {g(('joints', 'gripper_open_pct'))} / 닫힘 {g(('joints', 'gripper_closed_pct'))}"
        if key == "current":
            return str(g(("grasp", "current_min_mA")))
        if key == "overview":
            K, T = g(("calibration", "overview", "K")), g(("calibration", "overview", "T_world_cam"))
            return f"K {'있음' if K else 'null'} · T {'있음' if T else 'null'}"
        if key == "joints":
            return f"sign {g(('joints', 'sign'))} offset {g(('joints', 'offset'))}"
        if key == "hsv":
            p = g(("env", "perception")) or {}
            return ", ".join(p) if p else "{} (시뮬 기본값)"
        return ""

    def stats(self):
        rows = []
        for n, it in enumerate(self.items, 1):
            st, val = self.item_state(it)
            rows.append({"n": n, "title": it[1], "req": it[2], "status": st, "label": self.STATUS[st], "value": val})
        print("[stats] " + json.dumps({"type": "config", "items": rows, "cur": self.cur, "step": self.step,
                                       "pending": len(self.updates), "dir": rel(self.out), "backend": self.a.backend,
                                       "file": rel(self.path)}, ensure_ascii=False), flush=True)

    # ------------------------------------------------------------------ input
    def ask(self, prompt: str, default: str = "") -> str:
        """One line from stdin ('' = Enter). 's' = skip the item, EOF = quit."""
        self.step = prompt.strip()
        self.stats()
        print(prompt, end="", flush=True)
        line = sys.stdin.readline()
        if not line:
            raise Quit()
        t = line.strip()
        if self.a.echo:                                       # (the TUI logs the prompt + answer itself)
            print(f"  ← {t}" if t else "  ← (Enter)", flush=True)
        if t.lower() in ("s", "skip") and self.cur is not None:
            raise Back()
        return t or default

    def yes_no(self, prompt: str) -> bool:
        return self.ask(f"{prompt} [y/N] ").lower() in ("y", "yes", "예", "ㅛ")

    def typed_yes(self, what: str) -> bool:
        print(f"[config] ⚠ {what}", flush=True)
        return self.ask("움직이려면 정확히 yes 를 입력하세요 (그 외 = 취소)> ") == "yes"

    def enter(self, prompt: str):
        self.ask(prompt + "  (Enter = 다음, s = 이 항목 건너뛰기)> ")

    def need_dev(self) -> Dev:
        if self.dev is None:
            if self.dev_err:
                raise RuntimeError(f"로봇 연결 실패: {self.dev_err}")
            rc = self.rc_now()
            print(f"[config] 로봇 연결 중 ({self.a.backend}, 포트 {rc.port}; 토크는 건드리지 않아요)…", flush=True)
            try:
                self.dev = make_dev(self.a, rc)
            except Exception as e:                               # noqa: BLE001
                self.dev_err = f"{type(e).__name__}: {e}"
                raise RuntimeError(f"로봇 연결 실패: {self.dev_err} (연결 확인 3·4단계 참고)") from e
            for line in self.dev.describe():
                print(f"[config] {line}", flush=True)
        return self.dev

    def note(self, key, **kw):
        self.meas["items"].setdefault(key, {}).update(json.loads(json.dumps(kw, default=lambda o: np.asarray(o).tolist())))
        (self.out / "measurements.json").write_text(json.dumps(self.meas, ensure_ascii=False, indent=1))

    def save_img(self, name, rgb, what="") -> str:
        import cv2
        p = self.out / name
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
        print(f"[config] 이미지: {rel(p)}" + (f"  ({what})" if what else ""), flush=True)
        return rel(p)

    def propose(self, upd: dict):
        """Measured values: shown, kept for 'w' (save)."""
        for p, v in upd.items():
            old = self.get(p, yaml.safe_load(self.text) or {})
            print(f"[config]   {'.'.join(p)}: {flow(old) if not isinstance(old, dict) or len(flow(old)) < 60 else '{…}'}"
                  f" → {flow(v) if len(flow(v)) < 200 else flow(v)[:200] + '…'}", flush=True)
            self.updates[tuple(p)] = v
        print("[config] 저장 전이에요: w = 미리보기 후 configs/real.yaml에 쓰기", flush=True)

    # ------------------------------------------------------------------ main loop
    def table(self):
        print("\n[config] ── 채울 값 (" + rel(self.path) + ") ──", flush=True)
        for n, it in enumerate(self.items, 1):
            st, val = self.item_state(it)
            print(f"  {n}. {'필수' if it[2] else '권장'} {it[1]:<16} {self.STATUS[st]:<10} {val}", flush=True)
        print(f"  저장 안 한 값 {len(self.updates)}개", flush=True)

    def next_item(self) -> int | None:
        start = 0 if self.cur is None else self.cur
        order = list(range(start, len(self.items))) + list(range(0, start))
        for i in order:
            if self.item_state(self.items[i])[0] in ("empty", "todo", "fail") and self.items[i][0] not in self.skipped:
                return i
        return None

    def run(self) -> int:
        print(f"[config] Config: configs/real.yaml 채우기 · backend {self.a.backend} · 결과 {rel(self.out)} "
              f"(실행마다 덮어씀)", flush=True)
        print("[config] 기본은 토크 끔이에요. 움직이는 단계(그리퍼)는 yes를 물어보고, Space(SIGINT) = 즉시 정지.", flush=True)
        log_cmds = "번호 = 그 항목 · Enter = 다음 빈 항목 · d = 미리보기 · w = 저장 · c = 연결 확인 · q = 끝"
        while True:
            self.cur, self.step = None, ""
            self.table()
            try:
                cmd = self.ask(f"[config] {log_cmds}> ").lower()
            except KeyboardInterrupt:
                if self.updates:
                    print(f"\n[config] 저장 안 한 값 {len(self.updates)}개가 있어요: 저장 = w, 버리고 끝 = q", flush=True)
                    continue
                print("\n[config] 끝", flush=True)
                return 0
            except Quit:
                return 0
            if cmd in ("q", "quit", "exit"):
                if self.updates:
                    try:
                        a = self.ask(f"[config] 저장 안 한 값 {len(self.updates)}개: w = 저장하고 끝, q = 버리고 끝, "
                                     f"Enter = 돌아가기> ").lower()
                    except (KeyboardInterrupt, Quit):
                        return 0
                    if a == "w":
                        self.save()
                        return 0
                    if a != "q":
                        continue
                return 0
            if cmd == "d":
                self.preview()
                continue
            if cmd == "w":
                self.save()
                continue
            if cmd == "c":
                self.conncheck()
                continue
            if cmd == "":
                i = self.next_item()
                if i is None:
                    print("[config] 빈 항목이 없어요. w = 저장, 번호 = 다시 측정", flush=True)
                    continue
            elif cmd.isdigit() and 1 <= int(cmd) <= len(self.items):
                i = int(cmd) - 1
            else:
                print(f"[config] 모르는 명령: {cmd!r}", flush=True)
                continue
            self.do_item(i)

    def do_item(self, i):
        key, title, req, _, fn = self.items[i]
        self.cur = i
        print(f"\n[config] ▶ {i + 1}. {title} ({'필수' if req else '권장'})", flush=True)
        try:
            fn()
            self.skipped.discard(key)
            self.failed.discard(key)
        except Back:
            self.skipped.add(key)
            print(f"[config] {title}: 건너뜀", flush=True)
        except KeyboardInterrupt:
            print(f"\n[config] ■ {title}: 중단 (SIGINT)", flush=True)
            self.safe_stop()
        except Quit:
            raise
        except Exception as e:                                   # noqa: BLE001
            self.failed.add(key)
            print(f"[config] ✗ {title}: {type(e).__name__}: {e}", flush=True)
            (self.out / f"error_{key}.txt").write_text(traceback.format_exc())
        finally:
            self.stop_live_mask()
            self.safe_stop()
            self.stats()

    def safe_stop(self):
        if self.dev is not None:
            try:
                if self.dev.grip_torque():
                    self.dev.grip_release()
                    print("[config] 그리퍼: 지금 위치에서 멈추고 토크 끔", flush=True)
            except Exception as e:                               # noqa: BLE001
                print(f"[config] 그리퍼 정지 실패: {e}", flush=True)

    # ------------------------------------------------------------------ save
    def preview(self) -> str:
        if not self.updates:
            print("[config] 바뀐 값이 없어요", flush=True)
            return ""
        new = apply_updates(self.text, self.updates)
        diff = "".join(difflib.unified_diff(self.text.splitlines(True), new.splitlines(True),
                                            rel(self.path), rel(self.path) + " (새)", n=0))
        (self.out / "diff.txt").write_text(diff)
        print("[config] ── 미리보기 (diff) ──", flush=True)
        for line in diff.splitlines():
            print("  " + (line if len(line) < 220 else line[:220] + "…"), flush=True)
        print(f"[config] 전체 diff: {rel(self.out / 'diff.txt')}", flush=True)
        return new

    def save(self):
        new = self.preview()
        if not new:
            return
        try:
            ok = self.yes_no(f"[config] 위 내용으로 {rel(self.path)} 를 고칠까요? (먼저 .bak 백업)")
        except KeyboardInterrupt:
            ok = False
        if not ok:
            print("[config] 저장 안 함", flush=True)
            return
        if self.path.read_text() != self.text:
            print("[config] ✗ 그 사이 파일이 바뀌었어요 (다른 프로그램 / TUI P 저장): 저장하지 않아요. Config를 다시 "
                  "시작하세요 (측정값: measurements.json)", flush=True)
            return
        bak = self.path.with_name(self.path.name + ".bak." + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(self.path, bak)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(new)
        os.replace(tmp, self.path)
        print(f"[config] ✓ 저장: {rel(self.path)} (백업 {rel(bak)})", flush=True)
        for it in self.items:
            if any(tuple(p) in self.updates or tuple(p[:2]) in self.updates for p in it[3]):
                self.saved_keys.add(it[0])
        self.text, self.updates = new, {}
        self.note("_saved", file=rel(self.path), backup=rel(bak), at=dt.datetime.now().isoformat(timespec="seconds"))
        try:
            load_real_config(self.path).validate("omx")
            print("[config] ✓ 실물(omx) 필수 값이 모두 있어요", flush=True)
        except RealConfigError as e:
            print(f"[config] 아직 비어 있는 필수 값: {e}", flush=True)
        self.stats()
        if self.yes_no("[config] 연결 확인을 다시 실행할까요?"):
            self.conncheck()

    def conncheck(self):
        if self.dev is not None:                                 # the serial port: one process at a time
            self.dev.close()
            self.dev = None
        cmd = [sys.executable, "-m", "framework.real.conncheck", "--no-policy-load", "--real-config", str(self.path)]
        if self.a.conncheck_out:
            cmd += ["--out-root", self.a.conncheck_out]
        print(f"[config] 연결 확인 실행 (체크포인트 로드는 생략): {' '.join(cmd[1:])}", flush=True)
        try:
            subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL)
        except KeyboardInterrupt:
            print("[config] 연결 확인 중단", flush=True)

    # ================================================================== items
    def it_cameras(self):
        from . import vdev
        dev = self.need_dev()
        ns = dev.cameras()
        cams = [x for x in ns if x["capture"]]
        meta = [x for x in ns if not x["capture"]]
        if not cams:
            raise RuntimeError("영상 카메라가 없어요 (/dev/video*): USB 연결 / docker /dev 마운트 확인")
        print("[config] 카메라마다 스냅샷을 찍어요 (640x480 MJPG). 이미지를 열어 어느 카메라인지 보세요:", flush=True)
        shots = []
        for k, x in enumerate(cams, 1):
            head = f"  {k}) {vdev.describe(x) if not dev.emulated else x['dev']}\n       저장할 이름: {x['stable']}  ({x['stable_why']})"
            try:
                rgb, inf = dev.snapshot(x["stable"], 640, 480, "MJPG")
                img = self.save_img(f"snapshots/cam{k}.png", rgb)
                shots.append((x["stable"], img))
                print(f"{head}\n       {inf['w']}x{inf['h']} {inf['fourcc']} {inf['fps']} fps", flush=True)
            except Exception as e:                               # noqa: BLE001
                shots.append((x["stable"], None))
                print(f"{head}\n       ✗ {e}", flush=True)
        for x in meta:                                           # not errors: listed once, no number
            print(f"     · {x['dev']}: ({META_NOTE}: {x['why_meta']})", flush=True)
        self.note("cameras", found=[{"path": p, "snapshot": s} for p, s in shots],
                  nodes=[{k: v for k, v in x.items()} for x in ns])
        upd = {}
        for name in ("overview", "wrist"):
            cur = self.get(("cameras", name)) or {}
            t = self.ask(f"[config] {name} 카메라 번호 (Enter = 지금 값 {cur.get('index_or_path')} 유지)> ")
            if not t:
                continue
            if not t.isdigit() or not 1 <= int(t) <= len(cams):
                print(f"[config] 번호가 아니에요: {t!r} → 유지", flush=True)
                continue
            x = cams[int(t) - 1]
            path = x["stable"]
            if x["stable_why"].startswith("by-path"):
                print(f"[config] {name}: {x['stable_why']}", flush=True)
            res = self.ask(f"[config] {name} 해상도 (Enter = {cur.get('width', 640)}x{cur.get('height', 480)}, 예: 1280x720)> ")
            w, h = (int(v) for v in res.lower().split("x")) if res else (int(cur.get("width", 640)), int(cur.get("height", 480)))
            fcc = self.ask(f"[config] {name} 픽셀 형식 (Enter = MJPG, 예: YUYV)> ") or "MJPG"
            try:
                rgb, inf = dev.snapshot(path, w, h, fcc)
            except Exception as e:                               # noqa: BLE001
                print(f"[config] ✗ {name}: {e} → 저장 안 함", flush=True)
                continue
            self.save_img(f"snapshots/{name}.png", rgb, f"{name} = {path}")
            if (inf["w"], inf["h"]) != (w, h):
                print(f"[config] ⚠ 요청 {w}x{h} 인데 실제 {inf['w']}x{inf['h']}: 카메라가 지원하는 해상도로 다시 고르세요",
                      flush=True)
            size = self.get(("calibration", name, "size"))
            if size and list(size) != [inf["w"], inf["h"]]:
                print(f"[config] ⚠ calibration.{name}.size {size} 와 달라요: K는 비율로 맞춰 쓰지만 "
                      f"가로세로 비가 다르면 다시 보정하세요", flush=True)
            new = dict(cur, index_or_path=path, width=inf["w"], height=inf["h"], fourcc=fcc)
            new.setdefault("fps", 30)
            upd[("cameras", name)] = new
            self.note("cameras", **{name: {"path": path, "why": x["stable_why"], **inf}})
        # both at once (the run opens both): one USB2 bus is often too little for two cameras
        both = {n: (upd.get(("cameras", n)) or self.get(("cameras", n)) or {}) for n in ("overview", "wrist")}
        paths = {n: c.get("index_or_path") for n, c in both.items() if c.get("index_or_path") is not None}
        if len(paths) == 2 and len({vdev.dev_path(v) for v in paths.values()}) == 2:
            c0 = both["overview"]
            N = 20
            print(f"[config] 두 카메라 동시 열기 + 각 {N}프레임 읽기…", flush=True)
            r = dev.together(paths, N, int(c0.get("width", 640)), int(c0.get("height", 480)), c0.get("fourcc") or "MJPG")
            ok, line = vdev.together_report(paths, r, N, ns if not dev.emulated else [])
            print(f"[config] {'✓' if ok else '✗'} 동시 열기: {line}", flush=True)
            self.note("cameras", together={"ok": ok, "result": r, "line": line})
        if not upd:
            raise Back()
        self.propose(upd)

    def it_port(self):
        rc = self.rc_now()
        ports = self.dev.serial_ports() if self.dev is not None else (
            [] if self.a.backend != "omx" else [(p, os.path.realpath(p)) for p in sorted(glob.glob("/dev/serial/by-id/*"))])
        print(f"[config] 지금 값: hardware.port = {rc.port}"
              + (f" (→ {os.path.realpath(rc.port)})" if rc.port and os.path.exists(rc.port) else " (없음)"), flush=True)
        if not ports:
            print("[config] /dev/serial/by-id 에 장치가 없어요" + (" (sim / fake: 실제 장치를 안 봐요)" if self.a.backend != "omx"
                                                             else " (USB 연결 / docker /dev 마운트 확인)"), flush=True)
            raise Back()
        for k, (p, tgt) in enumerate(ports, 1):
            mark = "  ← 지금 포트" if rc.port and os.path.realpath(rc.port) == tgt else ""
            print(f"  {k}) {p}  → {tgt}{mark}", flush=True)
        t = self.ask("[config] by-id 경로로 저장할 번호 (USB를 다시 꽂아도 이름이 안 바뀌어요; Enter = 유지)> ")
        if not t:
            raise Back()
        if not t.isdigit() or not 1 <= int(t) <= len(ports):
            raise RuntimeError(f"번호가 아니에요: {t!r}")
        self.note("port", by_id=ports[int(t) - 1][0], target=ports[int(t) - 1][1])
        print("[config] docker에서는 /dev 가 마운트돼 있어야 by-id 경로가 보여요 (deploy/jetson/docker-compose.yml)", flush=True)
        self.propose({("hardware", "port"): ports[int(t) - 1][0]})

    # ------------------------------------------------------------------ gripper
    def _read_avg(self, n=5) -> dict:
        rs = []
        for _ in range(n):
            rs.append(self.dev.read())
            time.sleep(0.03)
        return {"deg": np.mean([r["deg"] for r in rs], axis=0), "pct": float(np.mean([r["pct"] for r in rs])),
                "mA": float(np.mean([r["mA"] for r in rs])), "mA_max": float(np.max([r["mA"] for r in rs]))}

    def it_gripper(self):
        dev = self.need_dev()
        m = self.ask("[config] 방법: A = 손으로 (토크 끔, 기본) / B = 그리퍼 모터로 천천히 (토크 켬)> ", "a").lower()
        if m == "b":
            return self._gripper_b(dev)
        if dev.grip_torque():
            print("[config] 그리퍼 토크가 켜져 있어요: 그리퍼만 끕니다 (다른 관절은 그대로)", flush=True)
            dev.grip_release()
        self.enter("[config] 그리퍼를 손으로 끝까지 열어 두세요 (시뮬 1.0 = 완전 열림)")
        dev.hand("grip_open")
        o = self._read_avg()["pct"]
        print(f"[config]   열림 {o:.1f}%", flush=True)
        self.enter("[config] 이제 손가락이 맞닿을 때까지 끝까지 닫아 두세요 (시뮬 0.0 = 완전 닫힘)")
        dev.hand("grip_close")
        c = self._read_avg()["pct"]
        print(f"[config]   닫힘 {c:.1f}%", flush=True)
        self._grip_result(o, c, "A (손)")

    def _grip_result(self, o, c, how):
        if abs(o - c) < 10:
            raise RuntimeError(f"열림 {o:.1f}% 와 닫힘 {c:.1f}% 차이가 너무 작아요 (그리퍼가 안 움직였거나 캘리브레이션 범위 문제)")
        self.note("gripper", method=how, open_pct=round(o, 1), closed_pct=round(c, 1))
        print(f"[config] 결과: 열림 {o:.1f}% · 닫힘 {c:.1f}% (시뮬 0.5 = 손끝 간격 ~6 cm 자세 ≈ {(o + c) / 2:.1f}%)", flush=True)
        self.propose({("joints", "gripper_open_pct"): round(o, 1), ("joints", "gripper_closed_pct"): round(c, 1)})

    def _limit(self, default) -> float:
        t = self.ask(f"[config] 그리퍼 전류 제한 mA (Enter = {default:g})> ")
        x = float(t) if t else float(default)
        if not 20 <= x <= 1000:
            raise RuntimeError("전류 제한: 20..1000 mA")
        return x

    def _sweep(self, dev, direction, limit, rate=250.0, timeout=12.0) -> dict:
        """Gripper goal moves at `rate` ticks/s in `direction` (lead <= 120 ticks) until it stalls (an end / an
        object): position still for 0.4 s while lagging, or the current at the limit for 0.3 s."""
        raw0 = dev.grip_raw()
        goal, t0, hist, at_lim = raw0, time.perf_counter(), [], None
        dt_ = 0.02
        while True:
            now = time.perf_counter()
            pos = dev.grip_raw()
            r = dev.read()
            hist.append((now, pos))
            hist = [(t, p) for t, p in hist if now - t <= 0.4]
            goal = pos + direction * min(120.0, abs(goal + direction * rate * dt_ - pos))
            dev.grip_goal_raw(goal)
            lag = abs(goal - pos)
            still = now - hist[0][0] >= 0.35 and abs(hist[-1][1] - hist[0][1]) < 4
            at_lim = (at_lim or now) if r["mA"] >= 0.9 * limit else None
            if (still and lag > 40) or (at_lim and now - at_lim >= 0.3):
                break
            if now - t0 > timeout:
                print("[config]   (시간 초과: 끝에 닿지 않았어요)", flush=True)
                break
            time.sleep(dt_)
        dev.grip_goal_raw(dev.grip_raw())                          # stop pushing
        time.sleep(0.1)
        return self._read_avg()

    def _gripper_b(self, dev):
        if not self.typed_yes("그리퍼(ID 16)만 토크를 켜고 천천히 한쪽 끝까지, 다시 반대쪽 끝까지 움직여요. "
                              "손가락 사이에 아무것도 없게 하세요. 다른 관절은 그대로. Space = 즉시 정지"):
            raise Back()
        limit = self._limit(150)
        dev.grip_start(limit)
        ends = []
        for k, d in enumerate((+1, -1)):
            print(f"[config] 그리퍼 {'한쪽' if k == 0 else '반대쪽'} 끝으로 천천히…", flush=True)
            r = self._sweep(dev, d, limit)
            ends.append(r["pct"])
            print(f"[config]   멈춤: {r['pct']:.1f}% (전류 {r['mA']:.0f} mA)", flush=True)
            if k == 0:
                a = self.ask("[config] 지금 그리퍼가 열려 있나요, 닫혀 있나요? (o = 열림 / c = 닫힘)> ").lower()
                first_open = a.startswith("o")
        dev.grip_release()
        print("[config] 그리퍼 토크 끔", flush=True)
        o, c = (ends[0], ends[1]) if first_open else (ends[1], ends[0])
        self._grip_result(o, c, f"B (모터, 제한 {limit:g} mA)")

    def it_current(self):
        rc = self.rc_now()
        if rc.grip_open_pct is None:
            raise RuntimeError("먼저 3. 그리퍼 열림/닫힘 % 를 채우세요")
        dev = self.need_dev()
        print(f"[config] 실물 실행은 그리퍼를 닫힘 {rc.grip_closed_pct:g}% 로 보내고, 큐브에 막혀 멈추면 전류가 올라가요. "
              f"빈손으로 닫을 때와 큐브를 쥘 때의 전류를 재서 그 사이 값을 제안해요.", flush=True)
        if not self.typed_yes("그리퍼(ID 16)만 토크를 켜고 열기 → 빈손으로 닫기 → 열기 → 큐브를 쥐고 닫기 → 열기를 해요. "
                              "손가락 사이에 손을 넣지 마세요. 다른 관절은 그대로. Space = 즉시 정지"):
            raise Back()
        limit = self._limit(300)
        dev.grip_start(limit)
        o, c = rc.grip_open_pct, rc.grip_closed_pct

        def go(pct, settle=1.0, sample=1.0):
            cur = dev.read()["pct"]
            n = max(1, int(abs(pct - cur) / 40.0 / 0.02))           # 40 %/s
            for k in range(1, n + 1):
                dev.grip_goal(cur + (pct - cur) * k / n)
                dev.read()
                time.sleep(0.02)
            t_end, rs = time.perf_counter() + settle + sample, []
            while time.perf_counter() < t_end:
                r = dev.read()
                if time.perf_counter() > t_end - sample:
                    rs.append(r)
                time.sleep(0.02)
            return {"pct": float(np.mean([r["pct"] for r in rs])), "mA": float(np.mean([r["mA"] for r in rs])),
                    "mA_max": float(np.max([r["mA"] for r in rs])), "mA_min": float(np.min([r["mA"] for r in rs]))}

        go(o, 0.3, 0.2)
        self.enter("[config] 빈손으로 닫아요")
        e = go(c)
        print(f"[config]   빈손 닫힘: {e['pct']:.1f}% · 전류 평균 {e['mA']:.0f} / 최대 {e['mA_max']:.0f} mA", flush=True)
        go(o, 0.3, 0.2)
        self.enter("[config] 큐브(2.5 cm)를 손가락 사이 가운데에 두세요 (손으로 받친 채 Enter, 쥐면 손을 떼세요)")
        dev.hand("cube", on=True)
        g = go(c)
        closure = (g["pct"] - o) / (c - o)
        print(f"[config]   큐브 쥠: {g['pct']:.1f}% (닫힘 정도 {closure:.2f}) · 전류 평균 {g['mA']:.0f} / 최소 "
              f"{g['mA_min']:.0f} mA", flush=True)
        go(o, 0.5, 0.2)
        self.enter("[config] 열었어요. 큐브를 빼세요")
        dev.hand("cube", on=False)
        dev.grip_release()
        print("[config] 그리퍼 토크 끔", flush=True)
        self.note("current", limit_mA=limit, empty=e, cube=g, closure=closure)
        if closure >= rc.closure_max:
            print(f"[config] ⚠ 큐브를 쥐었는데 닫힘 정도 {closure:.2f} ≥ grasp.closure_max {rc.closure_max:g}: "
                  f"큐브가 안 잡혔거나 열림/닫힘 %가 틀렸어요", flush=True)
        if g["mA_min"] <= e["mA_max"] * 1.2 + 10:
            raise RuntimeError(f"빈손 {e['mA_max']:.0f} mA 와 큐브 {g['mA_min']:.0f} mA 차이가 작아요: 큐브가 손가락 사이에 "
                               f"있었는지, 닫힘 %가 맞는지 보고 다시 하세요")
        sug = round((e["mA_max"] + g["mA_min"]) / 2)
        print(f"[config] 제안: {sug} mA (빈손 최대 {e['mA_max']:.0f} 와 큐브 최소 {g['mA_min']:.0f} 의 가운데). 실물 실행은 "
              f"전류 제한 없이(모터 Goal_Current) 쥐므로 큐브 전류가 이보다 커요", flush=True)
        t = self.ask(f"[config] grasp.current_min_mA (Enter = {sug})> ")
        self.propose({("grasp", "current_min_mA"): float(t) if t else float(sug)})

    # ------------------------------------------------------------------ overview calibration
    def it_overview(self):
        import cv2
        from ..real_check import _find, extrinsics_from_image, intrinsics_from_folder, projection_overlay
        from .config import env_config
        dev = self.need_dev()
        rc = self.rc_now()
        cam = rc.cameras.get("overview") or {}
        path = str(cam.get("index_or_path")) if not dev.emulated else f"{dev.name}:overview"
        w, h, fcc = int(cam.get("width", 640)), int(cam.get("height", 480)), cam.get("fourcc", "MJPG")
        bs = self.ask(f"[config] 체커보드 안쪽 코너 수 (Enter = {BOARD[0]}x{BOARD[1]})> ")
        board = tuple(int(v) for v in bs.lower().split("x")) if bs else BOARD
        sq = self.ask(f"[config] 칸 크기 m (Enter = {SQUARE})> ")
        square = float(sq) if sq else SQUARE
        print(f"[config] overview 카메라: {path} {w}x{h} {fcc}", flush=True)
        upd = {}
        # a) frames
        t = self.ask("[config] a) 체커보드 촬영: 장 수 (Enter = 15, 0 = 건너뜀: 지금 K 사용)> ", "15")
        n = int(t)
        K = None
        if n > 0:
            print("[config] 보드를 카메라 앞에서 장마다 다른 위치·기울기로 (화면 가장자리까지 골고루). 2초 간격", flush=True)
            bdir = self.out / "board"
            bdir.mkdir(exist_ok=True)
            rng = np.random.default_rng(0)
            found = 0
            for k in range(n):
                self.step = f"체커보드 {k + 1}/{n}"
                self.stats()
                if dev.emulated:
                    dev.hand("board", pose=(_rot(*rng.uniform(-0.45, 0.45, 2), rng.uniform(-0.6, 0.6)),
                                            np.array([rng.uniform(0.0, 0.18), rng.uniform(-0.17, 0.06),
                                                      rng.uniform(0.02, 0.12)])))
                else:
                    time.sleep(2.0)
                rgb, _ = dev.snapshot(path, w, h, fcc)
                ok, _ = _find(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), board)
                found += ok
                cv2.imwrite(str(bdir / f"board_{k:02d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                print(f"[config]   {k + 1}/{n}: {'코너 ✓' if ok else '코너 ✗ (보드가 다 보이게)'}", flush=True)
            print(f"[config] 저장: {rel(bdir)} (코너 찾음 {found}/{n})", flush=True)
            # b) intrinsics
            r = intrinsics_from_folder(bdir, board, square, log=lambda s: None)
            print(f"[config] b) 내부 보정: 재투영 오차 {r['err']:.3f} px ({r['n']}장) · K {r['K']} · dist {r['dist']}", flush=True)
            if r["err"] > 1.0:
                print("[config] ⚠ 오차가 1 px보다 커요: 흔들림 / 보드가 휘었는지 보고 다시 찍는 게 좋아요", flush=True)
            self.note("overview", intrinsics=r)
            upd.update({("calibration", "overview", "size"): r["size"], ("calibration", "overview", "K"): r["K"],
                        ("calibration", "overview", "dist"): r["dist"]})
            K = r
        elif rc.overview.K is None:
            raise RuntimeError("K가 없어요: 체커보드를 찍어야 해요")
        # c) extrinsics
        try:
            self.enter("[config] c) 외부 보정: 보드를 테이블 위에 평평하게 두세요 (로봇 앞, 팔에 가리지 않게)")
            o = self.ask("[config] 보드 코너 0의 world x,y [m] (로봇 베이스 중심 = 0,0, x = 로봇 정면, y = 로봇 왼쪽; "
                         "Enter = 0.15,-0.06)> ", "0.15,-0.06")
            origin = [float(v) for v in o.split(",")]
            yaw = float(self.ask("[config] 코너 0→1 방향의 world 각도 deg (Enter = 0 = 로봇 정면 방향)> ", "0"))
            if dev.emulated:
                dev.place_flat(origin, yaw, board, square)
            rgb, inf = dev.snapshot(path, w, h, fcc)
            if dev.emulated:
                dev.hand("board", pose=None)
            if K is not None:
                Km = np.array([[K["K"][0], 0, K["K"][2]], [0, K["K"][1], K["K"][3]], [0, 0, 1]], float)
                Km[0] *= inf["w"] / K["size"][0]
                Km[1] *= inf["h"] / K["size"][1]
                dist = K["dist"]
            else:
                Km, dist = rc.overview.K_at(inf["w"], inf["h"]), rc.overview.dist
            r = extrinsics_from_image(rgb, Km, dist, board, square, origin, yaw)
            self.save_img("extrinsics_board.png", r["vis"], "파란 원 = 코너 0, 화살표 = 코너 0→1")
            cam_pos = np.round(r["cam_pos"], 3).tolist()
            print(f"[config] 외부 보정: 재투영 오차 {r['err']:.2f} px · 카메라 위치(world) {cam_pos} m "
                  f"(베이스에서 {_dir_text(r['cam_pos'])}). 실제 카메라 위치와 맞는지 보세요", flush=True)
            self.note("overview", extrinsics={"err": r["err"], "cam_pos": cam_pos, "origin": origin, "yaw": yaw,
                                              "T": r["T"]})
            upd[("calibration", "overview", "T_world_cam")] = [[round(float(v), 6) for v in row] for row in r["T"]]
        except Back:
            if not upd:
                raise
            print("[config] 외부 보정 건너뜀", flush=True)
        self.propose(upd)
        # d) projection check
        rc = self.rc_now()
        if rc.overview.K is not None and rc.overview.T is not None:
            rgb, _ = dev.snapshot(path, w, h, fcc)
            self.save_img("projection.png", projection_overlay(rc, env_config(rc), rgb),
                          "초록/빨강 원 = 잡을 수 있는 반경, 십자 = 로봇 베이스, 화살표 = world +x 10 cm: 실물과 맞는지")

    # ------------------------------------------------------------------ joints
    def it_joints(self):
        from .config import env_config
        from .kinematics import NumpyKinematics
        dev = self.need_dev()
        rc = self.rc_now()
        cfg = env_config(rc)
        if cfg.robot.home_q is not None:
            home = np.asarray(cfg.robot.home_q, float)
        else:
            try:
                from sim.robots import get_robot
                home = np.asarray(get_robot(cfg.robot.name).home_q, float)
            except Exception:                                    # noqa: BLE001
                home = np.asarray(DEFAULT_HOME)
        kin = NumpyKinematics.load(rc.kinematics)
        names = rc.joint_names
        tq = dev.arm_torque()
        if any(tq):
            on = [n for n, t in zip(names, tq) if t]
            print(f"[config] 팔 토크가 켜져 있어요 ({', '.join(on)}). 손으로 움직이려면 꺼야 해요: 끄는 순간 팔이 처지니 "
                  f"먼저 손으로 받치세요. 이 단계 뒤에도 다시 켜지 않아요.", flush=True)
            if not self.yes_no("[config] 팔을 받쳤어요. 팔 토크(J1–J5)를 끌까요?"):
                raise Back()
            dev.arm_torque_off()
            print("[config] 팔 토크 끔", flush=True)
        p0, _ = kin.fk(home)
        _, _, _, axes = kin._bodies(home)
        print(f"[config] 시뮬 홈 자세 = {np.round(home, 2).tolist()} rad = {np.round(np.rad2deg(home), 0).astype(int).tolist()}° "
              f"· 그리퍼 끝(TCP)이 베이스에서 {_dir_text(p0)}", flush=True)
        print("[config] 1) sign: 관절마다 시뮬의 + 방향으로 손으로 20–30° 돌린 뒤 Enter (값이 어느 쪽으로 바뀌는지 봐요)",
              flush=True)
        sign = np.asarray(rc.sign, float).copy()
        found = {}
        for i, n in enumerate(names):
            dp = kin.fk(home + np.eye(5)[i] * 0.2)[0] - p0
            desc = f"그리퍼 끝이 {_dir_text(dp)} 쪽으로" if np.linalg.norm(dp) > 0.004 else "그리퍼가 제자리에서 돌아요"
            print(f"[config]   J{i + 1} {n}: + 방향 = {_axis_text(axes[i])} ({desc}, +0.2 rad 기준)", flush=True)
            for _ in range(3):
                d0 = self._read_avg(3)["deg"][i]
                try:
                    self.enter(f"[config]   J{i + 1} {n} 를 + 방향으로 20–30° 돌리세요")
                except Back:
                    print(f"[config]   J{i + 1}: 건너뜀 (sign 그대로 {int(sign[i])})", flush=True)
                    break
                dev.hand("joint+", i=i)
                d1 = self._read_avg(3)["deg"][i]
                dd = d1 - d0
                if abs(dd) < 5:
                    print(f"[config]   변화가 작아요 (Δ {dd:+.1f}°): 더 크게 돌리고 다시", flush=True)
                    continue
                sign[i] = 1 if dd > 0 else -1
                found[n] = round(float(dd), 1)
                print(f"[config]   Δ {dd:+.1f}° → sign {int(sign[i]):+d}", flush=True)
                break
        print("[config] 2) offset: 팔 전체를 시뮬 홈 자세로 맞춰요 (각도 = 관절의 0 기준에서):", flush=True)
        for i, n in enumerate(names):
            print(f"[config]   J{i + 1} {n:<14} {np.rad2deg(home[i]):6.1f}°", flush=True)
        print("[config]   (shoulder_pan 0 = 로봇 정면, wrist_roll 0 = 손가락이 시뮬처럼 좌우로 벌어짐)", flush=True)
        offset = np.asarray(rc.offset, float).copy()
        try:
            self.enter("[config] 팔을 홈 자세로 맞추고 손을 뗀 채로 (받친 채로 괜찮아요)")
            dev.hand("home")
            deg = self._read_avg(5)["deg"]
            offset = home - sign * np.deg2rad(deg)
            print(f"[config]   읽은 값 {np.round(deg, 1).tolist()}° → offset {np.round(offset, 4).tolist()} rad", flush=True)
            big = [n for n, o in zip(names, offset) if abs(o) > np.deg2rad(45)]
            if big:
                print(f"[config] ⚠ offset이 45°보다 큰 관절: {', '.join(big)} (자세 / sign 다시 확인)", flush=True)
        except Back:
            if not found:
                raise
            print("[config]   offset 건너뜀 (그대로)", flush=True)
        self.note("joints", sign_delta_deg=found, sign=sign.astype(int).tolist(), offset=np.round(offset, 4).tolist(),
                  home=home.tolist())
        self.propose({("joints", "sign"): [int(s) for s in sign],
                      ("joints", "offset"): [round(float(v), 4) for v in offset]})

    # ------------------------------------------------------------------ HSV
    def stop_live_mask(self):
        if self.lm is not None and self.lm.poll() is None:
            self.lm.send_signal(signal.SIGINT)
            try:
                self.lm.wait(5)
            except subprocess.TimeoutExpired:
                self.lm.kill()
            print("[config] live_mask 종료", flush=True)
        self.lm = None

    def it_hsv(self):
        save = Path(self.a.hsv_yaml)
        t = self.ask("[config] 1 = live_mask 띄우기 (웹에서 HSV 조정) / 2 = 저장된 hsv.yaml 병합만 (Enter = 1)> ", "1")
        if t == "1":
            from ..procs import free_port
            port = free_port(8082, set())
            self.rc_now()                                         # cameras measured but not saved yet
            cmd = [sys.executable, "-m", "framework.live_mask", "--web", "--port", str(port),
                   "--real-config", str(self.out / "real.pending.yaml"), "--save", str(save)]
            if self.dev is not None and self.dev.emulated:
                snap = self.out / "snapshots" / "hsv_source.png"
                rgb, _ = self.dev.snapshot(f"{self.dev.name}:overview", 640, 480, "")
                self.save_img("snapshots/hsv_source.png", rgb, "에뮬레이션: 이 이미지로 조정")
                cmd += ["--image", str(snap)]
            elif self.dev is not None:                            # the camera: one process at a time
                self.dev.close()
                self.dev = None
            print(f"[config] live_mask: 영상 http://localhost:{port}/  노트북에서: ssh -L {port}:localhost:{port} "
                  f"<user>@<jetson> → 브라우저 http://localhost:{port}/", flush=True)
            print("[config] 웹에서 색마다 HSV를 조정하고 'save yaml'을 누르세요 (저장 위치 " + rel(save) + ")", flush=True)
            self.lm = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, start_new_session=True)
            time.sleep(3.0)                                       # its URL lines first, then the prompt
            if self.lm.poll() is not None:
                raise RuntimeError(f"live_mask가 바로 끝났어요 (코드 {self.lm.returncode}): 카메라를 확인하세요")
            self.enter("[config] 조정과 save yaml이 끝나면")
            self.stop_live_mask()
        if not save.exists():
            raise RuntimeError(f"{rel(save)} 이 없어요: live_mask에서 save yaml을 누르세요")
        age = time.time() - save.stat().st_mtime
        d = yaml.safe_load(save.read_text()) or {}
        new = ((d.get("env") or {}).get("perception")) or {}
        if not new:
            raise RuntimeError(f"{rel(save)} 에 env.perception 이 없어요")
        print(f"[config] {rel(save)} ({age / 60:.0f}분 전): {', '.join(new)}", flush=True)
        cur = copy.deepcopy(self.get(("env", "perception")) or {})
        for k, v in new.items():
            if isinstance(v, dict) and isinstance(cur.get(k), dict):
                cur[k].update(v)
            else:
                cur[k] = v
        self.note("hsv", source=rel(save), keys=list(new))
        self.propose({("env", "perception"): cur})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m framework.real.config_wizard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["omx", "sim", "fake"], default="omx")
    ap.add_argument("--real-config", default=None, help="default configs/real.yaml (the file that is edited)")
    ap.add_argument("--seed", type=int, default=0, help="sim: scene")
    ap.add_argument("--fake-frames", default=None, help="fake: .npz recording (python -m framework.real.fake --record)")
    ap.add_argument("--out", default=str(OUT), help="results (cleared each run)")
    ap.add_argument("--hsv-yaml", default=str(ROOT / "outputs" / "live_mask" / "hsv.yaml"))
    ap.add_argument("--conncheck-out", default=None, help="connection check results (default its own)")
    ap.add_argument("--no-echo", dest="echo", action="store_false", help="do not echo the answers (TUI)")
    a = ap.parse_args(argv)
    if a.backend == "fake" and not a.fake_frames:
        ap.error("--backend fake needs --fake-frames")
    w = Wizard(a)
    sys.stdout = Tee(sys.stdout, w.out / "log.txt")

    def on_term(signum, _f):                                   # TUI closed / docker stop: clean up like Ctrl-C
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)
    try:
        return w.run()
    except Quit:
        return 0
    finally:
        w.stop_live_mask()
        if w.dev is not None:
            w.dev.close()
            print("[config] 종료: 그리퍼 토크 끔, 다른 관절은 그대로", flush=True)
        if w.updates:
            print(f"[config] 저장 안 한 값 {len(w.updates)}개는 버렸어요 (측정 기록: {rel(w.out / 'measurements.json')})",
                  flush=True)
        w.cur, w.step = None, "끝"
        w.stats()


if __name__ == "__main__":
    sys.exit(main())
