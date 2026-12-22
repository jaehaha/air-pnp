"""Keyboard teleop of the real OMX: connection check, jog joints / TCP, gripper, slow move to the home pose.

    python -m framework.real.teleop --check-only            motors answer? position / temperature / voltage / errors
                                                            (read-only: torque is not touched)
    python -m framework.real.teleop [--backend omx|sim|fake] [--jog-speed 0.3] [--home-speed 0.4] [--step-deg 3]

Meant to be driven by the SSH TUI (./tui.sh, '키보드 조종'): it sends one command per line on stdin, one line per key
press (key repeat = repeated lines). Commands:
    j <0-4> <+|->     jog one joint by step_deg           c <x|y|z> <+|->   move the TCP by step_mm (world frame)
    g <+|->           gripper one step (open + / close -)  open / close      gripper fully open / closed
    home              slowly to the home pose (configs/env.yaml robot.home_q; null = robot default) at home_speed
    stop              hold here (cancels a home move)      status            print the state
    jog_speed=0.4  home_speed=0.3  step_deg=2  step_mm=5  (no spaces)       set a parameter (clamped to safety limits)
    save              write jog_speed / step_deg / step_mm (teleop:) and home_speed (safety:) to configs/real.yaml
    q                 hold and exit
Units: speeds rad/s (largest joint), capped by safety.max_joint_vel. Jogging never runs ahead of the arm by more than
one step or 0.3 s of motion: release the key and it stops. Same safety as the real run: joint limits, TCP floor
(tcp_z_min), re-sync when the measured joints drift (max_track_err), gripper rate limit.
Ctrl-C (TUI Space / s) or stdin closed: hold the current pose and exit. Torque stays on at exit unless
hardware.torque_off_on_exit. A '[stats] {json}' line every 0.2 s carries the state for the TUI panel."""
from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .config import RealConfigError, env_config, load_real_config
from .hardware import sleep_until
from .kinematics import NumpyKinematics

PARAMS = {  # name: (default, min, max, unit)
    "jog_speed": (0.3, 0.05, None, "rad/s"),     # max = safety.max_joint_vel
    "home_speed": (0.4, 0.05, None, "rad/s"),
    "step_deg": (3.0, 0.5, 15.0, "deg"),
    "step_mm": (10.0, 1.0, 50.0, "mm"),
}
GRIP_STEP = 0.1                                   # sim gripper units (1 open .. 0 closed)


def say(*a):
    print(*a, flush=True)


def save_params(path: Path, vals: dict) -> list[str]:
    """In-place edit of configs/real.yaml (comments kept): safety.home_speed and the teleop: section."""
    text = path.read_text()
    changed = []

    def sub_key(text, section, key, val):
        m = re.search(rf"(?m)^{section}:\s*(#.*)?$", text)
        if not m:
            return text, False
        start = m.end()
        nxt = re.search(r"(?m)^\S", text[start:])
        end = start + nxt.start() if nxt else len(text)
        body = text[start:end]
        body2, n = re.subn(rf"(?m)^(\s+{key}:\s*)[-+0-9.eE]+", lambda mm: f"{mm.group(1)}{val:g}", body, count=1)
        return (text[:start] + body2 + text[end:], True) if n else (text, False)

    text, ok = sub_key(text, "safety", "home_speed", vals["home_speed"])
    if ok:
        changed.append(f"safety.home_speed={vals['home_speed']:g}")
    for k in ("jog_speed", "step_deg", "step_mm"):
        text2, ok = sub_key(text, "teleop", k, vals[k])
        if not ok:
            if not re.search(r"(?m)^teleop:", text2):
                text2 = text2.rstrip("\n") + "\n\nteleop:                          # 키보드 조종 (python -m framework.real.teleop, TUI)\n"
            text2 = re.sub(r"(?m)^(teleop:.*\n)", lambda mm: f"{mm.group(1)}  {k}: {vals[k]:g}\n", text2, count=1)
        text = text2
        changed.append(f"teleop.{k}={vals[k]:g}")
    path.write_text(text)
    return changed


class Teleop:
    def __init__(self, rc, cfg, hw, home_q, params: dict):
        self.rc, self.cfg, self.hw = rc, cfg, hw
        self.kin = NumpyKinematics.load(rc.kinematics, np.c_[rc.joint_min, rc.joint_max])
        self.lo, self.hi = self.kin.lo, self.kin.hi
        self.home_q = np.clip(np.asarray(home_q, float), self.lo, self.hi)
        self.dt = 1.0 / int(cfg.sim.control_hz)
        self.p = dict(params)
        from sim.robots import get_robot
        r = get_robot(cfg.robot.name)
        self.g_open, self.g_closed = float(r.gripper_open), float(r.gripper_closed)
        self.grip_ok = rc.grip_open_pct is not None and rc.grip_closed_pct is not None
        self.cmds: queue.Queue = queue.Queue()
        self.mode, self.note, self.running = "hold", "", True
        self.stats = {"resyncs": 0, "floor_holds": 0, "clipped": 0}
        self.v = np.zeros(len(self.lo))
        self.q_meas = self.q_cmd = self.q_tgt = None
        self.g_pct = self.g_tgt = None
        self.joint_names = list(rc.joint_names)

    # ---------------------------------------------------------------- state
    def read(self):
        r = self.hw.read()
        self.q_meas = self.rc.deg_to_q(r["arm_deg"])
        self.g_meas_pct, self.cur = r["grip_pct"], r["grip_current_mA"]

    def start(self):
        self.read()
        self.q_cmd = self.q_meas.copy()
        self.q_tgt = self.q_meas.copy()                        # hold exactly here (never an automatic move)
        self.g_pct = self.g_tgt = self.g_meas_pct
        out = np.any(self.q_meas < self.lo - 1e-6) | np.any(self.q_meas > self.hi + 1e-6)
        if out:
            say("[teleop] 주의: 지금 관절이 안전 한계 밖이에요. 그 관절은 한계 안쪽으로만 움직여요 (자동으로 끌어오지 않음).")

    def bounds(self):
        """Joint limits; a joint that is outside them (at start) may stay there and only move back inside."""
        return np.minimum(self.lo, self.q_cmd), np.maximum(self.hi, self.q_cmd)

    def lead(self):
        return max(np.deg2rad(self.p["step_deg"]), self.p["jog_speed"] * 0.3)

    def speed(self):
        return min(self.p["home_speed"] if self.mode == "home" else self.p["jog_speed"], self.rc.max_joint_vel)

    # ---------------------------------------------------------------- commands
    def handle(self, line: str):
        t = line.strip().split()
        if not t:
            return
        c = t[0].lower()
        try:
            if c == "j" and len(t) == 3:
                i, sgn = int(t[1]), (1 if t[2] == "+" else -1)
                if self.mode == "home":                            # a jog key cancels the home move
                    self.q_tgt = self.q_cmd.copy()
                self.mode = "jog"
                q = self.q_tgt.copy()
                q[i] += sgn * np.deg2rad(self.p["step_deg"])
                self._set_target(q, f"J{i + 1} {'+' if sgn > 0 else '-'}")
            elif c == "c" and len(t) == 3:
                ax, sgn = "xyz".index(t[1]), (1 if t[2] == "+" else -1)
                if self.mode == "home":
                    self.q_tgt = self.q_cmd.copy()
                self.mode = "jog"
                d = np.zeros(3)
                d[ax] = sgn * self.p["step_mm"] / 1000
                q, err = self._cart(self.q_tgt, d)
                if err > 2e-3:
                    self.note = f"TCP {t[1]}{t[2]}: 더 못 가요 (한계/특이점)"
                    say(f"[teleop] {self.note}")
                self._set_target(q, f"TCP {t[1]}{t[2]}")
            elif c == "g" and len(t) == 2:
                self._grip_step(1 if t[1] == "+" else -1)
            elif c in ("open", "close"):
                self._grip_to(self.g_open if c == "open" else self.g_closed)
            elif c == "home":
                self.q_tgt, self.mode = self.home_q.copy(), "home"
                self.note = "홈으로 이동 중"
                say(f"[teleop] 홈으로 이동: {np.round(np.rad2deg(self.home_q), 1).tolist()} deg "
                    f"(최대 {self.speed():.2f} rad/s). Space = 정지")
            elif c == "stop":
                self.hold("정지 (제자리 유지)")
            elif c == "status":
                say("[teleop] " + self.status_line())
            elif c == "save":
                ch = save_params(self.rc.path, self.p)
                say(f"[teleop] 저장: {self.rc.path.name}: {', '.join(ch)}")
            elif c in ("q", "quit", "exit", "종료"):
                self.running = False
            elif "=" in c and len(t) == 1:
                k, v = c.split("=", 1)
                self.set_param(k, float(v))
            else:
                say(f"[teleop] 모르는 명령: {line.strip()!r}")
        except (ValueError, IndexError) as e:
            say(f"[teleop] 명령 오류 {line.strip()!r}: {e}")

    def set_param(self, k, v):
        if k not in PARAMS:
            raise ValueError(f"파라미터는 {', '.join(PARAMS)}")
        _, lo, hi, unit = PARAMS[k]
        hi = self.rc.max_joint_vel if hi is None else hi
        v2 = float(np.clip(v, lo, hi))
        self.p[k] = v2
        say(f"[teleop] {k} = {v2:g} {unit}" + (f" (범위 {lo:g}..{hi:g}로 맞춤)" if v2 != v else ""))

    def hold(self, why=""):
        self.read()
        self.q_cmd = self.q_meas.copy()
        self.q_tgt = self.q_meas.copy()
        self.v[:] = 0
        self.mode = "hold"
        self.g_tgt = self.g_pct
        self.hw.write(self.rc.q_to_deg(self.q_cmd), self.g_pct)
        if why:
            self.note = why
            say(f"[teleop] {why}")

    def _set_target(self, q, what):
        q_c = np.clip(q, *self.bounds())
        if np.any(np.abs(q_c - q) > 1e-9):
            self.stats["clipped"] += 1
            self.note = f"{what}: 관절 한계"
        L = self.lead()
        self.q_tgt = np.clip(q_c, self.q_cmd - L, self.q_cmd + L)

    def _cart(self, q0, d):
        """Position-only damped least squares step to fk(q0) + d (orientation free, minimal joint change)."""
        q = q0.copy()
        target = self.kin.fk(q0)[0] + d
        err = np.inf
        for _ in range(20):
            p, _, anchors, axes = self.kin._frame(q, self.kin._site)
            e = target - p
            err = float(np.linalg.norm(e))
            if err < 2e-4:
                break
            Jp = np.cross(axes, p - anchors).T
            dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-4 * np.eye(3), e)
            q = np.clip(q + dq, *self.bounds())
        return q, err

    def _grip_step(self, sgn):
        if not self.grip_ok:
            self.note = "그리퍼: real.yaml gripper_open_pct / closed_pct 가 비어 있어 못 움직여요"
            say(f"[teleop] {self.note}")
            return
        g = self.rc.pct_to_grip(self.g_tgt, self.g_open, self.g_closed)
        self._grip_to(g + sgn * GRIP_STEP * np.sign(self.g_open - self.g_closed))

    def _grip_to(self, g):
        if not self.grip_ok:
            return self._grip_step(0)
        lo, hi = sorted((self.g_closed, self.g_open))
        self.g_tgt = self.rc.grip_to_pct(float(np.clip(g, lo, hi)), self.g_open, self.g_closed)

    # ---------------------------------------------------------------- control tick
    def tick(self):
        if np.abs(self.q_cmd - self.q_meas).max() > self.rc.max_track_err:
            self.stats["resyncs"] += 1
            self.q_cmd = self.q_meas.copy()
            self.v[:] = 0
            self.q_tgt, self.mode = self.q_meas.copy(), "hold"
            self.note = "재동기: 명령과 실제 관절 차이가 큼 → 정지"
            say("[teleop] 경고: 명령과 실제 관절 차이가 커서 멈추고 다시 맞춤 (막힘/충돌?)")
        spd = self.speed()
        dq = self.q_tgt - self.q_cmd
        v_des = dq * 4.0                                       # ease out over ~0.25 s
        m = np.abs(v_des).max()
        if m > spd:
            v_des *= spd / m
        acc = 4.0 * spd * self.dt                              # full speed in ~0.25 s
        self.v = self.v + np.clip(v_des - self.v, -acc, acc)
        q_next = np.clip(self.q_cmd + self.v * self.dt, *self.bounds())
        z_next = self.kin.fk(q_next)[0][2]
        if z_next < self.rc.tcp_z_min and z_next < self.kin.fk(self.q_cmd)[0][2]:     # only moves that go lower
            self.stats["floor_holds"] += 1
            q_next, self.v[:] = self.q_cmd.copy(), 0
            self.q_tgt = self.q_cmd.copy()
            if self.mode == "home":
                say("[teleop] 홈 이동 멈춤: 경로가 바닥(tcp_z_min) 아래로 내려가요. 팔을 먼저 위로 올린 뒤 h")
            self.mode = "hold"
            self.note = "바닥(tcp_z_min) 아래로는 못 가요"
        self.q_cmd = q_next
        if self.mode == "home" and np.abs(self.q_tgt - self.q_cmd).max() < 2e-3 and np.abs(self.v).max() < 1e-3:
            self.mode, self.note = "hold", "홈 도착"
            say("[teleop] 홈 도착")
        if self.grip_ok:
            gmax = self.rc.max_gripper_rate * self.dt
            g_now = self.rc.pct_to_grip(self.g_pct, self.g_open, self.g_closed)
            g_t = self.rc.pct_to_grip(self.g_tgt, self.g_open, self.g_closed)
            self.g_pct = self.rc.grip_to_pct(g_now + float(np.clip(g_t - g_now, -gmax, gmax)), self.g_open, self.g_closed)
        self.hw.write(self.rc.q_to_deg(self.q_cmd), self.g_pct)

    def status(self) -> dict:
        p, _ = self.kin.fk(self.q_meas)
        g = (self.rc.pct_to_grip(self.g_meas_pct, self.g_open, self.g_closed) if self.grip_ok else None)
        return {"type": "teleop", "mode": self.mode, "note": self.note, "names": self.joint_names,
                "q": np.round(np.rad2deg(self.q_meas), 1).tolist(), "tgt": np.round(np.rad2deg(self.q_tgt), 1).tolist(),
                "lo": np.round(np.rad2deg(self.lo), 0).tolist(), "hi": np.round(np.rad2deg(self.hi), 0).tolist(),
                "home": np.round(np.rad2deg(self.home_q), 1).tolist(),
                "grip_pct": round(float(self.g_meas_pct), 1), "grip": None if g is None else round(g, 2),
                "grip_ok": self.grip_ok, "current_mA": round(float(self.cur)),
                "tcp_mm": np.round(p * 1000).astype(int).tolist(), "params": self.p,
                "max_joint_vel": self.rc.max_joint_vel, "backend": self.hw.name, **self.stats}

    def status_line(self) -> str:
        s = self.status()
        return (f"{s['mode']} q={s['q']} deg tcp={s['tcp_mm']} mm grip={s['grip_pct']}% "
                f"jog {self.p['jog_speed']:g} home {self.p['home_speed']:g} rad/s step {self.p['step_deg']:g} deg "
                f"{self.p['step_mm']:g} mm")

    def loop(self):
        t_next, t_stat = time.perf_counter(), 0.0
        while self.running:
            while True:
                try:
                    line = self.cmds.get_nowait()
                except queue.Empty:
                    break
                if line is None:                                   # stdin closed (the TUI is gone)
                    self.running = False
                    break
                self.handle(line)
            if not self.running:
                break
            self.tick()
            t_next += self.dt
            if time.perf_counter() > t_next + self.dt:
                t_next = time.perf_counter()
            sleep_until(t_next)
            self.read()
            if time.perf_counter() - t_stat > 0.2:
                t_stat = time.perf_counter()
                print("[stats] " + json.dumps(self.status()), flush=True)


def _w(s: str, n: int, right=False) -> str:
    """Pad to n terminal cells (Hangul = 2)."""
    import unicodedata
    pad = " " * max(0, n - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s))
    return pad + s if right else s + pad


def print_diag(rows) -> bool:
    ok = True
    say(f"{_w('모터', 14)} {_w('ID', 3, True)} {_w('모델', 10)} {_w('위치', 8, True)} {_w('토크', 4, True)} "
        f"{_w('온도', 5, True)} {_w('전압', 6, True)} 오류")
    for r in rows:
        err = r["error"]
        bad = (err not in (0, None)) or r["pos"] is None
        ok &= not bad
        pos = "?" if r["pos"] is None else f"{r['pos']:8.1f}"
        tq = {1: "켬", 0: "끔"}.get(r["torque"], "?")
        temp = "-" if r["temp_C"] is None else f"{r['temp_C']}°C"
        volt = "-" if r["volt"] is None else f"{r['volt']:.1f}V"
        say(f"{r['name']:14s} {r['id']:>3} {str(r['model']):10s} {pos:>8s} {_w(tq, 4, True)} {temp:>5s} {volt:>6s} "
            + ("없음" if err == 0 else f"✗ {err}"))
        if isinstance(r["temp_C"], (int, float)) and r["temp_C"] >= 70:
            say(f"  ✗ {r['name']} 온도 높음 ({r['temp_C']}°C)")
            ok = False
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m framework.real.teleop", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("omx", "sim", "fake"), default="omx")
    ap.add_argument("--check-only", action="store_true", help="connection check only (read-only, torque untouched)")
    ap.add_argument("--real-config", default=None)
    ap.add_argument("--config", default=None, help="env YAML (home_q, control_hz); default configs/env.yaml")
    ap.add_argument("--seed", type=int, default=None, help="--backend sim: scene seed")
    for k, (d, *_r, unit) in PARAMS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=None,
                        help=f"[{unit}] default: configs/real.yaml teleop.{k} (or safety.home_speed), else {d}")
    args = ap.parse_args(argv)
    try:
        rc = load_real_config(args.real_config)
        cfg = env_config(rc, args.config)
        rc.validate("sim")                     # sign, limits, speeds (REQUIRED calibration values are not needed here)
    except RealConfigError as e:
        say(f"[teleop] 설정 오류: {e}")
        return 2
    from sim.robots import get_robot
    home = cfg.robot.home_q if cfg.robot.home_q is not None else get_robot(cfg.robot.name).home_q
    tcfg = rc.raw.get("teleop") or {}
    params = {k: float(getattr(args, k) if getattr(args, k) is not None else
                       (rc.home_speed if k == "home_speed" else tcfg.get(k, d)))
              for k, (d, *_r) in PARAMS.items()}
    src = "configs/env.yaml robot.home_q" if cfg.robot.home_q is not None else "로봇 기본값 (env.yaml robot.home_q: null)"
    # ---- connect + check
    if args.backend == "omx":
        from .hardware import OmxHardware
        hw = OmxHardware(rc)
        say(f"[teleop] 연결 확인: 포트 {rc.port}")
        if not Path(rc.port).exists():
            say(f"✗ 포트 {rc.port} 가 없어요: OMX 전원 / USB 케이블 / docker devices 확인 (d 키 = 장치 목록)")
            return 3
        try:
            hw.open_bus()
        except Exception as e:                                   # noqa: BLE001
            say(f"✗ 모터 연결 실패: {type(e).__name__}: {e}")
            say("  전원(12V 어댑터), U2D2/OpenRB 케이블, 모터 ID·통신 속도를 확인하세요.")
            return 3
    else:
        from argparse import Namespace

        from .run import make_hardware
        try:
            hw = make_hardware(Namespace(backend=args.backend, seed=args.seed, fake_frames=None), rc, cfg)
        except RealConfigError:
            from .hardware import FakeHardware
            hw = FakeHardware(rc, None, home)
            hw.fill_calibration(rc)
        say(f"[teleop] 연결 확인: {args.backend} 백엔드 (모의)")
    try:
        ok = print_diag(hw.diagnose())
    except Exception as e:                                       # noqa: BLE001
        say(f"✗ 모터 상태 읽기 실패: {type(e).__name__}: {e}")
        ok = False
    say("[teleop] 연결 " + ("정상 ✓" if ok else "이상 ✗"))
    say(f"[teleop] 홈 자세 ({src}): {np.round(np.rad2deg(home), 1).tolist()} deg = {np.round(home, 3).tolist()} rad")
    if args.check_only or not ok:
        if args.backend == "omx" and hw.robot is not None:
            hw.robot.bus.disconnect(disable_torque=False)         # read-only: torque as it was
        return 0 if ok else 3
    # ---- teleop
    if args.backend == "omx":
        say("[teleop] 토크 켜는 중 (현재 자세 유지, 카메라는 열지 않음)…")
    try:
        hw.connect(torque=True, cameras=False)
    except Exception as e:                                       # noqa: BLE001
        say(f"✗ 모터 설정 실패: {type(e).__name__}: {e}")
        try:
            hw.close(torque_off=True)
        except Exception:                                        # noqa: BLE001
            pass
        return 3
    t = Teleop(rc, cfg, hw, home, params)
    code = 0
    try:
        t.start()
        say(f"[teleop] 준비: jog {params['jog_speed']:g} rad/s, 홈 {params['home_speed']:g} rad/s, 스텝 "
            f"{params['step_deg']:g} deg / {params['step_mm']:g} mm (최대 {rc.max_joint_vel:g} rad/s). "
            f"그리퍼 {'사용 가능' if t.grip_ok else '못 씀 (real.yaml gripper_open/closed_pct 비어 있음)'}")

        def reader():
            for line in sys.stdin:
                t.cmds.put(line)
            t.cmds.put(None)

        threading.Thread(target=reader, daemon=True).start()
        t.loop()
        t.hold()
        say("[teleop] 종료: 현재 자세 유지")
    except KeyboardInterrupt:
        t.hold()
        say("[teleop] 정지 (Ctrl-C): 현재 자세 유지하고 종료")
        code = 130
    except Exception as e:                                       # noqa: BLE001
        try:
            t.hold()
        except Exception:                                        # noqa: BLE001
            pass
        say(f"[teleop] 오류로 정지 (현재 자세 유지): {type(e).__name__}: {e}")
        code = 1
    finally:
        st = t.stats
        say(f"[teleop] 안전: 재동기 {st['resyncs']}, 바닥 정지 {st['floor_holds']}, 관절 한계 {st['clipped']}")
        hw.close(torque_off=rc.torque_off_on_exit)
        say("[teleop] " + ("토크 끔" if rc.torque_off_on_exit else "토크 유지"))
    return code


if __name__ == "__main__":
    sys.exit(main())
