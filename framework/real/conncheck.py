"""Connection check of the real setup, everything in one run (read-only: no torque change, nothing written to the
motors, cameras only opened and read).

    python -m framework.real.conncheck [--port /dev/ttyACM0] [--camera overview=/dev/video0] [--no-policy-load]

Steps (each one in its own thread with a timeout; a failure never stops the run; a step whose input is missing is
SKIP with the reason):
   1 env          python, lerobot, dynamixel_sdk, cv2, torch + CUDA, user groups (dialout / video)
   2 config       configs/real.yaml loads, REQUIRED keys, TODO keys, kinematics JSON, env config + home pose
   3 serial       /dev/serial/by-id, the configured port: exists, permissions, other processes holding it, opens
   4 motors       bus open (no handshake), ping ID 11-16 (model), raw position, torque, temperature, voltage, errors
   5 calibration  LeRobot calibration file vs the values in the motors (report only: nothing written); joints -> sim
                  rad -> TCP, distance to the home pose
   6 cameras      /dev/v4l/by-id, /dev/video*, each configured camera: open, actual size and fps, frame PNG
   7 perception   HSV cube / bowl detection on each frame (overlay + mask PNG)
   8 projection   calibration.overview K / T_world_cam drawn on the overview frame (SKIP without K / T)
   9 checkpoints  the 4 ACT checkpoints exist and load (GPU when available)

Results (overwritten every run): outputs/connection_check/ summary.txt (table), summary.json, steps/NN_<step>.log,
images/*.png. Exit code 0 = no FAIL, 1 = some FAIL,
130 = interrupted. The TUI ('연결 확인') shows the progress from the '[stats] {json}' lines."""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .. import ROOT  # noqa: F401  (sys.path for main/)
from .config import RealConfigError, env_config, load_real_config

OUT_ROOT = ROOT / "outputs" / "connection_check"
RANK = {"PASS": 0, "SKIP": 1, "WARN": 2, "FAIL": 3}
MOTOR_IDS = {"shoulder_pan": 11, "shoulder_lift": 12, "elbow_flex": 13, "wrist_flex": 14, "wrist_roll": 15,
             "gripper": 16}


def rel(p) -> str:
    """Path relative to the repo (or ~) for the report."""
    p = Path(p)
    for base, tag in ((ROOT, ""), (Path.home(), "~/")):
        try:
            return tag + str(p.resolve().relative_to(base.resolve()))
        except (ValueError, OSError):
            continue
    return str(p)


# ====================================================================== output routing (per step log)
class _Router(io.TextIOBase):
    """sys.stdout / sys.stderr while the check runs: text written by a step's thread goes to that step's log (and,
    indented, to the real stdout = the TUI log); anything else goes straight through."""

    def __init__(self, real):
        self.real, self.bufs = real, {}

    def write(self, s):
        buf = self.bufs.get(threading.get_ident())
        if buf is None:
            self.real.write(s)
        else:
            buf.write(s)
            for line in s.splitlines():
                if line.strip():
                    self.real.write(f"      │ {line}\n")
        return len(s)

    def flush(self):
        self.real.flush()


class Step:
    def __init__(self, n, key, title, fn, timeout):
        self.n, self.key, self.title, self.fn, self.timeout = n, key, title, fn, timeout
        self.rows, self.status, self.dt, self.reason, self.log = [], None, 0.0, "", io.StringIO()

    def row(self, name, status, detail=""):
        self.rows.append({"name": name, "status": status, "detail": str(detail)})
        mark = {"PASS": "✓", "FAIL": "✗", "WARN": "!", "SKIP": "-"}[status]
        print(f"[{status}] {mark} {name}: {detail}")

    def skip(self, reason):
        raise _Skip(reason)

    def summary(self) -> str:
        bad = [r for r in self.rows if r["status"] in ("FAIL", "WARN")]
        if self.reason:
            return self.reason
        if bad:
            return "; ".join(f"{r['name']}: {r['detail']}" for r in bad[:3])[:300]
        return "; ".join(r["detail"] for r in self.rows[:2] if r["detail"])[:300]

    def to_dict(self):
        return {"n": self.n, "key": self.key, "title": self.title, "status": self.status, "dt": round(self.dt, 2),
                "reason": self.reason, "rows": self.rows}


class _Skip(Exception):
    pass


class Check:
    def __init__(self, args):
        self.args = args
        self.t0 = time.time()
        self.out = Path(args.out_root)                  # overwritten every run (no per-run folders)
        if self.out.is_dir() and (self.out.resolve() == OUT_ROOT.resolve() or (self.out / "summary.json").exists()):
            import shutil
            for p in self.out.iterdir():
                shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
        (self.out / "steps").mkdir(parents=True, exist_ok=True)
        (self.out / "images").mkdir(parents=True, exist_ok=True)
        self.rc = self.cfg = self.robot = None
        self.mods, self.frames, self.port_ok, self.bus_ok = {}, {}, False, False
        self.cleanup = []
        self.steps = [Step(i + 1, k, t, getattr(self, f"s_{k}"), to) for i, (k, t, to) in enumerate([
            ("env", "환경", 90), ("config", "설정", 30), ("serial", "시리얼", 15), ("motors", "모터 버스", 30),
            ("calibration", "캘리브레이션", 20), ("cameras", "카메라", 60), ("perception", "인식(HSV)", 60),
            ("projection", "보정 투영", 20), ("checkpoints", "체크포인트", 600)])]
        self.current = None

    # ------------------------------------------------------------------ running
    def stats(self):
        st = [{"n": s.n, "title": s.title, "status": s.status or ("RUN" if s is self.current else ""),
               "dt": round(s.dt, 1), "detail": s.summary() if s.status else ""} for s in self.steps]
        print("[stats] " + json.dumps({"type": "conncheck", "dir": rel(self.out), "steps": st,
                                       "done": all(s.status for s in self.steps)}, ensure_ascii=False), flush=True)

    def run(self) -> int:
        router = _Router(sys.stdout)
        old = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = router
        code = 0
        try:
            print(f"[check] 연결 확인 시작: 결과 폴더 {rel(self.out)} (읽기 전용: 토크·모터 값 안 바꿈)", flush=True)
            for s in self.steps:
                self.current = s
                self.stats()
                print(f"[check] ▶ {s.n}/{len(self.steps)} {s.title}", flush=True)
                self._run_step(s, router)
                mark = {"PASS": "✓", "FAIL": "✗", "WARN": "!", "SKIP": "-"}[s.status]
                print(f"[check] {mark} {s.n} {s.title}: {s.status} ({s.dt:.1f} s) {s.summary()}", flush=True)
            self.current = None
        except KeyboardInterrupt:
            print("\n[check] 중단 (Ctrl-C): 남은 단계는 SKIP", flush=True)
            for s in self.steps:
                if not s.status:
                    s.status, s.reason = "SKIP", "중단됨"
            code = 130
        finally:
            for f in reversed(self.cleanup):
                try:
                    f()
                except Exception:                                # noqa: BLE001
                    pass
            sys.stdout, sys.stderr = old
            self.write()
            self.stats()
        fails = [s for s in self.steps if s.status == "FAIL"]
        print(f"[check] 끝: PASS {sum(s.status == 'PASS' for s in self.steps)} · WARN "
              f"{sum(s.status == 'WARN' for s in self.steps)} · FAIL {len(fails)} · SKIP "
              f"{sum(s.status == 'SKIP' for s in self.steps)}  ({time.time() - self.t0:.0f} s)")
        print(f"[check] 결과: {rel(self.out)}/summary.txt", flush=True)
        return code or (1 if fails else 0)

    def _run_step(self, s: Step, router):
        box = {}

        def target():
            router.bufs[threading.get_ident()] = s.log
            try:
                s.fn(s)
            except _Skip as e:
                box["skip"] = str(e)
            except BaseException as e:                           # noqa: BLE001
                box["err"] = e
                s.log.write(traceback.format_exc())
            finally:
                router.bufs.pop(threading.get_ident(), None)

        t0 = time.time()
        th = threading.Thread(target=target, daemon=True, name=f"check-{s.key}")
        th.start()
        th.join(s.timeout)
        s.dt = time.time() - t0
        if th.is_alive():
            s.rows.append({"name": "시간 초과", "status": "FAIL", "detail": f"{s.timeout} s 안에 끝나지 않음 (멈춘 장치?)"})
            s.reason = f"시간 초과 ({s.timeout} s)"
            s.timed_out = True
        elif "skip" in box:
            s.status, s.reason = "SKIP", box["skip"]
        elif "err" in box:
            e = box["err"]
            s.rows.append({"name": "예외", "status": "FAIL", "detail": f"{type(e).__name__}: {e}"})
        if s.status is None:
            s.status = max((r["status"] for r in s.rows), key=RANK.get, default="PASS")
            if s.status == "SKIP" and any(r["status"] == "PASS" for r in s.rows):
                s.status = "PASS"
        (self.out / "steps" / f"{s.n:02d}_{s.key}.log").write_text(
            f"# {s.n} {s.title}: {s.status} ({s.dt:.1f} s) {s.reason}\n"
            + "".join(f"[{r['status']}] {r['name']}: {r['detail']}\n" for r in s.rows)
            + "\n# 출력\n" + s.log.getvalue(), encoding="utf-8")

    def write(self):
        lines = [f"연결 확인 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.t0))}   결과 폴더 {rel(self.out)}",
                 f"설정 {rel(self.rc.path) if self.rc else '-'}   포트 {self.rc.port if self.rc else '-'}   (읽기 전용)", ""]
        lines.append(f"{'#':>2}  {'단계':<12} {'결과':<5} {'시간':>6}  내용")
        for s in self.steps:
            lines.append(f"{s.n:>2}  {_pad(s.title, 12)} {s.status or '-':<5} {s.dt:5.1f}s  {s.summary()}")
            for r in s.rows:
                lines.append(f"      {r['status']:<4} {_pad(r['name'], 22)} {r['detail']}")
        lines += ["", "PASS = 정상, WARN = 확인 필요(동작은 가능), FAIL = 고쳐야 함, SKIP = 앞 단계 결과가 없어 건너뜀",
                  "단계별 자세한 출력: steps/NN_<단계>.log   이미지: images/"]
        (self.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.out / "summary.json").write_text(json.dumps(
            {"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.t0)), "dir": rel(self.out),
             "config": rel(self.rc.path) if self.rc else None, "port": self.rc.port if self.rc else None,
             "ok": not any(s.status == "FAIL" for s in self.steps), "steps": [s.to_dict() for s in self.steps]},
            indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    def _save(self, name, rgb):
        import cv2
        p = self.out / "images" / name
        cv2.imwrite(str(p), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR) if np.ndim(rgb) == 3 else
                    np.asarray(rgb))
        return f"images/{name}"

    # ------------------------------------------------------------------ 1 env
    def s_env(self, s: Step):
        s.row("python", "PASS", f"{sys.version.split()[0]} ({rel(sys.executable)})")
        for mod, attr in (("lerobot", None), ("dynamixel_sdk", None), ("cv2", "__version__"), ("torch", "__version__"),
                          ("yaml", "__version__")):
            try:
                m = __import__(mod)
                self.mods[mod] = m
                ver = getattr(m, attr or "__version__", None)
                if mod == "lerobot" and ver is None:
                    from importlib.metadata import version
                    ver = version("lerobot")
                s.row(mod, "PASS", f"{ver or 'ok'}")
            except Exception as e:                               # noqa: BLE001
                s.row(mod, "FAIL" if mod != "torch" or not self.args.no_policy_load else "WARN",
                      f"import 실패: {type(e).__name__}: {e}")
        t = self.mods.get("torch")
        if t is not None:
            if t.cuda.is_available():
                s.row("CUDA", "PASS", f"{t.cuda.get_device_name(0)} (장치 {t.cuda.device_count()}개)")
            else:
                s.row("CUDA", "WARN", "GPU 없음: 정책이 CPU로 돌아 느릴 수 있어요")
        if os.getuid() == 0:
            s.row("사용자 그룹", "PASS", "root (장치 권한 문제 없음)")
        else:
            import grp
            names = set()
            for g in os.getgroups():
                try:
                    names.add(grp.getgrgid(g).gr_name)
                except KeyError:
                    pass
            miss = [g for g in ("dialout", "video") if g not in names]
            s.row("사용자 그룹", "WARN" if miss else "PASS",
                  f"{' '.join(sorted(n for n in names if n in ('dialout', 'video', 'plugdev', 'docker')))}"
                  + (f"; 없음: {', '.join(miss)} (시리얼/카메라 권한은 3·6단계에서 실제로 확인)" if miss else ""))

    # ------------------------------------------------------------------ 2 config
    def s_config(self, s: Step):
        try:
            rc = load_real_config(self.args.real_config)
        except RealConfigError as e:
            s.row("real.yaml", "FAIL", str(e))
            return
        if self.args.port:
            rc.port = self.args.port
        for kv in self.args.camera or []:
            name, _, path = kv.partition("=")
            rc.cameras.setdefault(name, {})["index_or_path"] = int(path) if path.isdigit() else path
        self.rc = rc
        s.row("real.yaml", "PASS", rel(rc.path) + (f" (포트 → {rc.port})" if self.args.port else ""))
        miss = rc.missing()
        s.row("REQUIRED 값", "FAIL" if miss else "PASS",
              ("비어 있음: " + ", ".join(miss) + " (실물 구동 전에 채워야 함)") if miss else "모두 있음")
        try:
            rc.validate("sim")
            s.row("값 검사", "PASS", "sign ±1, 관절 한계, 속도 > 0")
        except RealConfigError as e:
            s.row("값 검사", "FAIL", str(e))
        todo = []
        import re
        for line in rc.path.read_text().splitlines():
            m = re.match(r"\s*([A-Za-z_]+):\s*([^#]*?)\s*#.*\bTODO\b", line)
            if m:
                v = m.group(2) or "…"
                todo.append(f"{m.group(1)}={v if len(v) <= 24 else v[:22] + '…'}")
        s.row("TODO 값", "WARN" if todo else "PASS",
              ("실측 확인 필요: " + "; ".join(todo)) if todo else "없음")
        s.row("홈 속도·안전", "PASS", f"home_speed {rc.home_speed}, max_joint_vel {rc.max_joint_vel} rad/s, "
                                  f"tcp_z_min {rc.tcp_z_min} m, torque_off_on_exit {rc.torque_off_on_exit}, "
                                  f"allow_factory_calibration {rc.allow_factory_calibration}")
        try:
            from .kinematics import NumpyKinematics
            kin = NumpyKinematics.load(rc.kinematics, np.c_[rc.joint_min, rc.joint_max])
            self.kin = kin
            s.row("kinematics", "PASS", f"{rel(rc.kinematics)} (관절 {len(kin.lo)}개)")
        except Exception as e:                                   # noqa: BLE001
            s.row("kinematics", "FAIL", f"{rel(rc.kinematics)}: {type(e).__name__}: {e}")
        try:
            cfg = env_config(rc)
            self.cfg = cfg
            from sim.robots import get_robot
            home = cfg.robot.home_q if cfg.robot.home_q is not None else get_robot(cfg.robot.name).home_q
            self.home = np.asarray(home, float)
            tcp = ""
            if getattr(self, "kin", None) is not None:
                tcp = f", TCP {np.round(self.kin.fk(self.home)[0] * 1000).astype(int).tolist()} mm"
            s.row("env 설정", "PASS", f"제어 {cfg.sim.control_hz} Hz, 색 {list(cfg.cubes.colors)}, 홈 "
                                    f"{np.round(np.rad2deg(self.home), 1).tolist()} deg{tcp}")
        except Exception as e:                                   # noqa: BLE001
            s.row("env 설정", "FAIL", f"{type(e).__name__}: {e}")
        cams = ", ".join(f"{k}={v.get('index_or_path')} {v.get('width')}x{v.get('height')}@{v.get('fps')}"
                         for k, v in rc.cameras.items())
        s.row("카메라 설정", "PASS" if rc.cameras else "FAIL", cams or "cameras: 비어 있음")

    # ------------------------------------------------------------------ 3 serial
    def s_serial(self, s: Step):
        byid = sorted(glob.glob("/dev/serial/by-id/*"))
        s.row("/dev/serial/by-id", "PASS" if byid else "WARN",
              "; ".join(f"{Path(p).name} → {os.path.realpath(p)}" for p in byid) or "없음 (USB 시리얼 장치가 안 보임)")
        acm = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
        s.row("/dev/ttyACM*·USB*", "PASS" if acm else "WARN", ", ".join(acm) or "없음")
        if self.rc is None:
            s.skip("설정(real.yaml)을 읽지 못함")
        port = self.rc.port
        if not port:
            s.row("설정 포트", "FAIL", "hardware.port 가 비어 있음")
            return
        if not os.path.exists(port):
            s.row("설정 포트", "FAIL", f"{port} 없음: 전원 / USB 케이블 / docker devices 확인"
                  + (f" (보이는 포트: {', '.join(acm)})" if acm else ""))
            return
        real = os.path.realpath(port)
        s.row("설정 포트", "PASS", port + (f" → {real}" if real != port else ""))
        rw = os.access(port, os.R_OK | os.W_OK)
        st = os.stat(port)
        try:
            import grp
            gname = grp.getgrgid(st.st_gid).gr_name
        except (KeyError, ImportError):
            gname = str(st.st_gid)
        s.row("권한", "PASS" if rw else "FAIL", f"{oct(st.st_mode & 0o777)} 그룹 {gname}"
              + ("" if rw else f": 읽기/쓰기 불가 (사용자를 {gname} 그룹에 추가)"))
        from ..procs import holders
        hs = holders(port)
        if hs:
            s.row("사용 중", "FAIL", "; ".join(f"PID {h['pid']} {h['cmd'][:80]}" for h in hs)
                  + " → 그 프로그램을 끝낸 뒤 다시 확인 (모터 단계 SKIP)")
            return
        s.row("사용 중", "PASS", "다른 프로세스 없음")
        try:
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            os.close(fd)
            s.row("열기", "PASS", "열고 닫음")
            self.port_ok = True
        except OSError as e:
            s.row("열기", "FAIL", f"{e}")

    # ------------------------------------------------------------------ 4 motors
    def s_motors(self, s: Step):
        if not self.port_ok:
            s.skip("시리얼 포트를 열 수 없음 (3단계)")
        if "lerobot" not in self.mods or "dynamixel_sdk" not in self.mods:
            s.skip("lerobot / dynamixel_sdk import 실패 (1단계)")
        from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig
        rc = self.rc
        robot = OmxFollower(OmxFollowerConfig(port=rc.port, id=rc.robot_id, use_degrees=True,
                                              disable_torque_on_disconnect=False))
        bus = robot.bus
        bus.connect(handshake=False)                  # port only; every motor is pinged below (read-only)
        self.robot = robot
        self.cleanup.append(lambda: bus.disconnect(disable_torque=False))
        s.row("버스 열기", "PASS", f"{rc.port} @ {getattr(bus.port_handler, 'baudrate', '?')} bps")
        found = {}
        for name, m in bus.motors.items():
            model = bus.ping(name, num_retry=2)
            want = bus.model_number_table.get(m.model)
            if model is None:
                s.row(f"ID {m.id} {name}", "FAIL", f"응답 없음 ({m.model} 기대)")
            elif want is not None and model != want:
                s.row(f"ID {m.id} {name}", "FAIL", f"모델 번호 {model} ≠ {m.model}({want})")
            else:
                found[name] = m
        if len(found) < len(bus.motors):
            try:
                ids = bus.broadcast_ping(num_retry=1) or {}
                s.row("broadcast ping", "WARN", f"이 속도에서 응답한 ID: {sorted(ids) or '없음'}"
                      + " (ID / 통신 속도 / 전원(12V) / 케이블 데이지 체인 확인)")
            except Exception as e:                               # noqa: BLE001
                s.row("broadcast ping", "WARN", f"실패: {e}")
        self.found = found
        for name, m in found.items():
            v = {}
            for reg in ("Present_Position", "Torque_Enable", "Present_Temperature", "Present_Input_Voltage",
                        "Hardware_Error_Status", "Present_Current"):
                try:
                    v[reg] = bus.read(reg, name, normalize=False)
                except Exception as e:                           # noqa: BLE001
                    v[reg] = None
                    print(f"{name} {reg}: {e}")
            temp, volt, err = v["Present_Temperature"], v["Present_Input_Voltage"], v["Hardware_Error_Status"]
            st = "PASS"
            notes = []
            if err:
                st = "FAIL"
                notes.append(f"하드웨어 오류 0x{int(err):02x} ({_hw_err(err)}) → 전원을 껐다 켜야 풀림")
            if temp is not None and temp >= 70:
                st = "FAIL"
                notes.append("과열")
            elif temp is not None and temp >= 60:
                st = max(st, "WARN", key=RANK.get)
                notes.append("온도 높음")
            if None in (v["Present_Position"], temp, volt):
                st = max(st, "WARN", key=RANK.get)
                notes.append("일부 값 못 읽음")
            s.row(f"ID {m.id} {name}", st,
                  f"{m.model} 위치 {v['Present_Position']} (raw) 토크 {_onoff(v['Torque_Enable'])} "
                  f"{temp if temp is not None else '?'}°C {volt / 10 if volt is not None else '?'}V "
                  f"전류 {v['Present_Current']} 오류 {err}" + (f" — {', '.join(notes)}" if notes else ""))
        self.bus_ok = bool(found)
        if found:
            s.row("응답", "PASS" if len(found) == len(bus.motors) else "FAIL",
                  f"{len(found)}/{len(bus.motors)} 모터 응답")

    # ------------------------------------------------------------------ 5 calibration
    def s_calibration(self, s: Step):
        if self.robot is None:
            s.skip("모터 버스를 열지 못함 (4단계)")
        robot, bus, rc = self.robot, self.robot.bus, self.rc
        f = robot.calibration_fpath
        if f.is_file():
            s.row("파일", "PASS", rel(f))
        else:
            s.row("파일", "WARN", f"{rel(f)} 없음" + (" → 실물 구동 시작 때 LeRobot 공장 기본값을 모터에 씀 "
                                                      "(allow_factory_calibration: true)" if rc.allow_factory_calibration
                                                      else " → 실물 구동이 시작되지 않음 (allow_factory_calibration: false)"))
        if not getattr(self, "found", None):
            s.skip("응답한 모터 없음")
        mism = 0
        for name, m in self.found.items():
            try:
                mv = {k: int(bus.read(reg, name, normalize=False)) for k, reg in
                      (("homing_offset", "Homing_Offset"), ("range_min", "Min_Position_Limit"),
                       ("range_max", "Max_Position_Limit"), ("drive_mode", "Drive_Mode"))}
            except Exception as e:                               # noqa: BLE001
                s.row(name, "FAIL", f"값 읽기 실패: {e}")
                continue
            fc = robot.calibration.get(name)
            if fc is None:
                s.row(name, "WARN", f"모터 {mv} (파일에 없음)")
                continue
            fv = {"homing_offset": fc.homing_offset, "range_min": fc.range_min, "range_max": fc.range_max,
                  "drive_mode": fc.drive_mode}
            diff = {k: (fv[k], mv[k]) for k in fv if fv[k] != mv[k]}
            if diff:
                mism += 1
                s.row(name, "FAIL", "불일치 " + ", ".join(f"{k} 파일 {a} ≠ 모터 {b}" for k, (a, b) in diff.items()))
            else:
                s.row(name, "PASS", f"일치 (offset {mv['homing_offset']}, 범위 {mv['range_min']}..{mv['range_max']})")
        if mism:
            s.row("판정", "FAIL", f"{mism}개 모터 불일치: 실물 구동은 "
                  + ("시작 때 공장 기본값을 모터에 씀 (여기서는 쓰지 않음)" if rc.allow_factory_calibration else
                     "시작하지 않음 (allow_factory_calibration: false)"))
        if f.is_file() and not mism and len(self.found) == len(bus.motors):
            bus.calibration = robot.calibration
            try:
                pos = {n: bus.read("Present_Position", n) for n in rc.joint_names + ["gripper"]}
                deg = np.array([pos[n] for n in rc.joint_names], float)
                q = rc.deg_to_q(deg)
                msg = f"LeRobot {np.round(deg, 1).tolist()} deg, 그리퍼 {pos['gripper']:.1f}% → sim {np.round(q, 3).tolist()} rad"
                if getattr(self, "kin", None) is not None:
                    msg += f", TCP {np.round(self.kin.fk(q)[0] * 1000).astype(int).tolist()} mm"
                s.row("현재 자세", "PASS", msg)
                if getattr(self, "home", None) is not None:
                    d = np.rad2deg(np.abs(q - self.home))
                    s.row("홈까지", "PASS" if d.max() < 10 else "WARN",
                          f"관절 차이 {np.round(d, 1).tolist()} deg (최대 {d.max():.1f}°)"
                          + ("" if d.max() < 10 else " — 손으로 홈 자세에 두었다면 joints.sign / offset 확인"))
            except Exception as e:                               # noqa: BLE001
                s.row("현재 자세", "WARN", f"읽기 실패: {e}")

    # ------------------------------------------------------------------ 6 cameras
    def s_cameras(self, s: Step):
        from ..procs import holders
        from . import vdev
        ns = vdev.nodes()
        cams = [x for x in ns if x["capture"]]
        meta = [x for x in ns if not x["capture"]]             # not an error: each UVC camera has one
        s.row("영상 카메라", "PASS" if cams else "WARN",
              ("; ".join(vdev.describe(x) + f" → 고정 이름 {x['stable']} ({x['stable_why']})"
                         + (f" [사용 중 PID {','.join(str(h['pid']) for h in hs)}]" if (hs := holders(x["dev"])) else "")
                         for x in cams) or "없음")
              + (f" · 목록 제외: {', '.join(x['dev'] for x in meta)} ({vdev.META_NOTE})" if meta else ""))
        if self.rc is None:
            s.skip("설정(real.yaml)을 읽지 못함")
        if "cv2" not in self.mods:
            s.skip("cv2 import 실패")
        good = {}
        for name, c in self.rc.cameras.items():
            x = vdev.find(c.get("index_or_path"), ns)
            if x is not None and not x["capture"]:
                s.row(name, "FAIL", f"{c.get('index_or_path')}: {vdev.META_NOTE} ({x['why_meta']}). 같은 카메라의 "
                                    f"video-index0 쪽을 쓰세요 (Config › 카메라 지정)")
                continue
            res = {}
            router = sys.stdout
            parent_buf = router.bufs.get(threading.get_ident()) if isinstance(router, _Router) else None

            def run(name=name, c=c, res=res):
                if parent_buf is not None:
                    router.bufs[threading.get_ident()] = parent_buf
                self._camera(name, c, res)

            th = threading.Thread(target=run, daemon=True)
            th.start()
            th.join(20)
            if th.is_alive():
                s.row(name, "FAIL", f"{c.get('index_or_path')}: 20 s 안에 열리지/읽히지 않음")
            elif "err" in res:
                s.row(name, "FAIL", f"{c.get('index_or_path')}: {res['err']}")
            else:
                want = (c.get("width"), c.get("height"))
                got = res["size"]
                st = "PASS" if (None in want or tuple(want) == got) else "WARN"
                fps_ok = res["fps"] >= 0.9 * float(c.get("fps") or 30)
                if not fps_ok:
                    res["via"] += ("; fps 미달: 어두우면 노출이 길어져 fps가 떨어져요 → 조명을 밝게 / auto exposure "
                                   "(v4l2-ctl -c auto_exposure=…) 확인")
                st = st if fps_ok else max(st, "WARN", key=RANK.get)
                if "lerobot_err" in res:
                    st = "FAIL"
                if "lerobot_err" not in res:
                    good[name] = c
                if x is not None and str(c.get("index_or_path")) != x["stable"]:
                    res["via"] += f"; 고정 이름 아님 → {x['stable']} 권장 (Config)"
                s.row(name, st, f"{c.get('index_or_path')} → {got[0]}x{got[1]} (설정 {want[0]}x{want[1]}), "
                                f"{res['fps']:.1f} fps (설정 {c.get('fps')}), {res['via']}, 저장 {res['png']}"
                      + (f" — LeRobot으로는 실패: {res['lerobot_err']} (실물 구동은 LeRobot을 씀: 크기/fps/fourcc 설정 확인)"
                         if "lerobot_err" in res else ""))

        if len(good) >= 2:                                     # the run opens both: one USB2 bus is often too little
            import gc
            gc.collect()                                       # every capture of the checks above is released
            time.sleep(0.5)
            N = 20
            paths = {n: c.get("index_or_path") for n, c in good.items()}
            c0 = next(iter(good.values()))
            r = vdev.open_together(paths, N, int(c0.get("width") or 640), int(c0.get("height") or 480),
                                   c0.get("fourcc") or "", timeout=10.0)
            ok, line = vdev.together_report(paths, r, N, ns)
            s.row("동시 열기", "PASS" if ok else "FAIL", line)

    def _camera(self, name, c, res):  # noqa: C901
        """LeRobot OpenCVCamera (what the run uses); if that fails, plain cv2.VideoCapture tells "device dead" from
        "LeRobot settings (size / fps / fourcc) not accepted"."""
        src = c.get("index_or_path")
        img = None
        if "lerobot" in self.mods:
            try:
                from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
                cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=src, fps=c.get("fps", 30), width=c.get("width"),
                                                      height=c.get("height"),
                                                      **({"fourcc": c["fourcc"]} if c.get("fourcc") else {})))
                try:
                    cam.connect()
                except Exception:
                    _release(cam)                              # LeRobot keeps the capture open when settings fail
                    raise
                try:
                    img = cam.read()
                    t0, n = time.time(), 0
                    while time.time() - t0 < 1.5:
                        img = cam.read()
                        n += 1
                    fps = n / (time.time() - t0)
                finally:
                    try:
                        cam.disconnect()
                    except Exception:                      # noqa: BLE001
                        _release(cam)
                via = "LeRobot OpenCVCamera"
            except Exception as e:                               # noqa: BLE001
                res["lerobot_err"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:200]
                img = None
        if img is None:
            try:
                import cv2
                cap = cv2.VideoCapture(src)
                if not cap.isOpened():
                    raise RuntimeError("cv2.VideoCapture 로도 열리지 않음")
                try:
                    ok, bgr = cap.read()
                    if not ok:
                        raise RuntimeError("cv2.VideoCapture: 프레임 읽기 실패")
                    t0, n, good = time.time(), 0, bgr
                    while time.time() - t0 < 1.5:
                        ok, bgr = cap.read()
                        n += ok
                        good = bgr if ok else good
                    fps = n / (time.time() - t0)
                    img = cv2.cvtColor(good, cv2.COLOR_BGR2RGB)
                finally:
                    cap.release()
                via = "cv2.VideoCapture (기본 설정)"
            except Exception as e:                               # noqa: BLE001
                res["err"] = (f"LeRobot: {res['lerobot_err']}; " if "lerobot_err" in res else "") + \
                    f"{type(e).__name__}: {e}".replace("\n", " ")[:200]
                return
        img = np.asarray(img)
        self.frames[name] = img
        res.update(size=(img.shape[1], img.shape[0]), fps=fps, via=via, png=self._save(f"{name}.png", img))

    # ------------------------------------------------------------------ 7 perception
    def s_perception(self, s: Step):
        if self.cfg is None:
            s.skip("env 설정을 읽지 못함 (2단계)")
        if not self.frames:
            s.skip("카메라 프레임 없음 (6단계)")
        from ..real_check import hsv_overlay
        for name, img in self.frames.items():
            over, rep = hsv_overlay(img, self.cfg, wrist=name != "overview")
            mask = np.zeros(img.shape[:2], np.uint8)
            mask[np.any(over != img, axis=2)] = 255
            p1 = self._save(f"{name}_hsv_overlay.png", over)
            p2 = self._save(f"{name}_hsv_mask.png", mask)
            cubes = {c: v["n"] for c, v in rep.items() if c != "bowl"}
            bowl = rep.get("bowl", {})
            n = sum(cubes.values())
            st = "PASS" if n else "WARN"
            if name == "overview" and not bowl.get("n"):
                st = "WARN"
            s.row(name, st, "큐브 " + (", ".join(f"{c} {k}" for c, k in cubes.items() if k) or "0개")
                  + f"; 그릇 {bowl.get('n', bowl.get('error', '?'))}; {p1}, {p2}"
                  + ("" if n else " — 큐브가 없거나 HSV 범위가 조명과 안 맞음 (env.perception.hsv)"))
            for c, v in rep.items():
                print(f"{name} {c}: {v}")

    # ------------------------------------------------------------------ 8 projection
    def s_projection(self, s: Step):
        if self.rc is None or self.cfg is None:
            s.skip("설정을 읽지 못함 (2단계)")
        if self.rc.overview.K is None or self.rc.overview.T is None:
            s.skip("calibration.overview.K / T_world_cam 없음 (real_check --calib-intrinsics / --calib-extrinsics)")
        if "overview" not in self.frames:
            s.skip("overview 프레임 없음 (6단계)")
        from ..real_check import projection_overlay
        img = self.frames["overview"]
        p = self._save("overview_projection.png", projection_overlay(self.rc, self.cfg, img))
        T = self.rc.overview.T
        cam = -T[:3, :3].T @ T[:3, 3]
        s.row("투영", "PASS", f"{p} (초록/빨강 원 = 닿는 반경, 십자 = 베이스: 실물과 겹치는지 눈으로 확인); "
                            f"카메라 위치 {np.round(cam, 3).tolist()} m")

    # ------------------------------------------------------------------ 9 checkpoints
    def s_checkpoints(self, s: Step):
        import policies as P
        paths = {"grasp": P.GRASP_CKPT, "place": P.PLACE_CKPT, "mv-to-cube": P.MV_TO_CUBE_CKPT,
                 "mv-to-bowl": P.MV_TO_BOWL_CKPT}
        ok = {}
        for k, p in paths.items():
            if P._ckpt_ok(p):
                ok[k] = p
                s.row(f"{k} 파일", "PASS", rel(p))
            else:
                s.row(f"{k} 파일", "FAIL", f"{rel(p)}: config.json + *.safetensors 없음")
        if self.args.no_policy_load:
            s.row("로드", "SKIP", "--no-policy-load")
            return
        if "torch" not in self.mods or "lerobot" not in self.mods:
            s.skip("torch / lerobot import 실패 (1단계): 로드 확인 못 함")
        torch = self.mods["torch"]
        for k, p in ok.items():
            t0 = time.time()
            try:
                r = P.ACTPolicyRunner(p)
                dev = str(r.device)
                hw = r.image_hw
                del r
                s.row(f"{k} 로드", "PASS", f"{time.time() - t0:.1f} s, {dev}, 이미지 {hw}")
            except Exception as e:                               # noqa: BLE001
                s.row(f"{k} 로드", "FAIL", f"{type(e).__name__}: {e}"[:300])
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def _release(cam):
    """Close a LeRobot OpenCVCamera whatever state connect() left it in."""
    try:
        if getattr(cam, "thread", None) is not None:
            cam._stop_read_thread()
    except Exception:                                            # noqa: BLE001
        pass
    vc = getattr(cam, "videocapture", None)
    if vc is not None:
        try:
            vc.release()
        except Exception:                                        # noqa: BLE001
            pass
        cam.videocapture = None


def _onoff(v):
    return {1: "켬", 0: "끔"}.get(v, "?")


def _hw_err(v) -> str:
    bits = {0: "입력 전압", 2: "과열", 3: "엔코더", 4: "충격", 5: "과부하"}
    return ", ".join(t for b, t in bits.items() if int(v) >> b & 1) or "알 수 없음"


def _pad(s: str, n: int) -> str:
    import unicodedata
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return s + " " * max(0, n - w)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m framework.real.conncheck", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-config", default=None)
    ap.add_argument("--port", default=None, help="serial port instead of hardware.port")
    ap.add_argument("--camera", action="append", metavar="NAME=PATH", help="camera device instead of the config's")
    ap.add_argument("--no-policy-load", action="store_true", help="checkpoints: files only (no torch load)")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args(argv)
    return Check(args).run()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)                      # a step that timed out may still hold a thread (a hung device read)
