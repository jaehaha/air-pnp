"""Child-process management shared by the web launcher (framework.launcher) and the SSH TUI (framework.tui).

Each job is one child in its own process group: merged stdout/stderr ring buffer, the port it announces
(localhost:N in its output), its stdin for REPL commands, live_mask '[stats] {json}' lines parsed into Job.stats.
stop(): 'q' on stdin when a REPL sits at its prompt, else SIGINT -> SIGTERM -> SIGKILL to the group.
Devices: /dev/video* (+ /sys names) and serial ports, with the processes that hold them (never killed).
build(kind, options): validated argv for sim / mask / check / real (--dry-run) / real_run (the real robot: only the
TUI offers it, behind a typed 'yes'; stop = SIGINT first, see Job.interrupt / Job._stop_real_run) / motor_check and
teleop (framework.real.teleop: read-only connection check; keyboard jog + home, TUI only, teleop behind 'yes') /
conncheck (framework.real.conncheck: every check in one read-only run) / stage (framework.real.stage: one stage of
the real pipeline; moving stages behind 'yes' in the TUI, stopped like real_run)."""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PY = os.environ.get("AIR_PNP_PY") or sys.executable          # tools without MuJoCo (live_mask, real_check)
RESOLUTIONS = ["640x480", "800x600", "1280x720", "1280x960"]
COLORS = ["all", "red", "orange", "yellow", "green", "blue", "purple", "bowl"]
SIM_CAMERAS = ["overview", "topdown", "wrist", "free"]
CHECK_ACTIONS = ["motors", "cameras", "hsv", "projection"]
BACKENDS = ["omx", "sim", "fake"]
CUBE_COLORS = ["red", "orange", "yellow", "green", "blue", "purple"]
STAGES = ["perceive", "choose", "home", "gripper_open", "gripper_close", "mv_to_cube", "grasp", "verify", "mv_to_bowl", "place",
          "pipeline"]                                # = framework.real.stage.STAGES (no import: that pulls in numpy)
MOVING_STAGES = set(STAGES) - {"perceive", "choose"}
INTERRUPT_FIRST = {"real_run", "stage"}             # stop = SIGINT first (hold the pose), questions answered 'n'
PORT_RE = re.compile(r"(?:localhost|127\.0\.0\.1):(\d{2,5})")
LOG_LINES = 2000                                   # long tracebacks stay whole
TELEOP_PARAMS = {"jog_speed": (0.05, 3.0), "home_speed": (0.05, 3.0), "step_deg": (0.5, 15.0), "step_mm": (1.0, 50.0)}
QUIT_FIRST = {"sim": 6.0, "real": 15.0}            # REPL kinds: seconds to wait after 'q' when idle at the prompt


def restore_sigint():
    """Started in the background (`cmd &`) SIGINT is inherited as ignored and exec keeps "ignored": restore it so
    the children's own Ctrl-C handling (hold pose, close camera) works when stop() sends SIGINT."""
    signal.signal(signal.SIGINT, signal.default_int_handler)


# ====================================================================== processes
class LogBuffer(collections.deque):
    """Ring buffer that numbers its lines: line i of the buffer is absolute line `first + i` (scroll anchors in the
    TUI stay on the same text while new lines arrive and old ones fall off)."""

    def __init__(self, maxlen):
        super().__init__(maxlen=maxlen)
        self.total = 0                                   # lines ever appended

    def append(self, x):
        super().append(x)
        self.total += 1

    @property
    def first(self) -> int:
        return self.total - len(self)


class Job:
    """One child process (own process group), its merged stdout/stderr ring buffer and the port it announced."""

    def __init__(self, name: str, kind: str | None = None):
        self.name, self.kind, self.proc, self.cmd = name, kind or name, None, []
        self.stats, self.stats_t = None, 0.0             # last live_mask '[stats] {json}' (not kept in the log)
        self.log = LogBuffer(LOG_LINES)
        self.port, self.started, self.ended, self.rc, self.meta = None, None, None, None, {}
        self.partial, self._buf = "", b""                # unterminated last output (an input prompt)
        self.lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd: list[str], meta: dict | None = None, env: dict | None = None):
        with self.lock:
            if self.running:
                raise RuntimeError(f"{self.name}: 이미 실행 중 (PID {self.proc.pid})")
            self.log.clear()
            self.cmd, self.port, self.rc, self.ended, self.meta = cmd, None, None, None, meta or {}
            self.stats, self.partial = None, ""
            self.started = time.time()
            self.log.append("$ " + " ".join(cmd))
            e = dict(os.environ, PYTHONUNBUFFERED="1", **(env or {}))
            self.proc = subprocess.Popen(cmd, cwd=ROOT, env=e, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        self._buf = b""                                  # unterminated output; send() drops an answered prompt
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not chunk:
                break
            with self.lock:
                self._buf += chunk
                *lines, self._buf = re.split(rb"\r\n|\n|\r", self._buf)
                self.partial = self._buf.decode("utf-8", "replace")
            for ln in lines:
                self._line(ln.decode("utf-8", "replace"))
        if self._buf:
            self._line(self._buf.decode("utf-8", "replace"))
        rc = proc.wait()
        with self.lock:
            if proc is self.proc:
                self.rc, self.ended = rc, time.time()
                self.log.append(f"[launcher] 종료 코드 {rc}")

    def _line(self, s: str):
        if s.startswith("[stats] "):
            try:
                self.stats, self.stats_t = json.loads(s[8:]), time.time()
                return
            except json.JSONDecodeError:
                pass
        self.log.append(s)
        if self.port is None:
            m = PORT_RE.search(s)
            if m:
                self.port = int(m.group(1))

    def send(self, text: str, log: bool = True):
        if not self.running:
            raise RuntimeError(f"{self.name}: 실행 중이 아님")
        with self.lock:                                  # the prompt + answer become one log line
            if log:                                      # (log=False: teleop jog keys, one line per key repeat)
                self.log.append(f"{self.partial}{text}" if self.partial else f"> {text}")
            self.partial, self._buf = "", b""
        self.proc.stdin.write((text + "\n").encode())
        self.proc.stdin.flush()

    def interrupt(self) -> bool:
        """Emergency stop: SIGINT to the group now, nothing else (the real run holds its pose on Ctrl-C and then
        asks whether to go home; a second interrupt skips that and exits holding the pose)."""
        p = self.proc
        if p is None or p.poll() is not None:
            return False
        try:
            os.killpg(p.pid, signal.SIGINT)
        except ProcessLookupError:
            return False
        self.log.append("[tui] 정지: SIGINT 보냄 (Ctrl-C와 같음)")
        return True

    def _stop_real_run(self):
        """Unattended stop of the real run (TUI quit / SSH drop): SIGINT first (hold the pose), answer 'n' to
        "go home?" (never move without a person watching), then escalate. Also the stages (framework.real.stage)."""
        p = self.proc
        self.interrupt()

        def asking():
            return self.partial.rstrip().endswith(("[Y/n]", "[y/N]"))

        end = time.time() + 10
        while time.time() < end and p.poll() is None and not asking():
            time.sleep(0.1)
        if p.poll() is None and asking():
            try:
                self.send("n")
            except (OSError, RuntimeError):
                pass
        for sig, wait in ((None, 20.0), (signal.SIGINT, 5.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
            if sig is not None:
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    return
            try:
                p.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def stop(self, grace: float = 4.0):
        """Interactive tools (play REPL): 'q' on stdin first (clean exit: the real robot asks/goes home, saves logs);
        then SIGINT to the group (tools hold / clean up on Ctrl-C), then SIGTERM, then SIGKILL."""
        p = self.proc
        if p is None or p.poll() is not None:
            return
        if self.kind in INTERRUPT_FIRST:
            return self._stop_real_run()
        if self.kind in QUIT_FIRST and self.partial.rstrip().endswith(">"):     # idle at "색/명령> "
            try:
                self.send("q")
                p.wait(QUIT_FIRST[self.kind])
                return
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                pass
        for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                return
            try:
                p.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def status(self, tail: int = 80) -> dict:
        log = list(self.log)[-tail:] + ([self.partial] if self.partial and self.running else [])
        return {"name": self.name, "kind": self.kind, "running": self.running, "pid": self.proc.pid if self.proc else None,
                "rc": self.rc, "port": self.port, "cmd": " ".join(self.cmd), "started": self.started,
                "ended": self.ended, "meta": self.meta, "log": log}


def stop_all(jobs):
    """Stop every running job in parallel (each: q / SIGINT / SIGTERM / SIGKILL)."""
    threads = [threading.Thread(target=j.stop) for j in jobs if j.running]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def own_pids(jobs) -> set[int]:
    """PIDs of our children and their descendants (same process groups)."""
    groups = {j.proc.pid for j in jobs if j.running}
    out = set()
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if os.getpgid(int(d[6:])) in groups:
                out.add(int(d[6:]))
        except (ProcessLookupError, ValueError, PermissionError):
            pass
    return out


def holders(dev: str, jobs=()) -> list[dict]:
    """Processes that have `dev` open (only the ones /proc lets us see: this user's)."""
    try:
        target = os.path.realpath(dev)
    except OSError:
        return []
    mine, out = own_pids(jobs), []
    for d in glob.glob("/proc/[0-9]*"):
        pid = int(d[6:])
        if pid == os.getpid():
            continue
        try:
            for fd in os.listdir(f"{d}/fd"):
                try:
                    if os.readlink(f"{d}/fd/{fd}") == target:
                        cmd = Path(f"{d}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
                        out.append({"pid": pid, "cmd": cmd[:200], "launcher": pid in mine})
                        break
                except OSError:
                    continue
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    return out


def video_devices(jobs=()) -> list[dict]:
    devs = []
    for p in sorted(glob.glob("/dev/video*"), key=lambda s: int(re.sub(r"\D", "", s) or 0)):
        sysd = Path("/sys/class/video4linux") / Path(p).name
        name = (sysd / "name").read_text().strip() if (sysd / "name").exists() else ""
        idx = (sysd / "index").read_text().strip() if (sysd / "index").exists() else "0"
        devs.append({"path": p, "name": name, "capture": idx == "0", "holders": holders(p, jobs)})
    return devs


def serial_devices(jobs=()) -> list[dict]:
    return [{"path": p, "holders": holders(p, jobs)} for p in sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))]


def free_port(start: int, avoid: set[int] = frozenset(), tries: int = 30) -> int:
    for p in range(start, start + tries):
        if p in avoid:
            continue
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError(f"포트 {start}-{start + tries - 1} 가 모두 사용 중")


# ====================================================================== job builders (options -> argv)
def _int(v, name, lo=None, hi=None):
    try:
        x = int(str(v).strip())
    except ValueError:
        raise ValueError(f"{name}: 정수가 아님 ({v!r})") from None
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ValueError(f"{name}: 범위 밖 ({x})")
    return x


def _path(v, name) -> str:
    p = (ROOT / str(v).strip()).resolve() if not str(v).startswith("/") else Path(str(v).strip()).resolve()
    if not p.is_file():
        raise ValueError(f"{name}: 파일이 없음 ({v})")
    return str(p)


def build(kind: str, o: dict, jobs=(), reserved=()) -> tuple[list[str], dict, dict]:
    """Options (strings, as a form sends them) -> (argv, meta, env). Raises ValueError with a Korean message."""
    avoid = set(reserved) | {j.port for j in jobs if j.running and j.port}
    if kind == "sim":
        port = free_port(8080, avoid)
        cmd = ["./run_framework.sh", "--web", "--no-viewer", "--web-port", str(port)]
        if str(o.get("seed", "")).strip():
            cmd += ["--seed", str(_int(o["seed"], "seed", 0))]
        cam = o.get("camera", "overview")
        if cam not in SIM_CAMERAS:
            raise ValueError(f"camera: {cam}")
        cmd += ["--web-camera", cam]
        if str(o.get("pace", "")).strip():
            pace = float(o["pace"])
            if not 0 <= pace <= 10:
                raise ValueError("pace: 0..10")
            cmd += ["--pace", str(pace)]
        return cmd, {"viewer": "mujoco"}, {}
    if kind == "mask":
        port = free_port(8082, avoid)
        cmd = [PY, "-m", "framework.live_mask", "--web", "--port", str(port)]
        src = o.get("source", "device")
        if src == "video":
            cmd += ["--video", _path(o.get("file", ""), "video")]
        elif src == "image":
            cmd += ["--image", _path(o.get("file", ""), "image")]
        else:
            dev = str(o.get("device", ""))
            if not re.fullmatch(r"/dev/video\d+", dev) or not os.path.exists(dev):
                raise ValueError(f"device: {dev!r}")
            busy = [h for h in holders(dev, jobs) if not h["launcher"]]
            if busy:
                raise ValueError(f"{dev} 를 다른 프로세스가 사용 중: "
                                 + "; ".join(f"PID {h['pid']} {h['cmd']}" for h in busy) + " (런처는 종료하지 않음)")
            res = o.get("resolution", "640x480")
            if res not in RESOLUTIONS:
                raise ValueError(f"resolution: {res}")
            w, h = res.split("x")
            cmd += ["--device", dev, "--width", w, "--height", h, "--fourcc", "MJPG"]
        color = o.get("color", "all")
        if color not in COLORS:
            raise ValueError(f"color: {color}")
        cmd += ["--color", color]
        if str(o.get("stats", "")).strip():                # text statistics for the TUI ('[stats] {json}' lines)
            st = float(o["stats"])
            if not 0.1 <= st <= 60:
                raise ValueError("stats: 0.1..60 s")
            cmd += ["--stats", str(st)]
        return cmd, {"viewer": "mjpeg"}, {}
    if kind == "check":
        act = o.get("action")
        if act not in CHECK_ACTIONS:
            raise ValueError(f"action: {act}")
        cmd = [PY, "-m", "framework.real_check", f"--{act}"]
        if act in ("hsv", "projection") and str(o.get("image", "")).strip():
            cmd += ["--image", _path(o["image"], "image")]
        return cmd, {"action": act}, {}
    if kind in ("real", "real_run"):
        backend = o.get("backend", "omx")
        if backend not in BACKENDS:
            raise ValueError(f"backend: {backend}")
        if kind == "real":                                 # the web launcher / TUI dry run: never without --dry-run
            cmd = ["./run_framework.sh", "--real", "--dry-run", "--backend", backend, "--no-viewer"]
        else:
            # the real run: TUI only, after its 'yes' modal. Never --yes: the "move home?" question stays a second,
            # separate confirmation, answered on the TUI input line (--confirm-stdin)
            cmd = ["./run_framework.sh", "--real", "--confirm-stdin", "--backend", backend, "--no-viewer"]
            if str(o.get("dry_run", "no")) == "yes":
                cmd.insert(2, "--dry-run")
        if backend == "fake":
            cmd += ["--fake-frames", _path(o.get("frames", ""), "fake frames (.npz)")]
        if str(o.get("seed", "")).strip():
            cmd += ["--seed", str(_int(o["seed"], "seed", 0))]
        return cmd, {}, {}
    if kind in ("motor_check", "teleop"):                  # framework.real.teleop (TUI only)
        backend = o.get("backend", "omx")
        if backend not in BACKENDS:
            raise ValueError(f"backend: {backend}")
        cmd = [PY, "-m", "framework.real.teleop", "--backend", backend]
        if kind == "motor_check":                          # read-only, torque untouched
            return cmd + ["--check-only"], {}, {}
        if backend == "sim" and str(o.get("seed", "")).strip():
            cmd += ["--seed", str(_int(o["seed"], "seed", 0))]
        for k, (lo, hi) in TELEOP_PARAMS.items():          # blank = configs/real.yaml
            v = str(o.get(k, "")).strip()
            if v:
                try:
                    x = float(v)
                except ValueError:
                    raise ValueError(f"{k}: 숫자가 아님 ({v!r})") from None
                if not lo <= x <= hi:
                    raise ValueError(f"{k}: {lo:g}..{hi:g}")
                cmd += [f"--{k.replace('_', '-')}", f"{x:g}"]
        return cmd, {}, {"MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"), "OMP_NUM_THREADS": "2"}
    if kind == "conncheck":                                # read-only: everything in one run (TUI '연결 확인')
        cmd = [PY, "-m", "framework.real.conncheck"]
        if str(o.get("policy_load", "yes")) == "no":
            cmd.append("--no-policy-load")
        return cmd, {}, {"OMP_NUM_THREADS": "2", "TORCH_HOME": str(ROOT / "checkpoints" / "torch_home")}
    if kind == "config":                                   # framework.real.config_wizard (TUI '점검 › Config')
        backend = o.get("backend", "omx")
        if backend not in BACKENDS:
            raise ValueError(f"backend: {backend}")
        cmd = [PY, "-m", "framework.real.config_wizard", "--backend", backend, "--no-echo"]
        if backend == "sim" and str(o.get("seed", "")).strip():
            cmd += ["--seed", str(_int(o["seed"], "seed", 0))]
        if backend == "fake":
            cmd += ["--fake-frames", _path(o.get("frames", ""), "fake frames (.npz)")]
        return cmd, {}, {"MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"), "OMP_NUM_THREADS": "2"}
    if kind == "stage":                                    # framework.real.stage (TUI only)
        st = o.get("stage")
        if st not in STAGES:
            raise ValueError(f"stage: {st}")
        backend = o.get("backend", "omx")
        if backend not in BACKENDS:
            raise ValueError(f"backend: {backend}")
        color = o.get("color", "red")
        if color not in CUBE_COLORS:
            raise ValueError(f"color: {color}")
        cmd = [PY, "-m", "framework.real.stage", st, "--backend", backend, "--color", color, "--confirm-stdin"]
        if str(o.get("dry_run", "no")) == "yes":
            cmd.append("--dry-run")
        if o.get("camera") in ("overview", "wrist", "both"):
            cmd += ["--camera", o["camera"]]
        if o.get("prep") in ("auto", "yes", "no"):
            cmd += ["--prep", o["prep"]]
        if o.get("policy") in ("act", "scripted"):
            cmd += ["--policy-mode", o["policy"]]
        if backend == "sim" and str(o.get("seed", "")).strip():
            cmd += ["--seed", str(_int(o["seed"], "seed", 0))]
        if backend == "fake":
            cmd += ["--fake-frames", _path(o.get("frames", ""), "fake frames (.npz)")]
        return cmd, {"stage": st}, {"MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"), "OMP_NUM_THREADS": "2",
                                    "TORCH_HOME": str(ROOT / "checkpoints" / "torch_home")}
    raise ValueError(f"unknown job {kind}")
