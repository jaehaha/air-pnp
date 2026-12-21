"""SSH terminal UI (curses, standard library only): start / stop / watch every tool from one terminal.

    ./tui.sh                  (or python -m framework.tui)
    Jetson: docker compose -f deploy/jetson/docker-compose.yml run --rm tui

Left: jobs (simulation, camera masking, real_check x4, real robot --dry-run, real robot) with state / PID / exit code.
Right: the selected job's live log; masking shows live text statistics (blobs per color, centers, pixel counts, fps).
Bottom: messages and the command line (color commands and y/n answers go to the sim / real stdin).
Keys: Up/Down select · Enter start (option form) · s stop · i type a command · d devices · ? help · q quit.
Real robot: start only after typing 'yes' in a modal; the program then asks again before moving home (answer with
i). While it runs, Space (anywhere) or s sends SIGINT at once = Ctrl-C: the arm holds its pose, then it asks
whether to go home; a second Space exits holding the pose.
Quitting (q, Ctrl-C, closed SSH session = SIGHUP) stops every process this TUI started (the real run: SIGINT first,
"go home?" answered n). To keep jobs running across SSH drops, run the TUI inside tmux."""
from __future__ import annotations

import os
import re
import signal
import sys
import threading
import time
import unicodedata

from . import procs
from .procs import BACKENDS, CHECK_ACTIONS, COLORS, RESOLUTIONS, SIM_CAMERAS, Job

try:
    import curses
except ImportError:                                        # python built without _curses
    curses = None

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Z0-9]|\x1b[=>]")
SSH_HINT = "<user>@<jetson>"
REAL_INFO = ("실물 구동: 로봇이 실제로 움직여요. 먼저 '실물 dry-run'으로 확인하세요.",
             "시작: Enter → 옵션 → 'yes' 입력 → 프로그램이 홈 이동을 한 번 더 물어요 (i 누르고 y).",
             "정지: Space (어느 화면에서나) 또는 s = Ctrl-C → 현재 자세 유지 후 '홈 복귀?' 질문",
             "      (i 로 y/n). Space를 한 번 더 누르면 홈 복귀 없이 자세를 유지하고 끝나요.",
             "이 TUI의 카메라 작업(마스킹·점검)은 먼저 중지하세요 (같은 카메라를 동시에 못 열어요).")
YES_PROMPT = ("로봇 주변을 비우고 정지 준비가 됐나요?", "진행하려면 yes 입력 (그 외는 취소)")
HELP = ("↑/↓ 작업 선택        Enter 시작 (옵션 폼)     s 중지",
        "i 명령 입력 (시뮬/실물: 빨강, r, q, 확인 질문엔 y/n)",
        "Space 실물 구동 비상 정지 (SIGINT, 어느 화면에서나)",
        "d 장치 목록 (카메라·시리얼, 사용 중인 PID)",
        "PgUp/PgDn 로그 스크롤 (End: 최신)    ? 도움말    q 종료",
        "",
        "옵션 폼: ↑/↓ 항목, ←/→ 값 바꾸기, 글자 입력, Enter 시작, Esc 취소",
        "종료하면(q, Ctrl-C, SSH 끊김) 여기서 띄운 프로세스를 모두 정리해요.",
        "SSH가 끊겨도 계속 돌리려면 tmux 안에서 실행하세요.",
        "영상: 작업의 웹 포트를 노트북에서 ssh -L N:localhost:N 으로 열고 브라우저로.")


# ====================================================================== display width (Hangul = 2 cells)
def cw(ch: str) -> int:
    if unicodedata.combining(ch) or ch in "\u200b\u200d\ufe0f":
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def dw(s: str) -> int:
    return sum(cw(c) for c in s)


def clip(s: str, width: int) -> str:
    """Longest prefix of s that fits in `width` cells (a wide char never straddles the edge)."""
    out, n = [], 0
    for c in s:
        w = cw(c)
        if n + w > width:
            break
        out.append(c)
        n += w
    return "".join(out)


def pad(s: str, width: int) -> str:
    s = clip(s, width)
    return s + " " * (width - dw(s))


def wrap(s: str, width: int) -> list[str]:
    if width <= 0:
        return []
    rows, cur, n = [], [], 0
    for c in s:
        w = cw(c)
        if n + w > width:
            rows.append("".join(cur))
            cur, n = [], 0
        cur.append(c)
        n += w
    rows.append("".join(cur))
    return rows


def clean(s: str) -> str:
    s = ANSI.sub("", s).replace("\t", "    ")
    return "".join(c for c in s if c >= " " or c == "\n")


# ====================================================================== jobs + option forms
class Item:
    def __init__(self, key, label, kind=None, fixed=None, fields=()):
        self.key, self.label, self.kind, self.fixed = key, label, kind, fixed or {}
        self.fields = list(fields)                 # [(name, label, choices | None, default)]
        self.values = {f[0]: f[3] for f in self.fields}
        self.job = Job(key, kind) if kind else None


def make_items() -> list[Item]:
    items = [
        Item("sim", "시뮬", "sim", fields=[("seed", "seed (빈칸=랜덤)", None, ""),
                                          ("camera", "웹 카메라", SIM_CAMERAS, "overview"),
                                          ("pace", "pace (0=최대속도)", None, "1.0")]),
        Item("mask", "마스킹", "mask", fixed={"stats": "0.5"},
             fields=[("source", "입력", ["device", "video", "image"], "device"),
                     ("device", "장치", [], ""),
                     ("resolution", "해상도", RESOLUTIONS, "640x480"),
                     ("color", "색", COLORS, "all"),
                     ("file", "파일 경로", None, "")]),
    ]
    for a in CHECK_ACTIONS:
        f = [("image", "이미지 (빈칸=카메라)", None, "")] if a in ("hsv", "projection") else []
        items.append(Item(f"check_{a}", f"점검 {a}", "check", fixed={"action": a}, fields=f))
    items.append(Item("real", "실물 dry-run", "real", fields=[("backend", "backend", BACKENDS, "omx"),
                                                            ("seed", "seed (sim용)", None, ""),
                                                            ("frames", "frames (fake용)", None, "")]))
    items.append(Item("real_run", "실물 구동", "real_run", fields=[("backend", "backend", BACKENDS, "omx"),
                                                                ("seed", "seed (sim용)", None, ""),
                                                                ("frames", "frames (fake용)", None, "")]))
    return items


def state_text(job: Job) -> tuple[str, str]:
    """(short text, color key)"""
    if job is None:
        return "", "dim"
    if job.running:
        return f"▶ {job.proc.pid}", "run"
    if job.rc is None:
        return "-", "dim"
    if job.rc == 130:                                      # stopped with Ctrl-C / Space (the real run's normal stop)
        return "정지 130", "ok"
    return f"rc {job.rc}", "ok" if job.rc == 0 else "err"


# ====================================================================== UI
class TUI:
    def __init__(self, scr):
        self.scr, self.items, self.sel = scr, make_items(), 0
        self.msg, self.msg_t, self.mode = "", 0.0, "main"      # main | input | form | devices | help | info | quit
        self.buf, self.form_i, self.scroll, self.quit = "", 0, 0, False
        self.devs = None
        self.colors = {}
        self._init_colors()

    @property
    def jobs(self):
        return [it.job for it in self.items if it.job]

    def _init_colors(self):
        names = {"run": curses.COLOR_GREEN, "err": curses.COLOR_RED, "ok": curses.COLOR_CYAN,
                 "head": curses.COLOR_YELLOW, "dim": curses.COLOR_WHITE, "alert": curses.COLOR_RED}
        self.colors = {k: 0 for k in names}
        try:
            curses.start_color()
            curses.use_default_colors()
            for i, (k, c) in enumerate(names.items(), 1):
                curses.init_pair(i, c, -1)
                self.colors[k] = curses.color_pair(i)
        except curses.error:
            pass
        self.colors["dim"] |= curses.A_DIM

    def say(self, text: str):
        self.msg, self.msg_t = text, time.time()

    # ---------------------------------------------------------------- drawing
    def put(self, y, x, text, width, attr=0):
        h, w = self.scr.getmaxyx()
        if y < 0 or y >= h or x >= w:
            return
        width = min(width, w - x - (1 if y == h - 1 else 0))  # never the bottom-right cell
        if width <= 0:
            return
        try:
            self.scr.addstr(y, x, pad(text, width), attr)
        except curses.error:
            pass

    def draw(self):
        scr = self.scr
        if self.mode != getattr(self, "_drawn_mode", self.mode):
            scr.clear()                                   # overlay opened/closed: full repaint
        self._drawn_mode = self.mode
        scr.erase()
        h, w = scr.getmaxyx()
        if h < 16 or w < 60:
            self.put(0, 0, f"터미널이 너무 작아요 ({w}x{h}); 최소 60x16", w)
            scr.noutrefresh()
            curses.doupdate()
            return
        rr = self.real_run
        if rr.running:                                     # the real arm is live: the stop key fills the top bar
            bar = " ■ 실물 구동 중 ■   Space = 비상 정지 (SIGINT)   ■ "
            self.put(0, 0, " " * ((w - dw(bar)) // 2) + bar, w, self.colors["alert"] | curses.A_BOLD | curses.A_REVERSE)
        else:
            self.put(0, 0, " air-pnp TUI   ↑↓ 선택  Enter 시작  s 중지  i 입력  d 장치  ? 도움말  q 종료", w,
                     curses.A_REVERSE)
        lw = max(24, min(30, w // 3))
        body_h = h - 3
        # ---- left: job list
        for i, it in enumerate(self.items):
            y = 1 + i
            if y >= 1 + body_h:
                break
            st, ck = state_text(it.job)
            sel = i == self.sel
            name = ("▸ " if sel else "  ") + it.label
            line = pad(name, lw - 1 - dw(st) - 1) + " " + st
            self.put(y, 0, line, lw - 1, (curses.A_REVERSE if sel else 0) | (self.colors[ck] if not sel and st else 0))
        for y in range(1, 1 + body_h):
            self.put(y, lw - 1, "│", 1, self.colors["dim"])
        # ---- right: details
        it = self.items[self.sel]
        x, rw = lw + 1, w - lw - 1
        y = 1
        if it.kind == "real_run" and not it.job.running:
            for line in REAL_INFO:
                for r in wrap(line, rw):
                    self.put(y, x, r, rw, self.colors["err"] if y == 1 else 0)
                    y += 1
        y = self.draw_job(it, x, y, rw, 1 + body_h)
        # ---- bottom
        self.put(h - 2, 0, "─" * w, w, self.colors["dim"])
        if self.mode == "input":
            prompt = f"{it.label}> "
            view = self.buf
            while dw(prompt + view) > w - 2:
                view = view[1:]
            self.put(h - 1, 0, prompt + view, w)
            try:
                curses.curs_set(1)
                scr.move(h - 1, min(dw(prompt + view), w - 2))
            except curses.error:
                pass
        else:
            try:
                curses.curs_set(0)
            except curses.error:
                pass
            msg = self.msg if time.time() - self.msg_t < 8 else self.default_hint(it)
            ask = self.question(it)
            if ask and not (self.msg and time.time() - self.msg_t < 8):
                msg = f"확인 질문: i 누르고 y 또는 n 입력 ({ask})"
            self.put(h - 1, 0, msg, w, self.colors["err"] | curses.A_BOLD if (msg.startswith("✗") or ask) else 0)
        if self.mode in ("form", "devices", "help", "quit", "confirm"):
            getattr(self, f"draw_{self.mode}")(h, w)
        scr.noutrefresh()
        curses.doupdate()

    @property
    def real_run(self) -> Job:
        return next(it.job for it in self.items if it.kind == "real_run")

    def question(self, it: Item) -> str:
        """The pending y/n question of a running sim / real job (its unterminated prompt), else ''."""
        j = it.job
        if j is None or not j.running or it.kind not in ("real", "real_run"):
            return ""
        p = j.partial.rstrip()
        return p[-40:] if p.endswith(("[y/N]", "[Y/n]")) else ""

    def default_hint(self, it: Item) -> str:
        if it.kind == "real_run" and it.job.running:
            return "Space/s: 비상 정지 (SIGINT)   i: 색/명령 입력 (빨강, r, q)"
        if it.job.running and it.kind in ("sim", "real"):
            return "i: 색/명령 입력 (빨강, r, q …)   s: 중지"
        return "Enter: 옵션 폼 열고 시작" if not it.job.running else "s: 중지"

    def draw_job(self, it: Item, x, y, rw, bottom) -> int:
        j = it.job
        st, ck = state_text(j)
        head = f"{it.label}  " + ({"run": "실행 중", "ok": "종료", "err": "오류 종료", "dim": "대기"}[ck]
                                  + (f" · PID {j.proc.pid}" if j.proc else "") + (f" · rc {j.rc}" if j.rc is not None else ""))
        self.put(y, x, head, rw, self.colors["head"] | curses.A_BOLD)
        y += 1
        if j.cmd:
            self.put(y, x, "$ " + " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(j.cmd)), rw,
                     self.colors["dim"])
            y += 1
        if j.port and j.running:
            self.put(y, x, f"영상: http://localhost:{j.port}/   노트북에서:", rw)
            self.put(y + 1, x, f"  ssh -L {j.port}:localhost:{j.port} {SSH_HINT}", rw, self.colors["ok"])
            y += 2
        if it.kind == "mask" and j.running:
            y = self.draw_stats(j, x, y, rw)
        self.put(y, x, "─ 로그 " + ("(스크롤 중, End: 최신) " if self.scroll else "") + "─" * rw, rw, self.colors["dim"])
        y += 1
        rows = []
        log = list(j.log) + ([j.partial] if j.partial and j.running else [])
        for line in log[-300:]:
            rows += wrap(clean(line), rw)
        n = bottom - y
        if n <= 0:
            return y
        self.scroll = max(0, min(self.scroll, max(0, len(rows) - n)))
        end = len(rows) - self.scroll
        for r in rows[max(0, end - n):end]:
            attr = self.colors["err"] if re.search(r"Error|Traceback|오류|실패|✗", r) else (
                self.colors["run"] if re.search(r"성공|✓", r) else 0)
            self.put(y, x, r, rw, attr)
            y += 1
        return y

    def draw_stats(self, j: Job, x, y, rw) -> int:
        s = j.stats
        if not s:
            self.put(y, x, "통계 기다리는 중…", rw, self.colors["dim"])
            return y + 1
        age = time.time() - j.stats_t
        size = "x".join(map(str, s.get("size", [])))
        self.put(y, x, f"fps {s.get('fps', 0):5.1f}   {size}" + ("   (갱신 멈춤)" if age > 3 else ""), rw,
                 self.colors["err"] if age > 3 else self.colors["head"])
        y += 1
        self.put(y, x, pad("색", 7) + "개수  중심(u,v) 픽셀 …", rw, self.colors["dim"])
        y += 1
        for c, v in s.get("colors", {}).items():
            blobs = "  ".join(f"({u},{vv}) {px}" for (u, vv), px in zip(v.get("c", []), v.get("px", [])))
            line = f"{pad(c, 7)}{v.get('n', 0):>4}  {blobs}" + (f"   raw {v.get('raw_px', 0)}" if not v.get("n") else "")
            self.put(y, x, line, rw, self.colors["run"] if v.get("n") else self.colors["dim"])
            y += 1
        return y

    def box(self, h, w, title, lines, bh=None, bw=None):
        bw = min(w - 4, bw or max(40, max(dw(l) for l in lines) + 4, dw(title) + 6))
        bh = min(h - 2, bh or len(lines) + 2)
        y0, x0 = (h - bh) // 2, (w - bw) // 2
        for yy in range(y0, y0 + bh):                     # blank the whole rows: a box edge must never split a
            self.put(yy, 0, "", w)                        # wide (Hangul) cell of the screen underneath
        t = clip(f"─ {title} ", bw - 2)
        self.put(y0, x0, "┌" + t + "─" * (bw - 2 - dw(t)) + "┐", bw, self.colors["head"])
        for i in range(1, bh - 1):
            self.put(y0 + i, x0, "│" + " " * (bw - 2) + "│", bw)
        self.put(y0 + bh - 1, x0, "└" + "─" * (bw - 2) + "┘", bw)
        return y0 + 1, x0 + 2, bw - 4, bh - 2

    def draw_help(self, h, w):
        y, x, iw, ih = self.box(h, w, "도움말 (아무 키나 닫기)", list(HELP))
        for i, line in enumerate(HELP[:ih]):
            self.put(y + i, x, line, iw)

    def draw_devices(self, h, w):
        lines = []
        for d in self.devs.get("video", []):
            tag = "" if d["capture"] else " (메타데이터)"
            lines.append(f"{d['path']}  {d['name']}{tag}")
            for hd in d["holders"]:
                lines.append(f"   사용 중: PID {hd['pid']} {'[TUI] ' if hd['launcher'] else ''}{hd['cmd']}")
        lines.append("시리얼: " + (", ".join(s["path"] for s in self.devs.get("serial", [])) or "없음 (OMX 미연결)"))
        for s in self.devs.get("serial", []):
            for hd in s["holders"]:
                lines.append(f"   {s['path']} 사용 중: PID {hd['pid']} {hd['cmd']}")
        lines.append("다른 프로세스는 종료하지 않아요. (아무 키나 닫기)")
        y, x, iw, ih = self.box(h, w, "장치", lines, bw=w - 4)
        rows = [r for l in lines for r in wrap(l, iw)]
        for i, r in enumerate(rows[:ih]):
            self.put(y + i, x, r, iw, self.colors["err"] if "사용 중" in r and "[TUI]" not in r else 0)

    def draw_quit(self, h, w):
        n = sum(j.running for j in self.jobs)
        lines = [f"실행 중인 작업 {n}개를 정리하고 종료할까요?", "y: 종료   n/Esc: 취소"]
        if self.real_run.running:
            lines.insert(1, "실물 구동: SIGINT로 정지 → 홈 복귀 없이 현재 자세 유지 후 종료")
        y, x, iw, _ = self.box(h, w, "종료", lines)
        for i, l in enumerate(lines):
            self.put(y + i, x, l, iw)

    def form_fields(self, it: Item):
        f = it.fields
        if it.kind == "mask":                          # hide fields that do not apply to the chosen source
            src = it.values.get("source", "device")
            f = [x for x in f if not ((src == "device" and x[0] == "file") or
                                      (src != "device" and x[0] in ("device", "resolution")))]
        return f

    def draw_form(self, h, w):
        it = self.items[self.sel]
        fields = self.form_fields(it)
        lines = [f"{lab}" for _, lab, _, _ in fields] + ["", "Enter 시작 · Esc 취소 · ←/→ 값 · 글자 입력"]
        y, x, iw, ih = self.box(h, w, f"{it.label} 시작", lines, bh=len(fields) + 4, bw=min(w - 4, 70))
        lab_w = min(max(dw(f[1]) for f in fields) + 1, iw // 2)
        for i, (name, lab, choices, _) in enumerate(fields):
            val = it.values.get(name, "")
            shown = (f"◀ {val} ▶" if choices is not None else f"[{val}]")
            attr = curses.A_REVERSE if i == self.form_i else 0
            self.put(y + i, x, pad(lab, lab_w) + " " + shown, iw, attr)
        self.put(y + ih - 1, x, lines[-1], iw, self.colors["dim"])

    def draw_confirm(self, h, w):
        lines = [*YES_PROMPT, "", "> " + self.buf]
        y, x, iw, _ = self.box(h, w, "실물 구동 확인", lines, bw=min(w - 4, 60))
        for i, l in enumerate(YES_PROMPT):
            self.put(y + i, x, l, iw, self.colors["err"] | curses.A_BOLD if i == 0 else 0)
        self.put(y + 3, x, "> " + self.buf, iw)
        try:
            curses.curs_set(1)
            self.scr.move(y + 3, x + min(dw("> " + self.buf), iw - 1))
        except curses.error:
            pass

    # ---------------------------------------------------------------- actions
    def open_form(self):
        it = self.items[self.sel]
        if it.job.running:
            self.say(f"{it.label}: 이미 실행 중 (PID {it.job.proc.pid}) — s로 중지")
            return
        if it.kind == "mask":
            devs = [d for d in procs.video_devices(self.jobs) if d["capture"]]
            choices = [d["path"] for d in devs]
            for i, f in enumerate(it.fields):
                if f[0] == "device":
                    it.fields[i] = ("device", "장치", choices, f[3])
            if it.values.get("device") not in choices:
                free = [d["path"] for d in devs if not d["holders"]]
                it.values["device"] = (free or choices or [""])[0]
        if it.kind == "mask" and it.values.get("source") == "device" and not it.values.get("device"):
            self.say("카메라(/dev/video*)가 없어요 — 폼에서 입력을 video/image로 바꾸세요")
        if not it.fields:
            self.start(it)
            return
        self.form_i, self.mode = 0, "form"

    def start(self, it: Item):
        opts = dict(it.values, **it.fixed)
        try:
            cmd, meta, env = procs.build(it.kind, opts, self.jobs)
            it.job.start(cmd, meta, env)
            self.scroll = 0
            self.say(f"{it.label} 시작 (PID {it.job.proc.pid})")
        except (ValueError, RuntimeError, OSError) as e:
            self.say(f"✗ {e}")

    def stop(self, it: Item):
        if it.job is None or not it.job.running:
            self.say("실행 중이 아니에요")
            return
        if it.kind == "real_run":                         # never a q / wait: SIGINT now (= Ctrl-C, holds the pose)
            self.emergency()
            return
        self.say(f"{it.label} 중지 중…")
        threading.Thread(target=it.job.stop, daemon=True).start()

    def emergency(self):
        if self.real_run.interrupt():
            self.say("■ 정지: SIGINT 보냄 → 현재 자세 유지. '홈 복귀?' 질문엔 i로 y/n (Space 한 번 더 = 그대로 종료)")
            self.scroll = 0

    def key_main(self, k):
        it = self.items[self.sel]
        if k in (curses.KEY_UP, "k"):
            self.sel, self.scroll = (self.sel - 1) % len(self.items), 0
        elif k in (curses.KEY_DOWN, "j"):
            self.sel, self.scroll = (self.sel + 1) % len(self.items), 0
        elif k in ("\n", "\r", curses.KEY_ENTER):
            self.open_form()
        elif k == "s":
            self.stop(it)
        elif k == "i":
            if it.kind in ("sim", "real", "real_run") and it.job.running:
                self.mode, self.buf = "input", ""
            else:
                self.say("명령 입력은 실행 중인 시뮬 / 실물 작업에만 보낼 수 있어요")
        elif k == "d":
            self.devs = {"video": procs.video_devices(self.jobs), "serial": procs.serial_devices(self.jobs)}
            self.mode = "devices"
        elif k == "?":
            self.mode = "help"
        elif k == "q":
            if any(j.running for j in self.jobs):
                self.mode = "quit"
            else:
                self.quit = True
        elif k == curses.KEY_PPAGE:
            self.scroll += 10
        elif k == curses.KEY_NPAGE:
            self.scroll = max(0, self.scroll - 10)
        elif k in (curses.KEY_END, "G"):
            self.scroll = 0

    def key_input(self, k):
        it = self.items[self.sel]
        if k == "\x1b":
            self.mode = "main"
        elif k in ("\n", "\r", curses.KEY_ENTER):
            text, self.mode = self.buf.strip(), "main"
            if text:
                try:
                    it.job.send(text)
                    self.scroll = 0
                    self.say(f"보냄: {text}")
                except (RuntimeError, OSError) as e:
                    self.say(f"✗ {e}")
        elif k in (curses.KEY_BACKSPACE, "\x7f", "\b"):
            self.buf = self.buf[:-1]
        elif k == "\x15":                                   # Ctrl-U
            self.buf = ""
        elif isinstance(k, str) and k.isprintable() and len(self.buf) < 200:
            self.buf += k

    def key_form(self, k):
        it = self.items[self.sel]
        fields = self.form_fields(it)
        self.form_i = min(self.form_i, len(fields) - 1)
        name, _, choices, _ = fields[self.form_i]
        val = it.values.get(name, "")
        if k == "\x1b":
            self.mode = "main"
        elif k in ("\n", "\r", curses.KEY_ENTER):
            self.mode = "main"
            if it.kind == "real_run":                       # the typed-'yes' modal comes first
                busy = [o.label for o in self.items
                        if o.job.running and o.kind in ("mask", "check", "real")] if it.values.get("backend") == "omx" else []
                if busy:
                    self.say(f"✗ 먼저 중지하세요 (같은 로봇/카메라): {', '.join(busy)}")
                else:
                    self.mode, self.buf = "confirm", ""
            else:
                self.start(it)
        elif k in (curses.KEY_UP, curses.KEY_BTAB):
            self.form_i = (self.form_i - 1) % len(fields)
        elif k in (curses.KEY_DOWN, "\t"):
            self.form_i = (self.form_i + 1) % len(fields)
        elif choices is not None and k in (curses.KEY_LEFT, curses.KEY_RIGHT, " "):
            if choices:
                i = choices.index(val) if val in choices else 0
                it.values[name] = choices[(i + (-1 if k == curses.KEY_LEFT else 1)) % len(choices)]
        elif choices is None and k in (curses.KEY_BACKSPACE, "\x7f", "\b"):
            it.values[name] = val[:-1]
        elif choices is None and isinstance(k, str) and k.isprintable() and len(val) < 200:
            it.values[name] = val + k

    def handle(self, k):
        if k == curses.KEY_RESIZE:
            curses.update_lines_cols()
            self.scr.clear()                    # full repaint: terminals (Windows Terminal) reflow on resize
            return
        if k == " " and self.real_run.running and self.mode != "confirm":
            self.mode = "main"                              # emergency stop from any screen (input line included)
            self.emergency()
            return
        if self.mode == "confirm":
            if k == "\x1b":
                self.mode = "main"
                self.say("실물 구동 취소")
            elif k in ("\n", "\r", curses.KEY_ENTER):
                ok, self.mode = self.buf == "yes", "main"
                if ok:
                    self.start(self.items[self.sel])
                else:
                    self.say("실물 구동 취소 (yes 를 정확히 입력해야 시작해요)")
            elif k in (curses.KEY_BACKSPACE, "\x7f", "\b"):
                self.buf = self.buf[:-1]
            elif isinstance(k, str) and k.isprintable() and len(self.buf) < 20:
                self.buf += k
            return
        if self.mode == "main":
            self.key_main(k)
        elif self.mode == "input":
            self.key_input(k)
        elif self.mode == "form":
            self.key_form(k)
        elif self.mode == "quit":
            if k in ("y", "Y"):
                self.quit = True
            elif k in ("n", "N", "\x1b", "q"):
                self.mode = "main"
        else:                                               # help / devices: any key closes
            self.mode = "main"

    def read_key(self):
        """get_wch() plus raw CSI / SS3 arrow sequences that terminfo did not map (terminals that ignore keypad
        mode send ESC [ A instead of ESC O A)."""
        k = self.scr.get_wch()
        if k != "\x1b":
            return k
        seq = ""
        self.scr.timeout(30)
        try:
            while len(seq) < 6:
                c = self.scr.get_wch()
                if not isinstance(c, str):
                    break
                seq += c
                if seq[-1].isalpha() or seq[-1] == "~":
                    break
        except curses.error:
            pass
        finally:
            self.scr.timeout(250)
        if not seq:
            return "\x1b"
        return ESC_SEQ.get(seq[1:] if seq[0] in "[O" else "", "\x1b" if seq else "")

    def run(self):
        self.scr.timeout(250)
        self.scr.keypad(True)
        self.scr.idcok(False)          # no insert/delete-char shortcuts: they misplace wide (Hangul) cells on some terminals
        while not self.quit and not STOP["flag"]:
            self.draw()
            try:
                k = self.read_key()
            except curses.error:
                continue
            except KeyboardInterrupt:
                break
            self.handle(k)


STOP = {"flag": False}


def _say(text: str):
    try:
        print(text, flush=True)
    except OSError:
        pass
ESC_SEQ = {}


def _esc_table():
    ESC_SEQ.update({"A": curses.KEY_UP, "B": curses.KEY_DOWN, "C": curses.KEY_RIGHT, "D": curses.KEY_LEFT,
                    "H": curses.KEY_HOME, "F": curses.KEY_END, "5~": curses.KEY_PPAGE, "6~": curses.KEY_NPAGE,
                    "4~": curses.KEY_END, "1~": curses.KEY_HOME, "Z": curses.KEY_BTAB})


def main(argv=None):
    if curses is None:
        sys.exit("이 python에는 curses(_curses)가 없어요. 대신 웹 런처를 쓰세요: ./launcher.sh "
                 "(ssh -L 8000:localhost:8000 으로 노트북 브라우저에서), 또는 각 도구를 직접 실행하세요.")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        sys.exit("터미널(TTY)에서 실행하세요 (docker: run --rm tui 는 tty가 켜져 있어요; ssh는 -t)")
    import argparse
    argparse.ArgumentParser(prog="python -m framework.tui", description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    import locale
    locale.setlocale(locale.LC_ALL, "")
    os.environ.setdefault("ESCDELAY", "25")
    procs.restore_sigint()                                   # children get a working SIGINT (clean stop)

    def on_signal(signum, _frame):                           # SSH closed (SIGHUP) / docker stop (SIGTERM)
        STOP["flag"] = True

    signal.signal(signal.SIGHUP, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    box = {}

    _esc_table()

    def wrapped(scr):
        box["ui"] = TUI(scr)
        box["ui"].run()

    try:
        curses.wrapper(wrapped)
    except KeyboardInterrupt:
        pass
    finally:
        ui = box.get("ui")
        jobs = [j for j in (ui.jobs if ui else []) if j.running]
        if jobs:                       # after an SSH drop the terminal is gone: printing may fail, cleanup must not
            _say(f"[tui] 정리: {', '.join(f'{j.name}(PID {j.proc.pid})' for j in jobs)}")
            procs.stop_all(jobs)
            for j in jobs:
                _say(f"[tui]   {j.name}: 종료 코드 {j.proc.returncode}")
                for line in [ln for ln in list(j.log) if ln.strip()][-4:]:
                    _say(f"[tui]     | {clean(line)[:160]}")
        _say("[tui] 종료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
