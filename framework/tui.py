"""SSH terminal UI (curses, standard library only): start / stop / watch every tool from one terminal.

    ./tui.sh                  (or python -m framework.tui)
    Jetson: docker compose -f deploy/jetson/docker-compose.yml run --rm tui

Left: jobs in groups, with state / PID / exit code:
  점검        연결 확인 (framework.real.conncheck: every check in one read-only run, PASS/FAIL table),
              Config (framework.real.config_wizard: fill configs/real.yaml item by item, Enter = next)
  인식        인식만 (framework.real.stage perceive)
  동작        홈 이동, 그리퍼 열기 / 닫기 (stages), 키보드 조종 (framework.real.teleop)
  Policy Step choose, Approach_to_obj, Pick, Check, Approach_to_bowl, Place (stages; options shared: backend,
              dry-run, color, …)
  전체        전체 1회 (stage pipeline), 실물 대화형 (the real run REPL)
  시뮬·마스킹 simulation, camera masking
Right: the selected job's live log (+ a panel: check table, stage steps, teleop joints, masking statistics).
Bottom: messages and the command line (color commands and y/n answers go to the sim / real / stage stdin).
Keys: Up/Down select · Enter start (option form) · s stop · i type a command · d devices · ? help · q quit.
Log: mouse wheel (m toggles mouse capture; copy text with Shift+drag) · [ ] 5 rows · Shift+Up/Down 1 row · PgUp/PgDn
half a screen · Home/g oldest · End/G newest; the view stays on the same text while new lines arrive (also after the
job ended) · w saves the job's whole log to outputs/tui_logs/<job>_<time>.log.
Moving the real arm (stages without dry-run, the real run, teleop): start only after typing 'yes' in a modal; the
program then asks again before its first motion (answer with i). While it runs, Space (anywhere) or s sends SIGINT
at once = Ctrl-C: the arm holds its pose, then it asks whether to go home; a second Space exits holding the pose.
Keyboard teleop (framework.real.teleop): after 'yes', Enter on it = control keys on (joints q/a w/s e/d r/f t/g, TCP
arrows + u/j, gripper o/c, h home, +/- speed, [/] step, P save to configs/real.yaml, Esc off); Space = stop here
(the program keeps running), s = SIGINT (hold and exit).
Quitting (q, Ctrl-C, closed SSH session = SIGHUP) stops every process this TUI started (real run / stages: SIGINT
first, "go home?" answered n). To keep jobs running across SSH drops, run the TUI inside tmux."""
from __future__ import annotations

import os
import re
import signal
import sys
import threading
import time
import unicodedata

from . import procs
from .procs import BACKENDS, COLORS, CUBE_COLORS, MOVING_STAGES, RESOLUTIONS, SIM_CAMERAS, Job

try:
    import curses
except ImportError:                                        # python built without _curses
    curses = None

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Z0-9]|\x1b[=>]")
SSH_HINT = "<user>@<jetson>"
REAL_INFO = ("실물 대화형: 색을 입력하면 그 큐브를 그릇에 넣어요. 로봇이 실제로 움직여요 (dry-run=yes 면 안 움직임).",
             "시작: Enter → 옵션 → 'yes' 입력 → 프로그램이 홈 이동을 한 번 더 물어요 (i 누르고 y).",
             "정지: Space (어느 화면에서나) 또는 s = Ctrl-C → 현재 자세 유지 후 '홈 복귀?' 질문",
             "      (i 로 y/n). Space를 한 번 더 누르면 홈 복귀 없이 자세를 유지하고 끝나요.",
             "이 TUI의 카메라 작업(마스킹·점검)은 먼저 중지하세요 (같은 카메라를 동시에 못 열어요).")
YES_PROMPT = ("로봇 주변을 비우고 정지 준비가 됐나요?", "진행하려면 yes 입력 (그 외는 취소)")
TELEOP_INFO = ("키보드 조종: 토크를 켜고 키로 팔을 움직여요 (카메라는 열지 않음).",
               "시작: Enter → 옵션 (빈칸 = configs/real.yaml 값) → 'yes' → 연결 확인 표 → 현재 자세 유지.",
               "조종: 실행 중에 Enter = 조종 키 켜기 (Esc 끄기). h = 홈 자세로 천천히.",
               "정지: Space = 그 자리 멈춤 (계속 실행) · s = 종료 (현재 자세 유지, 토크 유지).")
CONFIG_INFO = ("Config: configs/real.yaml에서 비어 있는 값을 하나씩 채워요 (필수 먼저, 그다음 권장).",
               "카메라 · 시리얼 포트 · 그리퍼 % · 잡기 전류 · overview 보정 · 관절 sign/offset · HSV",
               "실행 중: Enter = 다음 / 확인, i = 번호·값·y/n 입력 (s = 그 항목 건너뛰기, w = 저장, q = 끝)",
               "기본은 토크 끔. 그리퍼를 움직이는 단계만 'yes'를 묻고 Space = 즉시 정지. 저장 전 diff + .bak 백업")
CHECK_INFO = ("연결 확인: Enter 한 번으로 환경·설정·시리얼·모터·캘리브레이션·카메라·인식·보정·체크포인트를",
              "차례로 전부 확인해요. 하나가 실패해도 끝까지 가요 (앞 단계가 필요한 단계는 SKIP).",
              "읽기만 해요: 토크·모터 값을 바꾸지 않아요. 결과: outputs/connection_check/ (매번 덮어씀)")
STAGE_INFO = {
    "perceive": "인식만: overview(그릇 + 목표 큐브 xyz·yaw·도달) / wrist(HSV). 움직이지 않음. 이미지·상태 저장",
    "home": "홈 자세로 천천히 (safety.home_speed). 시작 전 'yes' + 프로그램 확인 질문",
    "gripper_open": "그리퍼만 끝까지 열기 (팔은 제자리)",
    "gripper_close": "그리퍼만 끝까지 닫기 (팔은 제자리, 측정 위치·전류 표시)",
    "choose": "choose: 후보 큐브·그릇을 마스킹해 보여주고 목표 색에서 집을 물체를 골라요 (움직이지 않음)",
    "mv_to_cube": "Approach_to_obj (mv-to-cube): 홈 → 고른 물체 위 (ACT, 시간 초과 시 스크립트). 목표 = choose 결과",
    "grasp": "Pick (grasp): 지금 자세에서 잡기 + 들기 (ACT grasp; 실패 시 Approach_to_obj부터 다시 잡기 최대 2번)",
    "verify": "Check (verify): 쥔 채로 멈춰서 그리퍼 + wrist 마스크로 쥐었는지 판정",
    "mv_to_bowl": "Approach_to_bowl (mv-to-bowl): 쥔 채로 그릇 위로 (ACT mv-to-bowl, 시간 초과 시 스크립트)",
    "place": "Place (place): 그릇 위에서 놓기 (ACT place)",
    "pipeline": "한 색 큐브 하나를 처음부터 끝까지 (홈 → 인식 → … → 놓기 → 홈 → 확인)",
}
STAGE_COMMON = ("단계 결과·이미지: outputs/stages/<시각>_<단계>/ · 다음 단계는 저장된 인식 결과를 이어서 써요",
                "준비=auto: omx는 팔이 지금 있는 곳에서 그 단계만, sim/fake는 앞 단계부터 같이 실행",
                "정지: Space (어느 화면에서나) / s = Ctrl-C → 자세 유지, '홈 복귀?' 질문엔 i 로 y/n")
TELEOP_KEYS = {  # key -> command line for framework.real.teleop
    "q": "j 0 +", "a": "j 0 -", "w": "j 1 +", "s": "j 1 -", "e": "j 2 +", "d": "j 2 -",
    "r": "j 3 +", "f": "j 3 -", "t": "j 4 +", "g": "j 4 -",
    "u": "c z +", "j": "c z -", "o": "g +", "c": "g -", "O": "open", "C": "close", "h": "home", "P": "save",
}
JOINT_KEYS = ["q/a", "w/s", "e/d", "r/f", "t/g"]
WHEEL_UP, WHEEL_DOWN = "\x00wheel-up", "\x00wheel-down"     # read_key() results (not printable: never typed text)
LOG_DIR = procs.OUT / "tui_logs"
CONTROL_HINT = ("조종 키: q/a w/s e/d r/f t/g 관절 · ↑↓ x ←→ y u/j(PgUp/PgDn) z · o/c 그리퍼 · h 홈 · "
                "Space 정지 · +/- 속도 · ,/. 홈속도 · [/] 스텝 · P 저장 · Esc 끄기")
HELP = ("↑/↓ 작업 선택        Enter 시작 (옵션 폼)     s 중지",
        "점검: 연결 확인 = 환경·설정·시리얼·모터·캘리브레이션·카메라·인식·보정·체크포인트 한 번에",
        "      Config = real.yaml 값 채우기 (실행 중 Enter = 다음, i = 입력, Space = 그리퍼 정지)",
        "인식 / 동작 / Policy Step / 전체: 실물 파이프라인을 단계별로 (outputs/stages)",
        "  움직이는 항목은 'yes' 확인 후 시작 (dry-run=yes 면 모터에 아무것도 안 씀)",
        "i 명령 입력 (시뮬/실물: 빨강, r, q, 확인 질문엔 y/n)",
        "Space 실물·단계 실행 비상 정지 (SIGINT, 어느 화면에서나)",
        "      키보드 조종 중엔 그 자리 정지 (프로그램은 계속)",
        "키보드 조종: 실행 중 Enter = 조종 키 켜기, Esc = 끄기",
        "d 장치 목록 (카메라·시리얼, 사용 중인 PID)",
        "로그: 마우스 휠 / [ ] 5줄 / Shift+↑↓ 1줄 / PgUp·PgDn 반 화면",
        "      Home·g 맨 위, End·G 최신 · w 로그 파일로 저장 (outputs/tui_logs)",
        "m 마우스 캡처 켜기/끄기 (켜져 있으면 복사: Shift+드래그)",
        "? 도움말    q 종료",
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
    def __init__(self, key, label, kind=None, fixed=None, fields=(), header=False, shared=None):
        self.key, self.label, self.kind, self.fixed, self.header = key, label, kind, fixed or {}, header
        self.fields = list(fields)                 # [(name, label, choices | None, default)]
        self.values = {f[0]: f[3] for f in self.fields}
        if shared is not None:                     # stage items share backend / color / dry-run … (chaining)
            for k, v in self.values.items():
                shared.setdefault(k, v)
            self.values = shared
        self.job = Job(key, kind) if kind else None

    @property
    def moving(self) -> bool:
        """Starting it moves the real arm (needs the typed 'yes'): not for a dry run."""
        if self.kind == "teleop":
            return True
        if self.kind == "real_run":
            return self.values.get("dry_run") != "yes"
        if self.kind == "stage":
            return self.fixed["stage"] in MOVING_STAGES and self.values.get("dry_run") != "yes"
        return False


F_BACKEND = ("backend", "backend", BACKENDS, "omx")
F_DRY = ("dry_run", "dry-run (모터에 안 씀)", ["no", "yes"], "no")
F_COLOR = ("color", "목표 색", CUBE_COLORS, "red")
F_PREP = ("prep", "앞 단계부터 (auto)", ["auto", "yes", "no"], "auto")
F_POLICY = ("policy", "정책", ["act", "scripted"], "act")
F_SEED = ("seed", "seed (sim용, 빈칸=랜덤)", None, "")
F_FRAMES = ("frames", "frames .npz (fake용)", None, "")
ROBOT_KINDS = {"real", "real_run", "teleop", "stage", "conncheck", "check", "motor_check", "config"}


def make_items() -> list[Item]:
    shared = {}

    def stage(key, label, fields):
        return Item(f"stage_{key}", label, "stage", fixed={"stage": key}, fields=fields, shared=shared)

    motion = [F_BACKEND, F_DRY, F_SEED, F_FRAMES]
    policy = [F_BACKEND, F_DRY, F_COLOR, F_PREP, F_POLICY, F_SEED, F_FRAMES]
    return [
        Item("h_check", "점검", header=True),
        Item("conncheck", "연결 확인 (전부)", "conncheck", fields=[("policy_load", "정책 로드까지", ["yes", "no"], "yes")]),
        Item("config", "Config", "config", fields=[F_BACKEND, F_SEED, F_FRAMES]),
        Item("h_perc", "인식", header=True),
        stage("perceive", "인식만", [F_BACKEND, F_COLOR, ("camera", "카메라", ["both", "overview", "wrist"], "both"),
                                   F_SEED, F_FRAMES]),
        Item("h_motion", "동작", header=True),
        stage("home", "홈 이동", motion),
        stage("gripper_open", "그리퍼 열기", motion),
        stage("gripper_close", "그리퍼 닫기", motion),
        Item("teleop", "키보드 조종", "teleop", fields=[F_BACKEND, ("seed", "seed (sim용)", None, ""),
                                                    ("jog_speed", "조종 속도 rad/s", None, ""),
                                                    ("home_speed", "홈 이동 속도 rad/s", None, ""),
                                                    ("step_deg", "관절 스텝 deg", None, ""),
                                                    ("step_mm", "TCP 스텝 mm", None, "")]),
        Item("h_policy", "Policy Step", header=True),
        stage("choose", "choose", [F_BACKEND, F_COLOR, F_SEED, F_FRAMES]),
        stage("mv_to_cube", "Approach_to_obj", policy),
        stage("grasp", "Pick", policy),
        stage("verify", "Check", policy),
        stage("mv_to_bowl", "Approach_to_bowl", policy),
        stage("place", "Place", policy),
        Item("h_all", "전체", header=True),
        stage("pipeline", "전체 1회 (한 색)", [F_BACKEND, F_DRY, F_COLOR, F_POLICY, F_SEED, F_FRAMES]),
        Item("real_run", "실물 대화형", "real_run", fields=[F_BACKEND, F_DRY, F_SEED, F_FRAMES]),
        Item("h_sim", "시뮬·마스킹", header=True),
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
        self.scr, self.items = scr, make_items()
        self.sel = next(i for i, it in enumerate(self.items) if not it.header)
        self.list_top = 0              # first row of the (scrolling) left list
        self.msg, self.msg_t, self.mode = "", 0.0, "main"      # main | input | form | devices | help | info | quit
        self.buf, self.form_i, self.quit = "", 0, False
        self.anchor = None             # log scroll: None = follow the newest line, else (absolute log line, wrap row)
        self._view = ([], 0, 0)        # last drawn log: (row ids [(line, wrap row)], visible rows, top row)
        self._wrap = {}                # job name -> (width, {absolute line: wrapped rows})
        self.mouse = False
        self.devs = None
        self.colors = {}
        self._init_colors()

    @property
    def jobs(self):
        return [it.job for it in self.items if it.job]

    def _init_colors(self):
        names = {"run": curses.COLOR_GREEN, "err": curses.COLOR_RED, "ok": curses.COLOR_CYAN,
                 "head": curses.COLOR_YELLOW, "dim": curses.COLOR_WHITE, "alert": curses.COLOR_RED,
                 "blue": curses.COLOR_BLUE, "mag": curses.COLOR_MAGENTA}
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
        live, tj = self.live(), self.teleop
        if live or tj.running:                             # the real arm is live: the stop key fills the top bar
            names = ", ".join(it.label + (" dry-run" if it.values.get("dry_run") == "yes" else "") for it in live)
            bar = (f" ■ {names} 실행 중 ■   Space = 비상 정지 (SIGINT)   ■ " if live else
                   " ■ 키보드 조종 중 ■   Space = 정지 (제자리)   " + ("조종 키 켜짐 · Esc 끄기 ■ " if self.mode == "control"
                                                              else "Enter = 조종 키 ■ "))
            self.put(0, 0, " " * ((w - dw(bar)) // 2) + bar, w, self.colors["alert"] | curses.A_BOLD | curses.A_REVERSE)
        else:
            self.put(0, 0, " air-pnp TUI   ↑↓ 선택  Enter 시작  s 중지  i 입력  휠/[ ] 로그  w 저장  d 장치  ? 도움말  q 종료",
                     w, curses.A_REVERSE)
        lw = max(24, min(30, w // 3))
        body_h = h - 3
        # ---- left: job list in groups (scrolls when the terminal is short)
        if self.sel < self.list_top + 1:
            self.list_top = max(0, self.sel - 1)          # keep the group header above the selection in view
        elif self.sel >= self.list_top + body_h:
            self.list_top = self.sel - body_h + 1
        for i, it in enumerate(self.items[self.list_top:self.list_top + body_h]):
            i += self.list_top
            y = 1 + i - self.list_top
            if it.header:
                self.put(y, 0, f"─ {it.label} " + "─" * lw, lw - 1, self.colors["head"])
                continue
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
        info = {"real_run": REAL_INFO, "teleop": TELEOP_INFO, "conncheck": CHECK_INFO, "config": CONFIG_INFO}.get(it.kind)
        if it.kind == "stage":
            info = (STAGE_INFO[it.fixed["stage"]],) + (STAGE_COMMON if it.fixed["stage"] not in ("perceive", "choose") else STAGE_COMMON[:1])
        if info and it.job.stats:                         # it ran: keep the room for its panel and log
            info = () if it.kind in ("conncheck", "config") or it.fixed.get("stage") == "choose" else info[:1]
        if info and not it.job.running:
            for k, line in enumerate(info):
                for r in wrap(line, rw):
                    self.put(y, x, r, rw, (self.colors["err"] if it.moving else self.colors["head"]) if k == 0 else 0)
                    y += 1
        y = self.draw_job(it, x, y, rw, 1 + body_h)
        # ---- bottom
        self.put(h - 2, 0, "─" * w, w, self.colors["dim"])
        if self.mode == "input":
            prompt = f"{(getattr(self, 'target', None) or it).label}> "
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
            if self.mode == "control":
                msg = CONTROL_HINT if time.time() - self.msg_t >= 3 else self.msg
            ai = self.asking()
            ask = self.question(ai) if ai else ""
            if ask and not (self.msg and time.time() - self.msg_t < 8):
                msg = f"확인 질문{'' if ai is it else f' ({ai.label})'}: i 누르고 y 또는 n 입력 ({ask})"
            self.put(h - 1, 0, msg, w, self.colors["err"] | curses.A_BOLD if (msg.startswith("✗") or ask) else 0)
        if self.mode in ("form", "devices", "help", "quit", "confirm"):
            getattr(self, f"draw_{self.mode}")(h, w)
        scr.noutrefresh()
        curses.doupdate()

    @property
    def real_run(self) -> Job:
        return next(it.job for it in self.items if it.kind == "real_run")

    def live(self) -> list[Item]:
        """Running jobs that drive the real pipeline (real run, stages) or may drive the gripper (Config):
        Space / s = SIGINT."""
        return [it for it in self.items if (it.kind in procs.INTERRUPT_FIRST or it.kind == "config") and it.job.running]

    def asking(self) -> Item | None:
        """The item whose program waits for a y/n answer: the selected one first, else any running real job."""
        cur = self.items[self.sel]
        if self.question(cur):
            return cur
        return next((it for it in self.live() if self.question(it)), None)

    @property
    def teleop(self) -> Job:
        return next(it.job for it in self.items if it.kind == "teleop")

    def question(self, it: Item) -> str:
        """The pending y/n question of a running sim / real job (its unterminated prompt), else ''."""
        j = it.job
        if j is None or not j.running or it.kind not in ("real", "real_run", "stage", "config"):
            return ""
        p = j.partial.rstrip()
        return p[-40:] if p.endswith(("[y/N]", "[Y/n]")) else ""

    def default_hint(self, it: Item) -> str:
        if it.header or it.job is None:
            return ""
        if it.kind == "real_run" and it.job.running:
            return "Space/s: 비상 정지 (SIGINT)   i: 색/명령 입력 (빨강, r, q)"
        if it.kind == "stage" and it.job.running:
            return "Space/s: 비상 정지 (SIGINT → 자세 유지)   i: 확인 질문에 y/n"
        if it.kind == "config" and it.job.running:
            return "Enter: 다음/확인   i: 번호·값·y/n 입력 (s 건너뛰기, w 저장, q 끝)   Space: 그리퍼 정지"
        if it.kind in ("stage", "conncheck", "config") and not it.job.running and it.job.stats:
            d = it.job.stats.get("dir", "")
            return f"Enter: 다시 실행 (옵션 폼)   결과 폴더: {d}   w: 로그 저장"
        if it.kind == "teleop" and it.job.running:
            return "Enter: 조종 키 켜기   Space: 정지   s: 종료 (자세 유지)   i: 명령 (jog_speed=0.4, home, status)"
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
        if it.kind == "teleop" and j.running:
            y = self.draw_teleop(j, x, y, rw)
        if it.kind == "conncheck" and j.stats and j.stats.get("type") == "conncheck":
            y = self.draw_conncheck(j, x, y, rw)
        if it.kind == "stage" and j.stats and j.stats.get("type") == "stage":
            y = self.draw_stage(j, x, y, rw)
        if it.kind == "config" and j.stats and j.stats.get("type") == "config":
            y = self.draw_config(j, x, y, rw)
        title_y = y
        y += 1
        ids, texts = self.log_rows(j, rw)
        n = bottom - y
        if n <= 0:
            return y
        last_top = max(0, len(ids) - n)
        top = last_top
        if self.anchor is not None:                       # content-anchored: new lines do not move the view
            top = next((i for i, a in enumerate(ids) if a >= self.anchor), 0)
            if top >= last_top:
                top, self.anchor = last_top, None         # reached the bottom: follow again
        self._view = (ids, n, top)
        pos = f"{top + 1}–{min(top + n, len(ids))}/{len(ids)}" if ids else "0/0"
        title = f"─ 로그 {pos} "
        self.put(title_y, x, title + "─" * rw, rw, self.colors["head"] if self.anchor is not None else self.colors["dim"])
        for r in texts[top:top + n]:
            attr = self.colors["err"] if re.search(r"Error|Traceback|오류|실패|✗", r) else (
                self.colors["run"] if re.search(r"성공|✓", r) else 0)
            self.put(y, x, r, rw, attr)
            y += 1
        return y

    def log_rows(self, j: Job, rw):
        """All log lines wrapped to rw cells: (row ids [(absolute line, wrap row)], row texts). Wrapping is cached
        per line, so 2000 lines cost nothing per frame."""
        width, cache = self._wrap.get(j.name, (None, {}))
        if width != rw:
            cache = {}
        lines, first = list(j.log), j.log.first
        ids, texts, keep = [], [], {}
        for i, line in enumerate(lines):
            a = first + i
            rows = cache.get(a) or wrap(clean(line), rw)
            keep[a] = rows
            ids += [(a, k) for k in range(len(rows))]
            texts += rows
        self._wrap[j.name] = (rw, keep)
        if j.partial and j.running:                       # an unanswered prompt (not cached: it grows)
            rows = wrap(clean(j.partial), rw)
            ids += [(j.log.total, k) for k in range(len(rows))]
            texts += rows
        return ids, texts

    def scroll(self, delta=None, to=None):
        """Move the log view by delta rows (negative = older) or to 'top' / 'end'."""
        ids, n, top = self._view
        last_top = max(0, len(ids) - n)
        if to == "end":
            self.anchor = None
            return
        new = 0 if to == "top" else max(0, min(top + delta, last_top))
        self.anchor = None if new >= last_top else ids[new]

    def scroll_key(self, k, text_mode=False) -> bool:
        """Log scrolling keys; text_mode (input line / control keys): only keys that cannot be typed text."""
        _, n, _ = self._view
        half = max(1, n // 2)
        moves = {WHEEL_UP: -3, WHEEL_DOWN: 3, curses.KEY_SR: -1, curses.KEY_SF: 1}
        if not text_mode:
            moves.update({"[": -5, "]": 5, curses.KEY_PPAGE: -half, curses.KEY_NPAGE: half})
        if k in moves:
            self.scroll(moves[k])
        elif k == curses.KEY_HOME or (k == "g" and not text_mode):
            self.scroll(to="top")
        elif k == curses.KEY_END or (k == "G" and not text_mode):
            self.scroll(to="end")
        else:
            return False
        return True

    def save_log(self, it: Item):
        j = it.job
        if not j.log:
            self.say("저장할 로그가 없어요")
            return
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"{it.key}_{time.strftime('%Y%m%d_%H%M%S')}.log"
            st, _ = state_text(j)
            head = [f"# {it.label} ({it.key})  상태: {st}  저장: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                    f"# 명령: {' '.join(j.cmd)}"]
            if j.log.first:
                head.append(f"# (앞부분 {j.log.first}줄은 버퍼 {procs.LOG_LINES}줄을 넘어 잘림)")
            body = list(j.log) + ([j.partial] if j.partial and j.running else [])
            path.write_text("\n".join(head + [clean(l) for l in body]) + "\n", encoding="utf-8")
            self.say(f"로그 저장: {path.relative_to(procs.ROOT)} ({len(body)}줄)")
        except OSError as e:
            self.say(f"✗ 로그 저장 실패: {e}")

    def set_mouse(self, on: bool):
        if not hasattr(curses, "mousemask"):
            return
        mask = 0
        if on:
            for b in ("BUTTON4_PRESSED", "BUTTON5_PRESSED"):
                mask |= getattr(curses, b, 0)
        try:
            curses.mousemask(mask)
            curses.mouseinterval(0)
        except curses.error:
            on = False
        self.mouse = on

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

    def draw_teleop(self, j: Job, x, y, rw) -> int:
        s = j.stats
        if not s or s.get("type") != "teleop":
            self.put(y, x, "연결 확인 중…", rw, self.colors["dim"])
            return y + 1
        stale = time.time() - j.stats_t > 2
        mode = {"hold": "정지(유지)", "jog": "조종", "home": "홈 이동 중"}.get(s["mode"], s["mode"])
        self.put(y, x, f"상태 {mode}" + (f" · {s['note']}" if s.get("note") else "") + ("   (갱신 멈춤)" if stale else ""),
                 rw, self.colors["err"] if stale else self.colors["head"] | curses.A_BOLD)
        y += 1
        self.put(y, x, pad("관절", 16) + "   현재    목표      한계        홈  키", rw, self.colors["dim"])
        y += 1
        for i, n in enumerate(s["names"]):
            near = min(s["q"][i] - s["lo"][i], s["hi"][i] - s["q"][i]) < 5
            line = (f"{pad(f'J{i + 1} {n}', 16)} {s['q'][i]:7.1f} {s['tgt'][i]:7.1f} {s['lo'][i]:5.0f}..{s['hi'][i]:<4.0f}"
                    f" {s['home'][i]:6.1f}  {JOINT_KEYS[i] if i < len(JOINT_KEYS) else ''}")
            self.put(y, x, line, rw, self.colors["err"] if near else 0)
            y += 1
        g = (f"{s['grip_pct']:.0f}% (열림 {s['grip']:.2f})" if s.get("grip_ok") else f"{s['grip_pct']:.0f}% (보정 전: 못 움직임)")
        self.put(y, x, f"그리퍼 {g}  {s['current_mA']} mA   o/c 한 칸 · O/C 끝까지", rw)
        y += 1
        t = s["tcp_mm"]
        self.put(y, x, f"TCP x {t[0]} y {t[1]} z {t[2]} mm   ↑↓ x · ←→ y · u/j z", rw)
        y += 1
        pr = s["params"]
        self.put(y, x, f"속도 조종 {pr['jog_speed']:.2f} (+/-) · 홈 {pr['home_speed']:.2f} (,/.) rad/s · 최대 "
                       f"{s['max_joint_vel']:g} · 스텝 {pr['step_deg']:g}° / {pr['step_mm']:g} mm ([/])", rw, self.colors["ok"])
        y += 1
        self.put(y, x, f"안전: 재동기 {s['resyncs']} · 바닥 정지 {s['floor_holds']} · 관절 한계 {s['clipped']}   "
                       f"h 홈 · P 저장 · {s['backend']}", rw, self.colors["dim"])
        return y + 1

    ST_COLOR = {"PASS": "run", "FAIL": "err", "WARN": "head", "SKIP": "dim", "RUN": "ok", "": "dim"}

    def draw_conncheck(self, j: Job, x, y, rw) -> int:
        s = j.stats
        for st in s["steps"]:
            k = st["status"] or ""
            mark = {"PASS": "PASS", "FAIL": "FAIL", "WARN": "WARN", "SKIP": "SKIP", "RUN": "▶ …"}.get(k, "  · ")
            line = f"{st['n']} {pad(st['title'], 12)} {mark:<4} " + (f"{st['dt']:4.1f}s {st['detail']}" if k and k != "RUN" else "")
            attr = self.colors[self.ST_COLOR.get(k, "dim")] | (curses.A_BOLD if k in ("FAIL", "RUN") else 0)
            self.put(y, x, line, rw, attr)
            y += 1
        done = s.get("done")
        self.put(y, x, ("결과: " if done else "결과 폴더: ") + s.get("dir", "") + ("/summary.txt" if done else ""), rw,
                 self.colors["ok"])
        return y + 1

    CFG_COLOR = {"empty": "err", "fail": "err", "todo": "head", "set": "dim", "measured": "ok", "saved": "run",
                 "skipped": "dim"}

    def draw_config(self, j: Job, x, y, rw) -> int:
        """Config: every item with its state / value, the current one marked, the pending (unsaved) count."""
        s = j.stats
        for r in s["items"]:
            cur = s.get("cur") is not None and r["n"] - 1 == s["cur"]
            line = (f"{'▶' if cur else ' '}{r['n']} {pad(r['title'], 17)} {pad(r['label'], 12)} {r['value']}")
            attr = self.colors[self.CFG_COLOR.get(r["status"], "dim")] | (curses.A_BOLD if cur or r["req"] and
                                                                         r["status"] == "empty" else 0)
            self.put(y, x, line, rw, attr)
            y += 1
        pend = s.get("pending", 0)
        self.put(y, x, (f"저장 안 한 값 {pend}개 (w = 미리보기 후 저장)" if pend else "저장 안 한 값 없음")
                 + f"   결과: {s.get('dir', '')}", rw, self.colors["head"] if pend else self.colors["dim"])
        return y + 1

    MAP_COLOR = {"r": ("err", 0), "o": ("head", 0), "y": ("head", 1), "g": ("run", 0), "b": ("blue", 1),
                 "p": ("mag", 0), "~": ("dim", 0), "@": ("dim", 2)}

    def draw_map(self, rows, x, y, rw) -> int:
        """choose: the masked overview as colored letters (@ = the chosen object, ~ = the bowl)."""
        self.put(y, x, "┌" + "─" * len(rows[0]) + "┐", rw, self.colors["dim"])
        for r in rows:
            y += 1
            self.put(y, x, "│" + " " * len(r) + "│", rw, self.colors["dim"])
            k = 0
            while k < len(r):
                e = k
                while e < len(r) and r[e] == r[k]:
                    e += 1
                if r[k] != " " and x + 1 + k < x + rw:
                    ck, bold = self.MAP_COLOR.get(r[k], ("dim", 0))
                    attr = self.colors[ck] | (curses.A_BOLD if bold == 1 else 0) | \
                        (curses.A_REVERSE | curses.A_BOLD if bold == 2 else 0)
                    self.put(y, x + 1 + k, r[k:e], min(e - k, rw - 1 - k), attr)
                k = e
        self.put(y + 1, x, "└" + "─" * len(rows[0]) + "┘", rw, self.colors["dim"])
        return y + 2

    def draw_stage(self, j: Job, x, y, rw) -> int:
        s = j.stats
        self.put(y, x, f"단계: {s.get('phase', '')}   backend {s.get('backend')}" + ("   DRY-RUN" if s.get("dry_run") else ""),
                 rw, self.colors["head"] | curses.A_BOLD)
        y += 1
        if s.get("map"):                                  # choose: the masked screen instead of the step list
            self.put(y, x, (s.get("target") or "") + "   (r o y g b p 큐브, ~ 그릇)", rw, self.colors["run"])
            y = self.draw_map(s["map"], x, y + 1, rw)
            self.put(y, x, f"이미지: {s.get('dir', '')}/choose_masked.png", rw, self.colors["ok"])
            return y + 1
        for st in s.get("steps", [])[-6:]:
            self.put(y, x, f"{'✓' if st['ok'] else '✗'} {st['step']}: {st['reason']}", rw,
                     self.colors["run"] if st["ok"] else self.colors["err"])
            y += 1
        self.put(y, x, f"결과 폴더: {s.get('dir', '')}", rw, self.colors["ok"])
        return y + 1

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
        if self.live():
            lines.insert(1, f"{', '.join(it.label for it in self.live())}: SIGINT로 정지 → 홈 복귀 없이 현재 자세 유지 후 종료")
        if self.teleop.running:
            lines.insert(1, "키보드 조종: SIGINT로 정지 → 현재 자세 유지 후 종료")
        y, x, iw, _ = self.box(h, w, "종료", lines)
        for i, l in enumerate(lines):
            self.put(y + i, x, l, iw)

    def form_fields(self, it: Item):
        f = it.fields
        if it.kind == "mask":                          # hide fields that do not apply to the chosen source
            src = it.values.get("source", "device")
            f = [x for x in f if not ((src == "device" and x[0] == "file") or
                                      (src != "device" and x[0] in ("device", "resolution")))]
        if "backend" in it.values:                     # seed only for sim, frames only for fake
            b = it.values.get("backend")
            f = [x for x in f if not ((x[0] == "seed" and b != "sim") or (x[0] == "frames" and b != "fake"))]
        return f

    def draw_form(self, h, w):
        it = self.items[self.sel]
        fields = self.form_fields(it)
        hint = ("Enter → 'yes' 확인 후 시작 (실물이 움직여요)" if it.moving else "Enter 시작") + " · Esc 취소 · ←/→ 값 · 글자 입력"
        lines = [f"{lab}" for _, lab, _, _ in fields] + ["", hint]
        y, x, iw, ih = self.box(h, w, f"{it.label} 시작", lines, bh=len(fields) + 4, bw=min(w - 4, 70))
        lab_w = min(max(dw(f[1]) for f in fields) + 1, iw // 2)
        for i, (name, lab, choices, _) in enumerate(fields):
            val = it.values.get(name, "")
            shown = (f"◀ {val} ▶" if choices is not None else f"[{val}]")
            attr = curses.A_REVERSE if i == self.form_i else 0
            self.put(y + i, x, pad(lab, lab_w) + " " + shown, iw, attr)
        self.put(y + ih - 1, x, lines[-1], iw, self.colors["err"] if it.moving else self.colors["dim"])

    def draw_confirm(self, h, w):
        lines = [*YES_PROMPT, "", "> " + self.buf]
        y, x, iw, _ = self.box(h, w, f"{self.items[self.sel].label} 확인", lines, bw=min(w - 4, 60))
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
        if it.kind == "teleop" and it.job.running:
            self.mode = "control"
            self.say("조종 키 켜짐 (Esc 끄기, Space 정지)")
            return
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
            self.anchor = None
            self.say(f"{it.label} 시작 (PID {it.job.proc.pid})")
        except (ValueError, RuntimeError, OSError) as e:
            self.say(f"✗ {e}")

    def stop(self, it: Item):
        if it.job is None or not it.job.running:
            self.say("실행 중이 아니에요")
            return
        if it.kind in procs.INTERRUPT_FIRST:              # never a q / wait: SIGINT now (= Ctrl-C, holds the pose)
            if it.job.interrupt():
                self.say(f"■ {it.label} 정지: SIGINT → 현재 자세 유지. '홈 복귀?' 질문엔 i로 y/n (s 한 번 더 = 그대로 종료)")
                self.anchor = None
            return
        if it.kind == "config":                           # SIGINT: stops the gripper / leaves the item / ends
            it.job.interrupt()
            self.say("Config: SIGINT → 움직이던 그리퍼 정지·토크 끔 (목록에서 한 번 더 = 끝, 저장 안 한 값이 있으면 물어봄)")
            self.anchor = None
            return
        if it.kind == "teleop":                           # SIGINT now: holds the pose and exits
            it.job.interrupt()
            self.say("키보드 조종 종료: SIGINT → 현재 자세 유지")
            return
        self.say(f"{it.label} 중지 중…")
        threading.Thread(target=it.job.stop, daemon=True).start()

    def teleop_cmd(self, line: str):
        try:                                              # jog keys repeat ~30/s: not logged (the panel shows them)
            self.teleop.send(line, log=line.split()[0] not in ("j", "c", "g"))
        except (RuntimeError, OSError) as e:
            self.say(f"✗ {e}")

    def teleop_param(self, key: str, factor: float):
        """Speed / step keys: scale the value (the last one sent, until the program's stats report it back)."""
        j, mine = self.teleop, getattr(self, "_tp", {})
        cur = (j.stats or {}).get("params", {}).get(key)
        if key in mine and mine[key][1] > j.stats_t - 0.5:
            cur = mine[key][0]
        if cur is None:
            return
        lo, hi = procs.TELEOP_PARAMS[key]
        new = float(f"{min(max(cur * factor, lo), hi):.3g}")
        self._tp = dict(mine, **{key: (new, time.time())})
        self.teleop_cmd(f"{key}={new:g}")

    def key_control(self, k):
        """Control mode: every key goes to the teleop program (one command line per key press / repeat)."""
        if not self.teleop.running:
            self.mode = "main"
            return
        if k in (WHEEL_UP, WHEEL_DOWN, curses.KEY_SR, curses.KEY_SF):
            self.scroll_key(k, text_mode=True)
            return
        if k == "\x1b":
            self.mode = "main"
            self.teleop_cmd("stop")
            self.say("조종 키 꺼짐 (정지)")
        elif k in TELEOP_KEYS:
            self.teleop_cmd(TELEOP_KEYS[k])
        elif k in (curses.KEY_UP, curses.KEY_DOWN, curses.KEY_LEFT, curses.KEY_RIGHT, curses.KEY_PPAGE, curses.KEY_NPAGE):
            self.teleop_cmd({curses.KEY_UP: "c x +", curses.KEY_DOWN: "c x -", curses.KEY_LEFT: "c y +",
                             curses.KEY_RIGHT: "c y -", curses.KEY_PPAGE: "c z +", curses.KEY_NPAGE: "c z -"}[k])
        elif k in ("+", "="):
            self.teleop_param("jog_speed", 1.25)
        elif k == "-":
            self.teleop_param("jog_speed", 0.8)
        elif k == ".":
            self.teleop_param("home_speed", 1.25)
        elif k == ",":
            self.teleop_param("home_speed", 0.8)
        elif k in ("]", "["):
            f = 1.5 if k == "]" else 1 / 1.5
            self.teleop_param("step_deg", f)
            self.teleop_param("step_mm", f)
        elif isinstance(k, str) and k.isprintable():
            self.say(f"조종 키가 아니에요: {k!r}  (Esc = 조종 키 끄기)")

    def emergency(self):
        hit = [it.label for it in self.live() if it.job.interrupt()]
        if hit:
            self.say(f"■ 정지 ({', '.join(hit)}): SIGINT → 현재 자세 유지. '홈 복귀?' 질문엔 i로 y/n "
                     "(Space 한 번 더 = 그대로 종료)")
            self.anchor = None

    def key_main(self, k):
        it = self.items[self.sel]
        if k in (curses.KEY_UP, "k", curses.KEY_DOWN, "j"):
            d = -1 if k in (curses.KEY_UP, "k") else 1
            i = (self.sel + d) % len(self.items)
            while self.items[i].header:                     # group headers are not selectable
                i = (i + d) % len(self.items)
            self.sel, self.anchor = i, None
        elif k in ("\n", "\r", curses.KEY_ENTER):
            if it.kind == "config" and it.job.running:      # Enter = the wizard's Enter (next / confirm)
                try:
                    it.job.send("")
                    self.anchor = None
                except (RuntimeError, OSError) as e:
                    self.say(f"✗ {e}")
            else:
                self.open_form()
        elif k == "s":
            self.stop(it)
        elif k == "i":
            ai = self.asking()
            if it.kind in ("sim", "real", "real_run", "teleop", "stage", "config") and it.job.running:
                self.mode, self.buf, self.target = "input", "", it
            elif ai is not None:                            # answer the question of another running real job
                self.mode, self.buf, self.target = "input", "", ai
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
        elif self.scroll_key(k):
            pass
        elif k == "w":
            self.save_log(it)
        elif k == "m":
            self.set_mouse(not self.mouse)
            self.say("마우스 캡처 켜짐: 휠 = 로그 스크롤 (복사: Shift+드래그)" if self.mouse else
                     "마우스 캡처 꺼짐: 터미널 기본 선택/복사 (로그는 [ ] PgUp/PgDn)")

    def key_input(self, k):
        it = getattr(self, "target", None) or self.items[self.sel]
        if self.scroll_key(k, text_mode=True):
            return
        if k == "\x1b":
            self.mode = "main"
        elif k in ("\n", "\r", curses.KEY_ENTER):
            text, self.mode = self.buf.strip(), "main"
            if text or it.kind == "config":
                try:
                    it.job.send(text)
                    self.anchor = None
                    self.say(f"보냄: {text}")
                except (RuntimeError, OSError) as e:
                    self.say(f"✗ {e}")
        elif k in (curses.KEY_BACKSPACE, "\x7f", "\b"):
            self.buf = self.buf[:-1]
        elif k == "\x15":                                   # Ctrl-U
            self.buf = ""
        elif isinstance(k, str) and k.isprintable() and len(self.buf) < 200:
            self.buf += k

    @staticmethod
    def _on_robot(it: Item) -> bool:
        return it.kind == "conncheck" or (it.kind in ROBOT_KINDS and it.values.get("backend", "omx") == "omx")

    def busy(self, it: Item) -> list[str]:
        """Other running jobs on the same robot / cameras (one serial port, one process per camera)."""
        if not self._on_robot(it):
            return []
        return [o.label for o in self.items if o is not it and o.job is not None and o.job.running
                and (self._on_robot(o) or o.kind == "mask")]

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
            busy = self.busy(it)
            if busy:
                self.say(f"✗ 먼저 중지하세요 (같은 로봇/카메라): {', '.join(busy)}")
            elif it.moving:                                 # the typed-'yes' modal comes first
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
        if k is None:                                       # mouse event that is not the wheel
            return
        if k == curses.KEY_RESIZE:
            curses.update_lines_cols()
            self.scr.clear()                    # full repaint: terminals (Windows Terminal) reflow on resize
            return
        if k == " " and self.live() and self.mode != "confirm":
            self.mode = "main"                              # emergency stop from any screen (input line included)
            self.emergency()
            return
        if k == " " and self.teleop.running and self.mode != "confirm":
            if self.mode != "control":                      # stop here from any screen; control mode stays on
                self.mode = "main"
            self.teleop_cmd("stop")
            self.say("■ 정지: 그 자리 유지 (조종 계속 가능)")
            return
        if self.mode == "confirm":
            if k == "\x1b":
                self.mode = "main"
                self.say(f"{self.items[self.sel].label} 취소")
            elif k in ("\n", "\r", curses.KEY_ENTER):
                ok, self.mode = self.buf == "yes", "main"
                if ok:
                    self.start(self.items[self.sel])
                else:
                    self.say(f"{self.items[self.sel].label} 취소 (yes 를 정확히 입력해야 시작해요)")
            elif k in (curses.KEY_BACKSPACE, "\x7f", "\b"):
                self.buf = self.buf[:-1]
            elif isinstance(k, str) and k.isprintable() and len(self.buf) < 20:
                self.buf += k
            return
        if self.mode == "main":
            self.key_main(k)
        elif self.mode == "control":
            self.key_control(k)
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
        if k == curses.KEY_MOUSE:
            try:
                b = curses.getmouse()[4]
            except curses.error:
                return None
            if b & getattr(curses, "BUTTON4_PRESSED", 0):
                return WHEEL_UP
            if b & getattr(curses, "BUTTON5_PRESSED", 0):
                return WHEEL_DOWN
            return None
        if k != "\x1b":
            return k
        seq = ""
        self.scr.timeout(30)
        try:
            while len(seq) < 16:
                c = self.scr.get_wch()
                if not isinstance(c, str):
                    break
                seq += c
                if seq == "[M":                            # X10 mouse report: 3 raw bytes follow
                    for _ in range(3):
                        seq += self.scr.get_wch()
                    break
                if len(seq) > 1 and (seq[-1].isalpha() or seq[-1] == "~"):
                    break
        except (curses.error, TypeError):
            pass
        finally:
            self.scr.timeout(250)
        if not seq:
            return "\x1b"
        m = re.fullmatch(r"\[<(\d+);\d+;\d+[Mm]", seq)            # SGR mouse report
        btn = int(m.group(1)) if m else (ord(seq[2]) - 32 if seq.startswith("[M") and len(seq) == 5 else None)
        if btn is not None:
            return {64: WHEEL_UP, 65: WHEEL_DOWN}.get(btn & ~0x1c)   # wheel (any modifier), else ignored
        return ESC_SEQ.get(seq[1:] if seq[0] in "[O" else "", "\x1b" if seq else "")

    def run(self):
        self.scr.timeout(250)
        self.scr.keypad(True)
        self.scr.idcok(False)          # no insert/delete-char shortcuts: they misplace wide (Hangul) cells on some terminals
        self.set_mouse(True)           # wheel = log scroll (m toggles; terminal text selection: Shift+drag)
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
                    "4~": curses.KEY_END, "1~": curses.KEY_HOME, "Z": curses.KEY_BTAB,
                    "1;2A": curses.KEY_SR, "1;2B": curses.KEY_SF})      # Shift+Up / Shift+Down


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
