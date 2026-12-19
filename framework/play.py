"""Interactive program: a random scene in the MuJoCo viewer; type a color (or a command) and the robot puts that cube
into the bowl.

    ./run_framework.sh                 random scene (the seed is printed), viewer if there is a display
    ./run_framework.sh --seed 120903   that scene
    ./run_framework.sh --no-viewer --video out.mp4
    ./run_framework.sh --web           browser viewer on 127.0.0.1:8080 (Mac: ssh -L 8080:localhost:8080 <host>)

At the prompt: a color word (빨강 / 빨간 / red / 노랑 / ...), a sentence ("파란 큐브 그릇에 넣어"), "전부";
새 장면 / reset / r = new random scene; help / ? = usage; q / 종료 = quit.
The scene is perceived from the cameras only (GT-free, like python -m framework); the remaining colors in the prompt
come from the overview camera too."""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

from . import ROOT  # noqa: F401  (sets sys.path for main/)
from .__main__ import QUIT, _json_default
from .app import add_args, build_robot, save_video
from .executor import execute
from .parser import KO_NAME, make_parser
from .skills import SkillFailed, detect_bowl, in_bowl

RESET = {"새 장면", "새장면", "reset", "r", "리셋", "다시", "new"}
HELP = {"help", "?", "h", "도움말", "도움", "사용법"}

USAGE = """사용법
  색 한 단어          빨강 / 빨간 / red, 주황 / orange, 노랑 / yellow, 초록 / green, 파랑 / blue, 보라 / purple
  문장               "파란 큐브 그릇에 넣어", "put the red cube in the bowl", "빨간 거랑 노란 거 넣어"
  전부               "전부" / "빨간 거 전부" / "all"  (닿을 수 있는 큐브를 하나씩)
  새 장면 / reset / r 새 랜덤 장면
  help / ?           이 도움말
  q / 종료            끝내기"""


def new_seed() -> int:
    return random.SystemRandom().randrange(1_000_000)


def open_viewer(env):
    """Passive MuJoCo viewer, or None (with the reason printed): no display, or the viewer failed to start."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("[viewer] 디스플레이가 없어요(DISPLAY 없음). 창 없이 계속합니다. (--video 로 영상 저장 가능)")
        return None
    try:
        import warnings

        import glfw                    # mujoco.viewer exits the process (not an exception) when GLFW cannot start
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not glfw.init():
                print("[viewer] 창을 열지 못했어요 (GLFW 초기화 실패: 디스플레이 확인). 창 없이 계속합니다.")
                return None
        import mujoco.viewer
        return mujoco.viewer.launch_passive(env.model, env.data)
    except Exception as e:                                       # noqa: BLE001
        print(f"[viewer] 창을 열지 못했어요 ({type(e).__name__}: {e}). 창 없이 계속합니다.")
        return None


class WebView:
    """MuJoCo web viewer (mujoco.studio, gfx='web'), with the passive viewer's is_running() / sync() / close() so the
    Recorder drives it like the GLFW viewer. Bound to 127.0.0.1 only (private=True).

    The viewer is fed a COPY of env.data (mj_copyData into a shadow MjData): whatever the browser does (perturb,
    reset, option edits) can only touch the copy, so the policy run is the same with or without the web view.
    pace > 0: sync() sleeps so the sim runs at most `pace` x real time (sleep only, no effect on the result)."""

    def __init__(self, env, port: int, pace: float = 1.0, tries: int = 10, camera: str = "overview"):
        import mujoco
        from mujoco.studio import launch_passive, viewer_protocol
        self.env, self.pace, self._mj = env, pace, mujoco
        # the viewer binds in its own thread and a taken port only surfaces later: pick a free port first
        free = [p for p in range(port, port + tries) if _port_free(p)]
        if not free:
            raise RuntimeError(f"포트 {port}-{port + tries - 1}가 모두 사용 중이에요")
        self.port = free[0]
        if self.port != port:
            print(f"[web] 포트 {port}는 사용 중이라 {self.port}를 씁니다.")
        self.cam_plugin = None
        if camera != "free":                   # free: the viewer's default (free) camera, no plugin
            from .webcam import StartCamera
            self.cam_plugin = StartCamera(camera)
        self.h = launch_passive.launch(viewer_protocol.ViewerConfig(gfx="web", http_port=self.port, private=True),
                                       plugins=[self.cam_plugin] if self.cam_plugin else None)
        self.model = None
        self.set_model()
        time.sleep(0.5)
        if not self.h.is_running():            # re-raises a viewer-thread error (e.g. the port was taken just now)
            raise RuntimeError("웹 뷰어가 시작되지 않았어요")

    def set_model(self):
        """(Re)publish env.model; called at start and after every new scene."""
        m = self.env.model
        if m is not self.model:
            self.model, self.shadow = m, self._mj.MjData(m)
        self._mj.mj_copyData(self.shadow, m, self.env.data)
        if self.h is not None:
            self.h.set_model(m, data=self.shadow)
        self._t0 = None

    def is_running(self) -> bool:
        """False (the program goes on without the viewer) also when the viewer thread died."""
        try:
            return self.h is not None and self.h.is_running()
        except Exception as e:                                   # noqa: BLE001
            print(f"\n[web] 웹 뷰어 오류 ({type(e).__name__}: {e})")
            self.h = None
            return False

    def sync(self):
        try:
            self._sync()
        except Exception as e:                                   # noqa: BLE001
            print(f"\n[web] 웹 뷰어 오류 ({type(e).__name__}: {e}). 뷰어 없이 계속합니다.")
            self.h = None

    def _sync(self):
        if self.env.model is not self.model:
            self.set_model()
        self._mj.mj_copyData(self.shadow, self.model, self.env.data)
        self.h.sync(self.model, self.shadow)
        if self.pace > 0:                      # sim time vs wall clock; re-anchor when time jumps back (reset)
            t, w = float(self.env.data.time), time.perf_counter()
            if self._t0 is None or t < self._t0[0]:
                self._t0 = (t, w)
            ahead = (t - self._t0[0]) / self.pace - (w - self._t0[1])
            if ahead > 0:
                time.sleep(min(ahead, 0.5))
            elif ahead < -0.5:                 # fell behind (perception, policy inference): don't catch up
                self._t0 = (t, w)

    def close(self):
        if self.h is not None:
            h, self.h = self.h, None
            try:
                h.close()
            except Exception:                                    # noqa: BLE001
                pass


def _port_free(port: int) -> bool:
    """Same bind as mujoco.studio's (127.0.0.1, SO_REUSEADDR); True if it would succeed now."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def open_web(env, port: int, pace: float, camera: str = "overview"):
    try:
        v = WebView(env, port, pace, camera=camera)
    except Exception as e:                                       # noqa: BLE001
        print(f"[web] 웹 뷰어를 열지 못했어요 ({type(e).__name__}: {e}). 뷰어 없이 계속합니다.")
        return None
    host = socket.gethostname()
    print(f"[web] 웹 뷰어: http://localhost:{v.port}/  (이 컴퓨터 127.0.0.1 에서만 열림)\n"
          f"[web] 맥에서: ssh -L {v.port}:localhost:{v.port} <user>@{host}  → 브라우저에서 http://localhost:{v.port}/\n"
          f"[web] 시작 카메라: {camera} (--web-camera overview|topdown|wrist|free)")
    return v


def sync_viewer(R):
    v = getattr(R.rec, "viewer", None)
    if v is None:
        return
    if v.is_running():
        v.sync()
    else:
        R.rec.viewer = R.viewer = None
        print("[viewer] 창이 닫혔어요. 창 없이 계속합니다.")


def scene_colors(R) -> str:
    """Cubes left outside the perceived bowl, per color, from the overview camera (no GT)."""
    if R.bowl is None:
        try:
            detect_bowl(R, "home")
        except SkillFailed:
            pass
    rgb = R.env.render("overview")
    parts = []
    for c in R.env.cfg.cubes.colors:
        res = R.finder.find(rgb, c)
        out = [(ok, x) for (ok, _), x in zip(res["reach"], res["xyz_all"]) if not in_bowl(R, x)]
        if not out:
            continue
        n_reach = sum(ok for ok, _ in out)
        s = f"{KO_NAME.get(c, c)}({c}) {len(out)}"
        if n_reach < len(out):
            s += f" [닿지 않음 {len(out) - n_reach}]"
        parts.append(s)
    return ", ".join(parts) if parts else "없음 (모두 그릇 안)"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="./run_framework.sh", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.set_defaults(seed=None)
    ap.add_argument("--no-viewer", action="store_true", help="no MuJoCo viewer window (headless)")
    ap.add_argument("--web", action="store_true",
                    help="MuJoCo web viewer instead of the window, on 127.0.0.1 only (over SSH: "
                         "ssh -L 8080:localhost:8080 <host>, then http://localhost:8080)")
    ap.add_argument("--web-port", type=int, default=8080, help="web viewer port (taken -> the next free one)")
    ap.add_argument("--web-camera", choices=["overview", "topdown", "wrist", "free"], default="overview",
                    help="--web: start camera (a scene camera, or free = the viewer's free camera). Set once; the "
                         "browser can change it afterwards")
    ap.add_argument("--pace", type=float, default=1.0,
                    help="--web: run at most this many x real time so the motion can be watched (0 = as fast as "
                         "possible). Sleep only: the result does not change")
    from .real.run import add_real_args
    add_real_args(ap)
    args = ap.parse_args(argv)
    if args.real:                          # real OMX (framework/real): no MuJoCo, no viewer
        from .real.run import run_real
        return run_real(args)
    want_viewer = not args.no_viewer and not args.web
    args.viewer = False                    # opened below, without exiting when it fails
    seed = new_seed() if args.seed is None else args.seed

    print("정책 로딩 중...")
    R = build_robot(args)
    if want_viewer:
        R.viewer = R.rec.viewer = open_viewer(R.env)
        R.rec.on_close = lambda: print("\n[viewer] 창이 닫혔어요. 창 없이 계속합니다.")
    elif args.web:
        R.viewer = R.rec.viewer = open_web(R.env, args.web_port, args.pace, args.web_camera)
        R.rec.on_close = lambda: print("\n[web] 웹 뷰어가 멈췄어요. 뷰어 없이 계속합니다.")
    if not args.quiet:                     # the one-line "==> ..." below replaces execute's "결과: ..." line
        R.say = lambda *a, **k: None if a and str(a[0]).startswith("결과:") else print(*a, **k)
    parser = make_parser(args.parser, R.env.cfg.cubes.colors)
    log = []

    def reset(s):
        R.reset_scene(s)
        if isinstance(R.viewer, WebView):
            R.viewer.set_model()           # new scene -> publish the model again
        sync_viewer(R)
        print(f"\n새 장면: seed {s}   (같은 장면 다시: ./run_framework.sh --seed {s})")
        log.append({"seed": s, "results": []})

    reset(seed)
    print("색을 입력하면 그 큐브를 그릇에 넣어요. help / ? = 사용법, r = 새 장면, q = 종료")
    try:
        while True:
            try:
                print(f"\n남은 큐브: {scene_colors(R)}")
                line = input("색/명령> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            low = line.lower()
            if low in QUIT:
                break
            if low in HELP:
                print(USAGE)
                continue
            if low in RESET:
                reset(new_seed())
                continue
            try:
                res = execute(R, parser, line)
            except KeyboardInterrupt:
                print("\n중단했어요. (팔이 중간 자세일 수 있어요: r 로 새 장면)")
                continue
            log[-1]["results"].append(res.to_dict())
            sync_viewer(R)
            mark = {"success": "성공", "partial": "일부 성공", "refusal": "거절", "parse_error": "실행 안 함"}.get(res.kind, "실패")
            print(f"==> {mark}: {res.reason}  ({res.wall_s:.0f} s)")
    finally:
        if R.viewer is not None:
            R.viewer.close()
        save_video(args, R)
        if args.log_json:
            Path(args.log_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.log_json).write_text(json.dumps(log, indent=1, default=_json_default, ensure_ascii=False))
        print("종료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
