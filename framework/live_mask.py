"""Live HSV masking viewer for the real cameras (no MuJoCo): source | mask | overlay in one frame, with live HSV tuning.

    python -m framework.live_mask                         overview camera of configs/real.yaml, OpenCV window
    python -m framework.live_mask --camera wrist --web    MJPEG stream on http://127.0.0.1:8081/ (ssh -L 8081:localhost:8081)
    python -m framework.live_mask --device 2 --color red
    python -m framework.live_mask --image overview.png --snapshot out.png     one composite image, then exit
    python -m framework.live_mask --video clip.mp4 --web                      loops the video
    python -m framework.live_mask --stats 0.5                                 text only (SSH): '[stats] {json}' lines

Masks = the pipeline's own HSV segmenter (perception.segment via make_segmenter) with configs/real.yaml
env.perception.hsv / bowl_hsv on top of configs/env.yaml (= the sim defaults when real.yaml leaves them empty).
  mask panel    : raw HSV threshold per color (color_mask; bowl: its HSV range)
  overlay panel : instances after the area / solidity filters (segment / segment_bowl): contour, center, pixel count

Tuning (one HSV range at a time: the selected color and range index):
  window: trackbars H/S/V lo/hi; keys  n = next color, r = next range of that color, s = save YAML, q / Esc = quit
  web   : the form on http://127.0.0.1:<port>/ (applies at once); /yaml = current values; /save = write the YAML file
The YAML (--save, default outputs/live_mask/hsv.yaml) is an `env:` block to paste into configs/real.yaml."""
from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from . import ROOT  # noqa: F401  (sys.path for main/)
from .real.config import RealConfigError, env_config, load_real_config

PALETTE_BGR = {"red": (0, 0, 255), "orange": (0, 128, 255), "yellow": (0, 230, 255), "green": (0, 200, 0),
               "blue": (255, 80, 0), "purple": (255, 0, 170), "bowl": (40, 90, 160)}
CHANNELS = ("H lo", "H hi", "S lo", "S hi", "V lo", "V hi")
HMAX = 179


# ====================================================================== sources
class Source:
    """Frames as RGB uint8. Camera (index / path, like configs/real.yaml cameras), an image (repeated) or a video
    (looped)."""

    def __init__(self, args, rc):
        self.image, self.cap, self.loop = None, None, False
        if args.image:
            img = cv2.imread(args.image)
            if img is None:
                raise SystemExit(f"이미지를 읽지 못했어요: {args.image}")
            self.image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.name = Path(args.image).name
        elif args.video:
            self.cap, self.loop, self.name = cv2.VideoCapture(args.video), True, Path(args.video).name
            if not self.cap.isOpened():
                raise SystemExit(f"영상을 열지 못했어요: {args.video}")
        else:
            c = dict(rc.cameras.get(args.camera) or {}) if rc else {}
            dev = args.device if args.device is not None else c.get("index_or_path", 0)
            dev = int(dev) if str(dev).isdigit() else dev
            self.cap, self.name = cv2.VideoCapture(dev), f"{args.camera if args.device is None else 'device'} {dev}"
            if args.device is not None:                 # --device: real.yaml 값 대신 CLI 값만 사용
                c = {}
            for key in ("width", "height", "fps", "fourcc"):
                if getattr(args, key, None):
                    c[key] = getattr(args, key)
            if c.get("fourcc"):
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*c["fourcc"]))
            for prop, key in ((cv2.CAP_PROP_FRAME_WIDTH, "width"), (cv2.CAP_PROP_FRAME_HEIGHT, "height"),
                              (cv2.CAP_PROP_FPS, "fps")):
                if c.get(key):
                    self.cap.set(prop, c[key])
            if self.cap.isOpened():
                print(f"camera {dev}: {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                      f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {self.cap.get(cv2.CAP_PROP_FPS):.0f}fps", flush=True)
            if not self.cap.isOpened():
                raise SystemExit(f"카메라를 열지 못했어요: {dev} (configs/real.yaml cameras.{args.camera} 또는 --device)")

    def read(self) -> np.ndarray | None:
        if self.image is not None:
            return self.image
        ok, bgr = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = self.cap.read()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None

    def close(self):
        if self.cap is not None:
            self.cap.release()


# ====================================================================== masking + drawing
class Masker:
    def __init__(self, cfg, colors: list[str]):
        from perception.segment import make_segmenter
        self.cfg = cfg
        self.seg = make_segmenter(cfg.perception)       # the pipeline's segmenter (no merged-blob split here)
        self.seg.hsv_ranges = copy.deepcopy(self.seg.hsv_ranges)
        self.seg.bowl_hsv = copy.deepcopy(self.seg.bowl_hsv) or []
        self.colors = colors                             # shown
        self.tunable = list(self.seg.hsv_ranges) + (["bowl"] if self.seg.bowl_hsv else [])
        self.tune = colors[0] if colors[0] in self.tunable else self.tunable[0]
        self.rng = 0
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- HSV ranges
    def ranges(self, key):
        return self.seg.bowl_hsv if key == "bowl" else self.seg.hsv_ranges[key]

    def get(self) -> list[int]:
        lo, hi = self.ranges(self.tune)[self.rng]
        return [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]

    def set(self, vals, key=None, rng=None):
        with self.lock:
            key = key or self.tune
            rng = self.rng if rng is None else rng
            v = [int(x) for x in vals]
            v[0], v[1] = (min(max(x, 0), HMAX) for x in v[:2])
            v[2:] = [min(max(x, 0), 255) for x in v[2:]]
            self.ranges(key)[rng] = [[v[0], v[2], v[4]], [v[1], v[3], v[5]]]

    def select(self, key=None, rng=None):
        if key is not None:
            self.tune, self.rng = key, 0
        if rng is not None:
            self.rng = rng % len(self.ranges(self.tune))

    def yaml(self) -> str:
        import yaml
        d = {"env": {"perception": {"hsv": {c: [[list(map(int, lo)), list(map(int, hi))] for lo, hi in r]
                                            for c, r in self.seg.hsv_ranges.items()},
                                    "bowl_hsv": [[list(map(int, lo)), list(map(int, hi))] for lo, hi in self.seg.bowl_hsv]}}}
        return ("# python -m framework.live_mask: paste into configs/real.yaml (replaces its env: block)\n"
                + yaml.safe_dump(d, default_flow_style=None, sort_keys=False))

    # ---------------------------------------------------------------- one frame
    def process(self, rgb, fps: float, src: str, width: int) -> tuple[np.ndarray, dict]:
        with self.lock:
            raw = np.zeros(rgb.shape[:2] + (3,), np.uint8)
            over = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            stats = {}
            for c in self.colors:
                col = PALETTE_BGR.get(c, (255, 255, 255))
                if c == "bowl":
                    if not self.seg.bowl_hsv:
                        continue
                    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                    m = np.zeros(rgb.shape[:2], np.uint8)
                    for lo, hi in self.seg.bowl_hsv:
                        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
                    m = m > 0
                    inst = self.seg.segment_bowl(rgb)
                else:
                    m = self.seg.color_mask(rgb, c)
                    inst = self.seg.segment(rgb, c)
                raw[m] = col
                stats[c] = {"raw_px": int(m.sum()), "n": len(inst), "px": [int(i.mask.sum()) for i in inst], "c": []}
                for i in inst:
                    cs, _ = cv2.findContours(i.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(over, cs, -1, col, 2)
                    ys, xs = np.nonzero(i.mask)
                    cx, cy = int(xs.mean()), int(ys.mean())
                    stats[c]["c"].append([cx, cy])
                    cv2.circle(over, (cx, cy), 4, (255, 255, 255), -1)
                    cv2.circle(over, (cx, cy), 4, col, 1)
                    _label(over, f"{int(i.mask.sum())}px", (cx + 6, cy - 6), col, 0.4)
            v = self.get()
            tune = f"tune {self.tune}[{self.rng}] H {v[0]}-{v[1]} S {v[2]}-{v[3]} V {v[4]}-{v[5]}"
        panels = [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), raw, over]
        h = int(rgb.shape[0] * width / rgb.shape[1])
        panels = [cv2.resize(p, (width, h), interpolation=cv2.INTER_AREA) for p in panels]
        for p, title in zip(panels, (f"source: {src}", "HSV mask", f"overlay  {fps:4.1f} fps")):
            _label(p, title, (8, 18))
        _label(panels[2], tune, (8, h - 10))
        y = 38
        for c, s in stats.items():
            _label(panels[2], f"{c}: {s['n']} blob(s) {s['px']}  raw {s['raw_px']}px", (8, y), PALETTE_BGR.get(c))
            y += 18
        return np.hstack(panels), stats


def _label(img, text, org, col=None, scale=0.5):
    """Text on a dark translucent box (outlined text renders at a different width in OpenCV 5)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x0, y0, x1, y1 = max(x - 3, 0), max(y - h - 3, 0), min(x + w + 3, img.shape[1]), min(y + base + 2, img.shape[0])
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col or (255, 255, 255), 1, cv2.LINE_AA)


def save_yaml(masker: Masker, path: Path) -> str:
    text = masker.yaml()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)
    print(f"저장: {path}")
    return text


# ====================================================================== OpenCV window
def gui_available() -> bool:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    gui = [ln for ln in cv2.getBuildInformation().splitlines()
           if ln.strip().startswith(("GTK", "QT", "Win32 UI", "Cocoa", "WAYLAND"))]
    return any("YES" in ln for ln in gui)               # opencv-python-headless: none


def run_window(src: Source, masker: Masker, args):
    win = "live_mask (n: next color, r: next range, s: save, q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    state = {"sync": True}

    def on_bar(_):
        if not state["sync"]:
            masker.set([cv2.getTrackbarPos(n, win) for n in CHANNELS])

    for n, mx in zip(CHANNELS, (HMAX, HMAX, 255, 255, 255, 255)):
        cv2.createTrackbar(n, win, 0, mx, on_bar)

    def sync_bars():
        state["sync"] = True
        for n, v in zip(CHANNELS, masker.get()):
            cv2.setTrackbarPos(n, win, v)
        state["sync"] = False

    sync_bars()
    fps, t_last = 0.0, time.perf_counter()
    while True:
        rgb = src.read()
        if rgb is None:
            print("프레임을 읽지 못했어요 (카메라 끊김 / 영상 끝)")
            break
        img, _ = masker.process(rgb, fps, src.name, args.panel_width)
        cv2.imshow(win, img)
        k = cv2.waitKey(1 if src.image is None else 30) & 0xFF
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6) if fps else 1 / max(now - t_last, 1e-6)
        t_last = now
        if k in (ord("q"), 27):
            break
        if k == ord("n"):
            masker.select(key=masker.tunable[(masker.tunable.index(masker.tune) + 1) % len(masker.tunable)])
            sync_bars()
        elif k == ord("r"):
            masker.select(rng=masker.rng + 1)
            sync_bars()
        elif k == ord("s"):
            save_yaml(masker, Path(args.save))
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


# ====================================================================== MJPEG web stream
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>live_mask</title>
<style>body{{font-family:sans-serif;background:#111;color:#ddd;margin:12px}} img{{max-width:100%}}
input[type=number]{{width:4.5em}} form{{margin:8px 0}} a{{color:#8cf}}</style></head><body>
<img src="/stream"><form action="/set" method="get">
color <select name="color">{opts}</select> range <input type="number" name="i" value="{rng}" min="0">
{fields} <button>apply</button></form>
<form action="/select" method="get" style="display:inline">tune <select name="color">{opts}</select>
range <input type="number" name="i" value="{rng}" min="0"> <button>load</button></form>
&nbsp; <a href="/yaml">yaml</a> &nbsp; <a href="/save">save yaml</a> &nbsp; <a href="/snapshot.jpg">snapshot</a>
<p>now tuning <b>{tune}[{rng}]</b>: H {v0}-{v1} S {v2}-{v3} V {v4}-{v5}</p></body></html>"""


class Stream:
    def __init__(self):
        self.jpg, self.n, self.cond = None, 0, threading.Condition()

    def put(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.jpg, self.n = buf.tobytes(), self.n + 1
                self.cond.notify_all()

    def wait(self, n_seen, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.n != n_seen, timeout)
            return self.jpg, self.n


def make_handler(stream: Stream, masker: Masker, args):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype="text/html; charset=utf-8", code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _page(self):
            opts = "".join(f'<option{" selected" if c == masker.tune else ""}>{c}</option>' for c in masker.tunable)
            v = masker.get()
            fields = " ".join(f'{n} <input type="number" name="v{k}" value="{x}" min="0" max="{HMAX if k < 2 else 255}">'
                              for k, (n, x) in enumerate(zip(CHANNELS, v)))
            body = PAGE.format(opts=opts, rng=masker.rng, fields=fields, tune=masker.tune,
                               **{f"v{k}": x for k, x in enumerate(v)})
            self._send(body.encode())

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self._page()
                if u.path in ("/set", "/select"):
                    key = q.get("color", masker.tune)
                    if key not in masker.tunable:
                        return self._send(f"unknown color {key}".encode(), "text/plain; charset=utf-8", 400)
                    masker.select(key=key)
                    masker.select(rng=int(q.get("i", 0)))
                    if u.path == "/set":
                        masker.set([int(q.get(f"v{k}", x)) for k, x in enumerate(masker.get())])
                    self.send_response(303)
                    self.send_header("Location", "/")
                    self.end_headers()
                    return None
                if u.path == "/yaml":
                    return self._send(masker.yaml().encode(), "text/plain; charset=utf-8")
                if u.path == "/save":
                    return self._send(save_yaml(masker, Path(args.save)).encode(), "text/plain; charset=utf-8")
                if u.path == "/snapshot.jpg":
                    jpg, _ = stream.wait(-1)
                    return self._send(jpg or b"", "image/jpeg")
                if u.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    n = -1
                    while True:
                        jpg, n = stream.wait(n)
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return None
            return self._send(b"not found", "text/plain", 404)
    return H


def _free_port(port: int, tries: int = 10) -> int:
    for p in range(port, port + tries):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            s.close()
    raise SystemExit(f"포트 {port}-{port + tries - 1} 가 모두 사용 중이에요")


class StatsPrinter:
    """--stats SEC: one machine-readable line every SEC seconds (for the SSH TUI, framework.tui):
    [stats] {"fps": 29.8, "size": [w, h], "colors": {"red": {"n": 2, "px": [..], "c": [[u, v], ..], "raw_px": ..}}}"""

    def __init__(self, every: float):
        self.every, self.t = every, 0.0

    def __call__(self, stats: dict, fps: float, shape):
        if not self.every or time.time() - self.t < self.every:
            return
        self.t = time.time()
        print("[stats] " + json.dumps({"fps": round(fps, 1), "size": [int(shape[1]), int(shape[0])], "colors": stats},
                                      ensure_ascii=False, separators=(",", ":")), flush=True)


def run_headless(src: Source, masker: Masker, args):
    """--stats without --web: no window, no server; text statistics only (SSH terminal)."""
    out = StatsPrinter(args.stats)
    fps, t_last, t_end = 0.0, time.perf_counter(), (time.time() + args.duration) if args.duration else None
    period = 1 / 15 if src.image is not None else 0.0
    try:
        while t_end is None or time.time() < t_end:
            rgb = src.read()
            if rgb is None:
                print("프레임을 읽지 못했어요 (카메라 끊김 / 영상 끝)", flush=True)
                break
            _, stats = masker.process(rgb, fps, src.name, args.panel_width)
            out(stats, fps, rgb.shape)
            now = time.perf_counter()
            if period:
                time.sleep(max(0.0, period - (now - t_last)))
                now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6) if fps else 1 / max(now - t_last, 1e-6)
            t_last = now
    except KeyboardInterrupt:
        pass


def run_web(src: Source, masker: Masker, args):
    port = _free_port(args.port)
    stream = Stream()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(stream, masker, args))   # localhost only
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[live_mask] http://localhost:{port}/  (127.0.0.1 에서만 열림)\n"
          f"[live_mask] 노트북에서: ssh -L {port}:localhost:{port} <user>@<jetson>  → 브라우저 http://localhost:{port}/",
          flush=True)
    out = StatsPrinter(args.stats)
    fps, t_last, t_end = 0.0, time.perf_counter(), (time.time() + args.duration) if args.duration else None
    period = 1 / 15 if src.image is not None else 0.0                   # a still image: 15 fps is plenty
    try:
        while t_end is None or time.time() < t_end:
            rgb = src.read()
            if rgb is None:
                print("프레임을 읽지 못했어요 (카메라 끊김 / 영상 끝)")
                break
            img, stats = masker.process(rgb, fps, src.name, args.panel_width)
            stream.put(img)
            out(stats, fps, rgb.shape)
            now = time.perf_counter()
            if period:
                time.sleep(max(0.0, period - (now - t_last)))
                now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6) if fps else 1 / max(now - t_last, 1e-6)
            t_last = now
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()


# ====================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m framework.live_mask", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--camera", choices=["overview", "wrist"], default="overview", help="camera of configs/real.yaml")
    g.add_argument("--device", help="camera index or /dev/video path (instead of --camera)")
    g.add_argument("--image", help="test: a still image")
    g.add_argument("--video", help="test: a video file (looped)")
    ap.add_argument("--width", type=int, help="camera width (e.g. 1280)")
    ap.add_argument("--height", type=int, help="camera height (e.g. 720)")
    ap.add_argument("--fps", type=int, help="camera fps")
    ap.add_argument("--fourcc", help="camera pixel format, e.g. MJPG (needed for 720p@30 on most UVC cams)")
    ap.add_argument("--color", default="all", help="red|orange|yellow|green|blue|purple|all|bowl (comma list ok)")
    ap.add_argument("--real-config", default=None, help="default configs/real.yaml")
    ap.add_argument("--web", action="store_true", help="MJPEG stream on 127.0.0.1 instead of a window")
    ap.add_argument("--port", type=int, default=8081, help="--web port (taken -> the next free one)")
    ap.add_argument("--save", default="outputs/live_mask/hsv.yaml", help="YAML written by 's' / /save")
    ap.add_argument("--snapshot", help="write one composite image to this file and exit (no window, no server)")
    ap.add_argument("--panel-width", type=int, default=480)
    ap.add_argument("--stats", type=float, default=0.0, metavar="SEC",
                    help="print a '[stats] {json}' line every SEC s (blob count / center / px per color, fps); "
                         "without --web: text only, no window")
    ap.add_argument("--duration", type=float, default=0.0, help="--web: stop after this many seconds (0 = until Ctrl-C)")
    args = ap.parse_args(argv)
    if args.device is not None:
        args.camera = "overview"
    try:
        rc = load_real_config(args.real_config)
        cfg = env_config(rc)
    except RealConfigError as e:
        sys.exit(f"설정 오류: {e}")
    palette = list(cfg.perception.hsv)
    want = [c.strip() for c in args.color.split(",")]
    colors = []
    for c in want:
        if c == "all":
            colors += palette + ["bowl"]
        elif c in palette or c == "bowl":
            colors.append(c)
        else:
            sys.exit(f"--color {c}: {', '.join(palette)}, all, bowl 중에서 고르세요")
    masker = Masker(cfg, list(dict.fromkeys(colors)))
    src = Source(args, rc)
    try:
        if args.snapshot:
            rgb = src.read()
            if rgb is None:
                sys.exit("프레임을 읽지 못했어요")
            img, stats = masker.process(rgb, 0.0, src.name, args.panel_width)
            Path(args.snapshot).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.snapshot, img)
            for c, s in stats.items():
                print(f"{c:7s}: {s['n']} 개 {s['px']} (HSV 픽셀 {s['raw_px']})")
            print(f"저장: {args.snapshot}")
            return 0
        if args.web:
            run_web(src, masker, args)
        elif args.stats:
            run_headless(src, masker, args)
        elif gui_available():
            run_window(src, masker, args)
        else:
            sys.exit("창을 띄울 수 없어요 (DISPLAY 없음 또는 OpenCV GUI 없음: opencv-python-headless). "
                     "--web 으로 브라우저에서 보거나 --snapshot FILE 을 쓰세요.")
    finally:
        src.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
