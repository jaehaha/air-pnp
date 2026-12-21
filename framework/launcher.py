"""One-page web launcher: start / stop / watch every tool of this repo from a browser (127.0.0.1 only).

    ./launcher.sh                      http://localhost:8000/  (taken -> the next free port)
    python -m framework.launcher --port 8000
    over SSH (Jetson):  ssh -L 8000:localhost:8000 <user>@<jetson>   (the mask stream is proxied through this port;
                        the MuJoCo web viewer needs its own -L <port>, shown on its card)

Cards: simulation (framework.play --web, commands sent to its stdin), camera masking (framework.live_mask --web),
real_check (--motors / --cameras / --hsv / --projection, output + saved PNGs) and the real robot with --dry-run only
(the real run is a terminal command on purpose). The launcher manages only the processes it started (each in its
own process group) and stops them all when it exits. Devices held by other processes are shown with PID and command,
never killed. Standard library only (no new dependencies)."""
from __future__ import annotations

import argparse
import http.client
import json
import re
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import procs
from .procs import OUT, ROOT, Job, free_port

JOBS = {n: Job(n) for n in ("sim", "mask", "check", "real")}


def stop_all():
    procs.stop_all(JOBS.values())


def video_devices():
    return procs.video_devices(JOBS.values())


def holders(dev):
    return procs.holders(dev, JOBS.values())


def build(job: str, o: dict, launcher_port: int):
    return procs.build(job, o, JOBS.values(), reserved={launcher_port})


# ====================================================================== HTTP
def make_handler(port_box: dict):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json; charset=utf-8", code=200):
            if not isinstance(body, bytes):
                body = (json.dumps(body, ensure_ascii=False) if ctype.startswith("application/json") else body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _host_ok(self) -> bool:
            # DNS-rebinding guard: only requests addressed to localhost reach the API
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            return host in ("localhost", "127.0.0.1", "::1")

        def do_GET(self):
            if not self._host_ok():
                return self._send({"error": "bad host"}, code=403)
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self._send(PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/status":
                tail = int(q.get("tail", 80))
                return self._send({"jobs": {n: j.status(tail) for n, j in JOBS.items()}, "time": time.time()})
            if u.path == "/api/devices":
                return self._send({"video": video_devices(),
                                   "serial": procs.serial_devices(JOBS.values())})
            if u.path == "/api/images":
                d = OUT / "real_check"
                imgs = sorted(d.glob("*.png"), key=lambda p: -p.stat().st_mtime) if d.is_dir() else []
                return self._send([{"path": str(p.relative_to(ROOT)), "mtime": p.stat().st_mtime} for p in imgs])
            if u.path.startswith("/files/"):
                p = (ROOT / u.path[len("/files/"):]).resolve()
                if OUT.resolve() not in p.parents or p.suffix.lower() not in (".png", ".jpg", ".jpeg") or not p.is_file():
                    return self._send({"error": "not found"}, code=404)
                return self._send(p.read_bytes(), "image/png" if p.suffix.lower() == ".png" else "image/jpeg")
            if u.path in ("/proxy/mask/stream", "/proxy/mask/snapshot.jpg"):
                return self._proxy(JOBS["mask"], u.path[len("/proxy/mask"):])
            return self._send({"error": "not found"}, code=404)

        def _proxy(self, job: Job, path: str):
            """MJPEG / snapshot of the mask job through this port (one ssh -L is enough)."""
            if not (job.running and job.port):
                return self._send({"error": "mask 미실행"}, code=503)
            try:
                c = http.client.HTTPConnection("127.0.0.1", job.port, timeout=10)
                c.request("GET", path)
                r = c.getresponse()
            except OSError as e:
                return self._send({"error": str(e)}, code=502)
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type", "application/octet-stream"))
            self.send_header("Cache-Control", "no-store")
            if r.getheader("Content-Length"):
                self.send_header("Content-Length", r.getheader("Content-Length"))
            else:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            try:
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
                pass
            finally:
                c.close()

        def do_POST(self):
            # JSON + a custom header: a cross-site page cannot send this without a CORS preflight (never answered)
            if not self._host_ok() or self.headers.get("X-Launcher") != "1":
                return self._send({"error": "forbidden"}, code=403)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send({"error": "bad json"}, code=400)
            m = re.fullmatch(r"/api/(start|stop|stdin)/(\w+)", urlparse(self.path).path)
            if not m or m.group(2) not in JOBS:
                return self._send({"error": "not found"}, code=404)
            act, job = m.group(1), JOBS[m.group(2)]
            try:
                if act == "start":
                    cmd, meta, env = build(job.name, body, port_box["port"])
                    job.start(cmd, meta, env)
                elif act == "stop":
                    threading.Thread(target=job.stop, daemon=True).start()
                else:
                    text = str(body.get("text", ""))
                    if "\n" in text or len(text) > 200:
                        raise ValueError("한 줄(200자 이하)만 보낼 수 있음")
                    job.send(text)
            except (ValueError, RuntimeError, OSError) as e:
                return self._send({"ok": False, "error": str(e)}, code=400)
            return self._send({"ok": True, "status": job.status(20)})
    return H


# ====================================================================== page
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>air-pnp launcher</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e1dc;--acc:#2f6fd6;--ok:#1f8a4c;--bad:#c23b2a;--warn:#a86a00}
*{box-sizing:border-box} body{margin:0;font:14px/1.45 system-ui,-apple-system,"Noto Sans KR",sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 20px;border-bottom:1px solid var(--line);background:var(--card);display:flex;gap:16px;align-items:baseline}
header h1{font-size:17px;margin:0} header span{color:var(--mute);font-size:13px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px;padding:16px 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:10px;min-width:0}
.card h2{font-size:15px;margin:0;display:flex;justify-content:space-between;align-items:center;gap:8px}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center} label{color:var(--mute);font-size:12px;display:flex;gap:4px;align-items:center}
input,select{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:5px;background:#fff;min-width:0}
input[type=text]{width:9em} input.wide{width:20em}
button{font:inherit;padding:5px 12px;border-radius:5px;border:1px solid var(--line);background:#fff;cursor:pointer}
button.go{background:var(--acc);border-color:var(--acc);color:#fff} button.stop{color:var(--bad);border-color:#e4b8b1}
button:disabled{opacity:.45;cursor:default}
.st{font-size:12px;padding:2px 8px;border-radius:10px;background:#eee;color:var(--mute);white-space:nowrap}
.st.run{background:#e3f3e9;color:var(--ok)} .st.err{background:#f8e4e1;color:var(--bad)}
pre{margin:0;background:#1e1f22;color:#d9d9d6;border-radius:6px;padding:8px 10px;height:190px;overflow:auto;font:12px/1.4 ui-monospace,Menlo,monospace;white-space:pre-wrap;word-break:break-all}
.view img{max-width:100%;border-radius:6px;border:1px solid var(--line);display:block}
.note{font-size:12px;color:var(--mute)} .warn{color:var(--warn)} code{background:#f0efea;padding:1px 4px;border-radius:3px;font-size:12px}
.err{color:var(--bad);font-size:12px;min-height:1em}
.thumbs{display:flex;flex-wrap:wrap;gap:8px} .thumbs a{font-size:11px;color:var(--mute);text-decoration:none;width:150px}
.thumbs img{width:150px;border-radius:4px;border:1px solid var(--line);display:block}
.busy{font-size:12px;color:var(--warn)}
</style></head><body>
<header><h1>air-pnp launcher</h1><span>127.0.0.1 전용 · 런처를 끄면 여기서 띄운 프로세스도 모두 종료</span></header>
<main>

<section class="card" data-job="sim">
 <h2>시뮬 프레임워크 <span class="st">대기</span></h2>
 <div class="row">
  <label>seed <input type="text" name="seed" placeholder="랜덤"></label>
  <label>카메라 <select name="camera"><option>overview</option><option>topdown</option><option>wrist</option><option>free</option></select></label>
  <label>pace <input type="text" name="pace" value="1.0" style="width:4em"></label>
  <button class="go">시작</button><button class="stop">중지</button>
 </div>
 <div class="row"><label>색/명령 <input type="text" class="wide" name="cmdline" placeholder="빨강 · 빨간 큐브 그릇에 넣어 · r(새 장면) · q"></label>
  <button class="send">보내기</button></div>
 <div class="err"></div>
 <div class="view note"></div>
 <pre></pre>
</section>

<section class="card" data-job="mask">
 <h2>카메라 마스킹 <span class="st">대기</span></h2>
 <div class="row">
  <label>입력 <select name="source"><option value="device">카메라</option><option value="video">영상 파일</option><option value="image">이미지 파일</option></select></label>
  <label class="src-device">장치 <select name="device"></select></label>
  <label class="src-device">해상도 <select name="resolution"><option>640x480</option><option>800x600</option><option>1280x720</option><option>1280x960</option></select></label>
  <label class="src-file" hidden>파일 <input type="text" class="wide" name="file" placeholder="저장소 기준 경로 또는 절대경로"></label>
  <label>색 <select name="color"><option>all</option><option>red</option><option>orange</option><option>yellow</option><option>green</option><option>blue</option><option>purple</option><option>bowl</option></select></label>
  <button class="go">시작</button><button class="stop">중지</button>
 </div>
 <div class="busy"></div>
 <div class="err"></div>
 <div class="view"></div>
 <pre></pre>
</section>

<section class="card" data-job="check">
 <h2>real_check (토크 끔) <span class="st">대기</span></h2>
 <div class="row">
  <button class="act" data-action="motors">--motors</button><button class="act" data-action="cameras">--cameras</button>
  <button class="act" data-action="hsv">--hsv</button><button class="act" data-action="projection">--projection</button>
  <button class="stop">중지</button>
 </div>
 <div class="row"><label>이미지(선택, --hsv/--projection) <input type="text" class="wide" name="image" placeholder="비우면 카메라"></label></div>
 <div class="busy"></div>
 <div class="err"></div>
 <pre></pre>
 <div class="note">저장된 이미지 (outputs/real_check, 최신순)</div>
 <div class="thumbs"></div>
</section>

<section class="card" data-job="real">
 <h2>실물 실행 — dry-run만 <span class="st">대기</span></h2>
 <div class="row">
  <label>backend <select name="backend"><option value="omx">omx (실물, 토크 끔)</option><option value="sim">sim (시뮬 하드웨어)</option><option value="fake">fake (녹화 프레임)</option></select></label>
  <label>seed <input type="text" name="seed" placeholder="sim용"></label>
  <label class="fake-only" hidden>frames <input type="text" name="frames" placeholder="fake.npz"></label>
  <button class="go">--dry-run 시작</button><button class="stop">중지</button>
 </div>
 <div class="row"><label>색/명령 <input type="text" class="wide" name="cmdline" placeholder="빨강 · r · q"></label><button class="send">보내기</button></div>
 <div class="note warn">실제 구동은 버튼으로 하지 않아요. 로봇 옆에서 터미널로 실행하세요:
  <code>./run_framework.sh --real</code> (Jetson: <code>docker compose -f deploy/jetson/docker-compose.yml run --rm real</code>).
  또는 SSH 터미널 UI <code>./tui.sh</code>의 '실물 구동'(yes 확인 + Space 비상 정지).
  홈 이동 전에 확인을 묻고, Ctrl-C면 현재 자세를 유지해요.</div>
 <div class="err"></div>
 <pre></pre>
</section>

</main>
<script>
const H = {"Content-Type":"application/json","X-Launcher":"1"};
const cards = Object.fromEntries([...document.querySelectorAll(".card")].map(c => [c.dataset.job, c]));
const opts = c => Object.fromEntries([...c.querySelectorAll("input[name],select[name]")].filter(e => e.name !== "cmdline").map(e => [e.name, e.value]));
async function post(url, body) {
  const r = await fetch(url, {method:"POST", headers:H, body:JSON.stringify(body||{})});
  return r.json().catch(() => ({ok:false, error:r.statusText}));
}
function showErr(c, e) { c.querySelector(".err").textContent = e || ""; }
for (const [job, c] of Object.entries(cards)) {
  c.querySelector(".go")?.addEventListener("click", async () => { const r = await post(`/api/start/${job}`, opts(c)); showErr(c, r.ok ? "" : r.error); poll(); });
  c.querySelector(".stop")?.addEventListener("click", async () => { await post(`/api/stop/${job}`); poll(); });
  const send = c.querySelector(".send"), inp = c.querySelector("input[name=cmdline]");
  if (send) {
    const go = async () => { if (!inp.value.trim()) return; const r = await post(`/api/stdin/${job}`, {text: inp.value.trim()}); showErr(c, r.ok ? "" : r.error); inp.value = ""; poll(); };
    send.addEventListener("click", go); inp.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  }
  c.querySelectorAll(".act").forEach(b => b.addEventListener("click", async () => {
    const r = await post(`/api/start/${job}`, {...opts(c), action: b.dataset.action}); showErr(c, r.ok ? "" : r.error); poll(); }));
}
const src = cards.mask.querySelector("select[name=source]");
src.addEventListener("change", () => { const d = src.value === "device";
  cards.mask.querySelectorAll(".src-device").forEach(e => e.hidden = !d); cards.mask.querySelectorAll(".src-file").forEach(e => e.hidden = d); });
const be = cards.real.querySelector("select[name=backend]");
be.addEventListener("change", () => cards.real.querySelector(".fake-only").hidden = be.value !== "fake");

const viewState = {};
function render(job, s) {
  const c = cards[job], st = c.querySelector(".st");
  if (s.running) { st.className = "st run"; st.textContent = `실행 중 · PID ${s.pid}` + (s.port ? ` · :${s.port}` : ""); }
  else if (s.rc === null || s.rc === undefined) { st.className = "st"; st.textContent = "대기"; }
  else { st.className = s.rc === 0 ? "st" : "st err"; st.textContent = `종료 코드 ${s.rc}` + (s.pid ? ` · PID ${s.pid}` : ""); }
  c.querySelectorAll(".go,.act").forEach(b => b.disabled = s.running);
  c.querySelector(".stop").disabled = !s.running;
  c.querySelectorAll(".send").forEach(b => b.disabled = !s.running);
  const pre = c.querySelector("pre"), atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;
  const txt = s.log.join("\n"); if (pre.textContent !== txt) { pre.textContent = txt; if (atEnd) pre.scrollTop = pre.scrollHeight; }
  const v = c.querySelector(".view"); if (!v) return;
  const key = s.running && s.port ? `${s.pid}:${s.port}` : "";
  if (viewState[job] === key) return; viewState[job] = key;
  if (!key) { v.innerHTML = ""; return; }
  if (job === "mask") v.innerHTML = `<img src="/proxy/mask/stream?${s.pid}" alt="mask stream">
     <div class="note">HSV 조정·YAML 저장: <a href="http://localhost:${s.port}/" target="_blank">localhost:${s.port}</a> (SSH면 <code>-L ${s.port}:localhost:${s.port}</code> 추가)</div>`;
  else v.innerHTML = `MuJoCo 웹 뷰어: <a href="http://localhost:${s.port}/" target="_blank">http://localhost:${s.port}/</a> 새 탭으로 열기
     (SSH면 <code>ssh -L ${s.port}:localhost:${s.port} …</code> 도 필요)`;
}
let lastImgs = "";
async function poll() {
  try {
    const s = await (await fetch("/api/status")).json();
    for (const [job, js] of Object.entries(s.jobs)) render(job, js);
    const imgs = await (await fetch("/api/images")).json(), k = JSON.stringify(imgs);
    if (k !== lastImgs) { lastImgs = k;
      cards.check.querySelector(".thumbs").innerHTML = imgs.slice(0, 12).map(i =>
        `<a href="/files/${i.path}?${i.mtime}" target="_blank"><img src="/files/${i.path}?${i.mtime}">${i.path.split("/").pop()}</a>`).join(""); }
  } catch (e) {}
}
async function devices() {
  try {
    const d = await (await fetch("/api/devices")).json(), sel = cards.mask.querySelector("select[name=device]"), cur = sel.value;
    sel.innerHTML = d.video.map(v => `<option value="${v.path}">${v.path}${v.name ? " · " + v.name : ""}${v.capture ? "" : " (메타)"}${v.holders.some(h => !h.launcher) ? " · 사용 중" : ""}</option>`).join("");
    if (cur) sel.value = cur; else { const f = d.video.find(v => v.capture && !v.holders.length); if (f) sel.value = f.path; }
    const busy = d.video.flatMap(v => v.holders.filter(h => !h.launcher).map(h => `${v.path}: PID ${h.pid} ${h.cmd}`));
    cards.mask.querySelector(".busy").textContent = busy.length ? "다른 프로세스가 사용 중 (런처는 종료하지 않음) — " + busy.join(" | ") : "";
    const sb = d.serial.flatMap(p => p.holders.filter(h => !h.launcher).map(h => `${p.path}: PID ${h.pid} ${h.cmd}`));
    cards.check.querySelector(".busy").textContent = (d.serial.length ? "시리얼: " + d.serial.map(p => p.path).join(", ") : "시리얼 포트 없음 (OMX 미연결)")
      + (sb.length ? " · 사용 중 — " + sb.join(" | ") : "");
  } catch (e) {}
}
poll(); devices(); setInterval(poll, 1000); setInterval(devices, 5000);
</script></body></html>"""


# ====================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m framework.launcher", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000, help="taken -> the next free one")
    args = ap.parse_args(argv)
    port = free_port(args.port)
    box = {"port": port}
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(box))       # localhost only
    srv.daemon_threads = True

    def on_signal(signum, _frame):
        raise KeyboardInterrupt

    procs.restore_sigint()                       # children must get a working SIGINT
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    print(f"[launcher] http://localhost:{port}/  (127.0.0.1 에서만 열림, Ctrl-C로 종료)\n"
          f"[launcher] 원격(Jetson): ssh -L {port}:localhost:{port} <user>@<host>  → 브라우저 http://localhost:{port}/",
          flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        print("[launcher] 종료: 런처가 띄운 프로세스를 정리합니다", flush=True)
        stop_all()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
