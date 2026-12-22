"""USB cameras (V4L2) for the connection check and Config: which /dev/video* nodes are video, the name that stays
the same, which USB bus each is on, and whether the cameras deliver frames when opened together.

  nodes()          every /dev/video*: capture or metadata (VIDIOC_QUERYCAP device_caps; a UVC camera has two
                   nodes: video-index0 = frames, video-index1 = metadata), by-id / by-path links, USB bus / port /
                   serial (sysfs), the stable path to store (stable / why)
  open_together()  open the cameras at the same time and read N frames from each (threads + join timeout: a
                   stuck read never hangs the caller). Two cameras on one USB2 bus: the second often gets 0
                   frames (bandwidth)
  call_timeout()   any call in a daemon thread with a timeout

Stable path: /dev/v4l/by-id/...-video-index0 when the camera has a unique serial; /dev/v4l/by-path/...-video-index0
(the USB port) when it has no by-id link or two cameras share a serial (cheap webcams often do: by-id then names
only one of them); else /dev/videoN (may change after re-plugging / reboot).
root= lets the tests use a fake /dev + /sys tree."""
from __future__ import annotations

import glob
import os
import re
import struct
import threading
import time
from collections import Counter

VIDIOC_QUERYCAP = 0x80685600                       # _IOR('V', 0, struct v4l2_capability), 104 bytes
CAP_VIDEO_CAPTURE, CAP_VIDEO_CAPTURE_MPLANE, CAP_DEVICE_CAPS = 0x1, 0x1000, 0x80000000
META_NOTE = "메타데이터 노드, 영상 아님"
OPEN_NOTE = "장치를 열 수 없음 (다른 프로세스 점유? fuser로 확인)"
BANDWIDTH_NOTE = ("같은 USB 컨트롤러 대역폭 부족: 한 카메라를 다른 USB 컨트롤러 포트로 옮기세요 "
                  "(lsusb -t 로 Bus 확인)")


def querycap(dev: str) -> bool | None:
    """True = the node captures video (VIDIOC_QUERYCAP device_caps), False = not (metadata), None = unknown.
    Opens the node read-only without streaming (allowed while another program streams from it)."""
    import fcntl
    try:
        fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
        caps, dcaps = struct.unpack_from("<II", buf, 84)
        c = dcaps if caps & CAP_DEVICE_CAPS else caps
        return bool(c & (CAP_VIDEO_CAPTURE | CAP_VIDEO_CAPTURE_MPLANE))
    except OSError:
        return None
    finally:
        os.close(fd)


def _read(p) -> str:
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return ""


def _usb(sysdev: str) -> dict:
    """USB device of a video node: walk up from its sysfs device to the dir with busnum (the USB device)."""
    d = os.path.realpath(sysdev)
    for _ in range(6):
        if os.path.exists(os.path.join(d, "busnum")):
            return {"bus": _read(os.path.join(d, "busnum")), "devnum": _read(os.path.join(d, "devnum")),
                    "port": os.path.basename(d), "serial": _read(os.path.join(d, "serial")),
                    "vid": _read(os.path.join(d, "idVendor")), "pid": _read(os.path.join(d, "idProduct")),
                    "speed": _read(os.path.join(d, "speed")), "product": _read(os.path.join(d, "product"))}
        d = os.path.dirname(d)
    return {}


def nodes(root: str = "/", cap=querycap) -> list[dict]:
    """Every /dev/videoN: {dev, name, capture, why_meta, by_id, by_path, usb, stable, stable_why}."""
    dev_dir = os.path.join(root, "dev")
    devs = sorted(glob.glob(os.path.join(dev_dir, "video*")), key=lambda s: int(re.sub(r"\D", "", os.path.basename(s)) or 0))
    links = {}
    for kind in ("by-id", "by-path"):
        for p in sorted(glob.glob(os.path.join(dev_dir, "v4l", kind, "*"))):
            links.setdefault((kind, os.path.realpath(p)), []).append(p)
    out = []
    for d in devs:
        n = os.path.basename(d)
        sysd = os.path.join(root, "sys", "class", "video4linux", n)
        real = os.path.realpath(d)
        by_id, by_path = links.get(("by-id", real), []), links.get(("by-path", real), [])
        idx = _read(os.path.join(sysd, "index"))
        c = cap(d) if cap else None
        why = ""
        if c is False:
            why = "VIDIOC_QUERYCAP: VIDEO_CAPTURE 없음"
        elif c is None and (idx not in ("", "0") or any(p.endswith("-index1") for p in by_id + by_path)):
            c, why = False, "video-index1 (UVC 메타데이터)"
        elif c is None:
            c = True
        out.append({"dev": d, "name": _read(os.path.join(sysd, "name")), "capture": bool(c), "why_meta": why,
                    "by_id": by_id, "by_path": by_path, "usb": _usb(os.path.join(sysd, "device"))})
    # stable names: by-id only when the serial is unique among the capture nodes
    key = lambda x: (x["usb"].get("vid"), x["usb"].get("pid"), x["usb"].get("serial"))   # noqa: E731
    cnt = Counter(key(x) for x in out if x["capture"] and x["usb"].get("serial"))
    for x in out:
        bid = [p for p in x["by_id"] if p.endswith("-video-index0")] or x["by_id"]
        bpath = sorted((p for p in x["by_path"] if "usbv2-" not in os.path.basename(p)),
                       key=lambda p: not p.endswith("-video-index0")) or x["by_path"]
        dup = bool(x["usb"].get("serial")) and cnt[key(x)] > 1
        x["dup_serial"] = dup
        if bid and not dup:
            x["stable"], x["stable_why"] = bid[0], "by-id"
        elif bpath:
            x["stable"] = bpath[0]
            x["stable_why"] = ("by-path: 시리얼이 다른 카메라와 같아요 (" + x["usb"].get("serial", "") + ") → USB 포트 "
                               "기준 이름. 포트를 바꿔 꽂으면 다시 지정하세요") if dup else \
                "by-path: by-id 링크 없음 → USB 포트 기준 이름. 포트를 바꿔 꽂으면 다시 지정하세요"
        else:
            x["stable"], x["stable_why"] = x["dev"], "고정 이름 없음 (재연결·재부팅 때 번호가 바뀔 수 있어요)"
    return out


def describe(x: dict) -> str:
    u = x["usb"]
    s = x["dev"] + (f" · {x['name']}" if x["name"] else "")
    if u:
        s += f" · USB Bus {u.get('bus', '?')} 포트 {u.get('port', '?')}" + (f" ({u['speed']} Mb/s)" if u.get("speed") else "")
    return s


def find(path: str, ns: list[dict]) -> dict | None:
    """The node a configured path (by-id / by-path / /dev/videoN / an index) points at."""
    p = f"/dev/video{path}" if str(path).isdigit() else str(path)
    real = os.path.realpath(p)
    return next((x for x in ns if os.path.realpath(x["dev"]) == real), None)


# ---------------------------------------------------------------------- reading with timeouts
def call_timeout(fn, timeout: float, *a, **kw):
    """fn(*a, **kw) in a daemon thread; TimeoutError if it does not return in time (the thread is left behind:
    a stuck V4L2 read never blocks the caller)."""
    box = {}

    def run():
        try:
            box["v"] = fn(*a, **kw)
        except BaseException as e:                       # noqa: BLE001
            box["e"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        raise TimeoutError(f"{timeout:g} s 안에 끝나지 않음 (카메라 read가 멈춤)")
    if "e" in box:
        raise box["e"]
    return box.get("v")


def src(p):
    """configs/real.yaml index_or_path -> what cv2 / LeRobot take: an index (0, "0") stays an int."""
    return int(p) if isinstance(p, int) or str(p).strip().isdigit() else str(p)


def dev_path(p) -> str:
    p = src(p)
    return f"/dev/video{p}" if isinstance(p, int) else p


def holders_text(p) -> str:
    """Who has the camera open (/proc, this user's processes), like fuser."""
    from ..procs import holders
    d = os.path.realpath(dev_path(p))
    hs = [f"PID {h['pid']} {h['cmd'][:60]}" for h in holders(d)]
    try:
        if any(os.path.realpath(os.path.join("/proc/self/fd", f)) == d for f in os.listdir("/proc/self/fd")):
            hs.append(f"이 검사 프로세스 자신 (PID {os.getpid()}: 앞 검사가 아직 닫지 않음)")
    except OSError:
        pass
    return "점유: " + "; ".join(hs) if hs else "점유자 안 보임 (다른 사용자 / docker 밖 프로세스일 수 있음: sudo fuser -v " + d + ")"


def _cv2_open(path, w, h, fourcc):
    import cv2
    path = src(path)
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2) if isinstance(path, int) or path.startswith("/dev/") else cv2.VideoCapture(path)
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if w and h:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def open_together(cams: dict, n: int = 20, w: int = 640, h: int = 480, fourcc: str = "MJPG",
                  timeout: float = 10.0, opener=_cv2_open) -> dict:
    """Open every camera {name: path}, wait until all are open, then read n frames from each at the same time.
    -> {name: {"frames": k, "fps": f, "err": str | None}} (a read stuck past `timeout`: err = 시간 초과)."""
    res = {k: {"frames": 0, "fps": 0.0, "err": None, "opened": False} for k in cams}
    caps, lock = {}, threading.Lock()
    opened = threading.Barrier(len(cams) + 1)

    def run(name, path):
        r = res[name]
        for attempt in range(2):                          # a device just released may need a moment
            try:
                cap = opener(path, w, h, fourcc)
                with lock:
                    caps[name] = cap
                if cap.isOpened():
                    r["opened"], r["err"] = True, None
                    break
                r["err"] = "열지 못함"
                cap.release()
            except Exception as e:                       # noqa: BLE001
                r["err"] = f"열지 못함 ({type(e).__name__}: {e})"
            if attempt == 0:
                time.sleep(1.0)
        try:
            opened.wait(timeout)
        except threading.BrokenBarrierError:
            pass
        if r["err"]:
            return
        t0 = time.perf_counter()
        for _ in range(n):
            ok, _f = caps[name].read()
            if ok:
                r["frames"] += 1
        r["fps"] = round(r["frames"] / max(time.perf_counter() - t0, 1e-3), 1)

    ths = [threading.Thread(target=run, args=(k, p), daemon=True) for k, p in cams.items()]
    for t in ths:
        t.start()
    try:
        opened.wait(timeout)
    except threading.BrokenBarrierError:
        pass
    t_end = time.perf_counter() + timeout
    for (k, _), t in zip(cams.items(), ths):
        t.join(max(0.0, t_end - time.perf_counter()))
        if t.is_alive() and not res[k]["err"]:
            res[k]["err"] = f"시간 초과 ({timeout:g} s): read가 멈춤 ({res[k]['frames']}/{n} 프레임)"
    for k, cap in caps.items():
        if not any(t.is_alive() for t in ths):
            try:
                cap.release()
            except Exception:                            # noqa: BLE001
                pass
    return res


def together_report(cams: dict, res: dict, n: int, ns: list[dict]) -> tuple[bool, str]:
    """(ok, one line) for the simultaneous-open check, with the USB bus of each camera."""
    parts, buses = [], {}
    for k, p in cams.items():
        x = find(dev_path(p), ns)
        bus = (x or {}).get("usb", {}).get("bus")
        buses[k] = bus
        r = res[k]
        parts.append(f"{k} {r['frames']}/{n}" + (f" {r['fps']:g} fps" if r["frames"] else "")
                     + (f" (Bus {bus})" if bus else "") + (f" — {r['err']}" if r["err"] else ""))
    ok = all(res[k]["frames"] == n and not res[k]["err"] for k in cams)
    same = len(set(buses.values())) == 1 and None not in buses.values() and len(buses) > 1
    line = "; ".join(parts)
    closed = [k for k in cams if not res[k].get("opened", True)]
    starved = [k for k in cams if res[k].get("opened", True) and res[k]["frames"] == 0 and k not in closed]
    if closed:                                           # not a bandwidth problem: the device did not open
        line += " → " + OPEN_NOTE + " — " + "; ".join(f"{k}: {holders_text(cams[k])}" for k in closed)
    elif starved:                                        # opened but no frames while the other one streams
        line += " → " + BANDWIDTH_NOTE + (f" — 지금 둘 다 Bus {next(iter(buses.values()))}" if same else "")
    elif not ok:
        line += " → 프레임이 일부만 왔어요 (조명·노출 / USB 상태 확인)"
    elif same:
        line += f" (둘 다 Bus {next(iter(buses.values()))}: 지금은 됨, 해상도·fps를 올리면 모자랄 수 있어요)"
    return ok, line
