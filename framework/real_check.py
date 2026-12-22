"""Checks and calibration helpers for the real OMX (no MuJoCo). Everything is read-only for the arm: torque stays OFF.

    python -m framework.real_check --motors [--watch 10]       joint values: LeRobot deg / %, sim rad, TCP (FK)
    python -m framework.real_check --cameras                    save one frame per camera
    python -m framework.real_check --hsv                        overview HSV masks per color + bowl (preview PNG)
    python -m framework.real_check --capture-board 20           save 20 overview frames (2 s apart) with a checkerboard
    python -m framework.real_check --calib-intrinsics DIR       K + dist from the saved checkerboard frames
    python -m framework.real_check --calib-extrinsics --board-origin 0.15,-0.06 --board-yaw 0
                                                                T_world_cam from ONE overview frame with the board flat
                                                                on the table (world = robot base on the table plane)
    python -m framework.real_check --projection                 draw reach circles / base origin on the overview

Board: --board 9x6 inner corners, --square 0.025 m. Outputs go to --out (default outputs/real_check). Paste the
printed YAML into configs/real.yaml."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import ROOT  # noqa: F401  (sys.path for main/)
from .real.config import RealConfigError, env_config, load_real_config


def _hw(rc, cameras=True, motors=True):
    from .real.hardware import OmxHardware
    hw = OmxHardware(rc)
    if not motors:
        hw.robot = None
    if motors:
        try:
            from lerobot.robots.omx_follower import OmxFollower, OmxFollowerConfig
        except ImportError as e:
            sys.exit(f"LeRobot import 실패: {e}")
        hw.robot = OmxFollower(OmxFollowerConfig(port=rc.port, id=rc.robot_id, use_degrees=True,
                                                 disable_torque_on_disconnect=False))
        hw.robot.bus.connect()
        hw.robot.bus.disable_torque()                         # read-only: never moves
        if not hw.robot.bus.is_calibrated:
            print(f"[경고] 모터 캘리브레이션이 LeRobot 파일과 달라요 ({hw.robot.calibration_fpath}); 값이 틀릴 수 있어요")
    if cameras:
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
        for name, c in rc.cameras.items():
            cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=c["index_or_path"], fps=c.get("fps", 30),
                                                  width=c.get("width"), height=c.get("height"),
                                                  **({"fourcc": c["fourcc"]} if c.get("fourcc") else {})))
            cam.connect()
            hw.cams[name] = cam
    return hw


def _save(path: Path, rgb):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
    print(f"  저장: {path}")


def check_motors(rc, watch: float):
    from .real.kinematics import NumpyKinematics
    hw = _hw(rc, cameras=False)
    kin = NumpyKinematics.load(rc.kinematics)
    t_end = time.time() + watch
    try:
        while True:
            r = hw.read()
            q = rc.deg_to_q(r["arm_deg"])
            p, _ = kin.fk(q)
            g = ("?" if rc.grip_open_pct is None else
                 f"{rc.pct_to_grip(r['grip_pct'], 1.0, 0.0):.2f}")
            print(f"deg {np.round(r['arm_deg'], 1).tolist()}  grip {r['grip_pct']:.1f}% ({g} sim)  "
                  f"I {r['grip_current_mA']:.0f} mA | sim q {np.round(q, 3).tolist()} rad  TCP {np.round(p, 3).tolist()} m")
            if time.time() >= t_end:
                break
            time.sleep(0.5)
    finally:
        hw.close(torque_off=True)
    print("홈 자세 (시뮬): [0, -1.0, 0.6, 1.2, 0] rad. 팔을 손으로 그 자세에 두고 sim q 가 맞는지 보세요 "
          "(다르면 joints.sign / offset 수정).")


def check_cameras(rc, out: Path):
    hw = _hw(rc, motors=False)
    try:
        for name in hw.cams:
            img = hw.frame(name)
            print(f"{name}: {img.shape}")
            _save(out / f"{name}.png", img)
    finally:
        hw.close(torque_off=True)


PALETTE = {"red": (255, 0, 0), "orange": (255, 128, 0), "yellow": (255, 230, 0), "green": (0, 200, 0),
           "blue": (0, 80, 255), "purple": (170, 0, 255)}


def hsv_overlay(rgb, cfg, colors=None, bowl=True, wrist=False):
    """The pipeline's HSV segmenter on one frame: (overlay RGB, report). report = {color: {n, px, areas, centers}}
    (+ "bowl": {n, areas, centers} or {"error"}). wrist: wrist-scale blob areas (the overview area range would drop
    the large near-field blobs) and no bowl silhouette test."""
    from perception.segment import HSVSegmenter, make_segmenter
    p = cfg.perception
    if wrist:
        h, w = rgb.shape[:2]
        seg = HSVSegmenter(p.hsv, min_area=100, max_area=w * h, min_solidity=0.3, expected_area_fn=None,
                           grow_v_min=p.grow_v_min)
    else:
        seg = make_segmenter(p)            # = the pipeline's segmenter (no merged-blob split: no camera model here)
    over = rgb.copy()
    rep = {}
    for c in colors or cfg.cubes.colors:
        inst = seg.segment(rgb, c)
        m = seg.color_mask(rgb, c)
        over[m] = (0.4 * over[m] + 0.6 * np.array(PALETTE.get(c, (255, 255, 255)))).astype(np.uint8)
        rep[c] = {"n": len(inst), "px": int(m.sum()), "areas": [int(i.mask.sum()) for i in inst],
                  "centers": [[int(v) for v in np.round(i.centroid)] for i in inst]}
    if bowl:
        try:
            from framework.perception_rt import WristBowlMask
            if wrist:
                bm = WristBowlMask(type("F", (), {"seg": make_segmenter(p)})(), rgb.shape[1::-1]).mask(rgb)
                bl = [bm] if bm.any() else []
            else:
                bl = [b.mask for b in make_segmenter(p).segment_bowl(rgb)]
            for b in bl:
                over[b] = (0.5 * over[b] + 0.5 * np.array([120, 60, 20])).astype(np.uint8)
            rep["bowl"] = {"n": len(bl), "areas": [int(b.sum()) for b in bl],
                           "centers": [[int(np.nonzero(b)[1].mean()), int(np.nonzero(b)[0].mean())] for b in bl]}
        except Exception as e:                                   # noqa: BLE001
            rep["bowl"] = {"error": f"{type(e).__name__}: {e}"}
    return over, rep


def print_hsv_report(rep):
    for c, v in rep.items():
        if c == "bowl":
            print(f"bowl   : {v['n']} 후보 (영역 {v['areas']})" if "n" in v else f"bowl   : 확인 못 함 ({v['error']})")
        else:
            print(f"{c:7s}: {v['n']} 개 (마스크 픽셀 {v['px']}, 영역 {v['areas']}, 중심 {v['centers']})")


def check_hsv(rc, out: Path, image=None):
    import cv2
    cfg = env_config(rc)
    if image:
        rgb = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
    else:
        hw = _hw(rc, motors=False)
        try:
            rgb = hw.frame("overview")
        finally:
            hw.close(torque_off=True)
    over, rep = hsv_overlay(rgb, cfg)
    print_hsv_report(rep)
    _save(out / "overview.png", rgb)
    _save(out / "hsv_overlay.png", over)
    print("색이 안 잡히거나 테이블이 잡히면 configs/real.yaml env.perception.hsv / bowl_hsv 를 조정하세요.")


def _board_points(board, square):
    nx, ny = board
    obj = np.zeros((nx * ny, 3), np.float32)
    obj[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * square
    return obj


def _find(gray, board):
    import cv2
    ok, c = cv2.findChessboardCorners(gray, board, None)
    if ok:                                         # refine window < half a square (small / far boards)
        sp = float(np.linalg.norm(np.diff(c.reshape(-1, 2), axis=0), axis=1)[: board[0] - 1].min())
        win = int(max(2, min(11, sp * 0.4)))
        c = cv2.cornerSubPix(gray, c, (win, win), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    return ok, c


def capture_board(rc, n: int, out: Path):
    hw = _hw(rc, motors=False)
    try:
        for i in range(n):
            print(f"{i + 1}/{n}: 체커보드를 다른 위치 / 기울기로 두세요 (2초)")
            time.sleep(2.0)
            _save(out / "board" / f"board_{i:02d}.png", hw.frame("overview"))
    finally:
        hw.close(torque_off=True)


def intrinsics_from_folder(folder: Path, board, square, log=print) -> dict:
    """K + dist from the checkerboard frames in `folder` (*.png). Raises ValueError (fewer than 5 boards found)."""
    import cv2
    obj, img_pts, size = [], [], None
    for f in sorted(Path(folder).glob("*.png")):
        gray = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, c = _find(gray, board)
        log(f"{f.name}: {'코너 찾음' if ok else '못 찾음'}")
        if ok:
            obj.append(_board_points(board, square))
            img_pts.append(c)
    if len(obj) < 5:
        raise ValueError(f"코너를 찾은 이미지가 5장 미만이에요 ({len(obj)}장)")
    err, K, dist, _, _ = cv2.calibrateCamera(obj, img_pts, size, None, None)
    return {"err": float(err), "n": len(obj), "size": [int(size[0]), int(size[1])],
            "K": [round(float(K[0, 0]), 2), round(float(K[1, 1]), 2), round(float(K[0, 2]), 2), round(float(K[1, 2]), 2)],
            "dist": [round(float(d), 5) for d in dist.ravel()[:5]]}


def calib_intrinsics(folder: Path, board, square):
    try:
        r = intrinsics_from_folder(folder, board, square)
    except ValueError as e:
        sys.exit(str(e))
    print(f"\n재투영 오차 {r['err']:.3f} px ({r['n']} 장). configs/real.yaml:\n  calibration:\n    overview:\n"
          f"      size: [{r['size'][0]}, {r['size'][1]}]\n      K: [{', '.join(f'{v:.2f}' for v in r['K'])}]\n"
          f"      dist: [{', '.join(f'{d:.5f}' for d in r['dist'])}]")


def extrinsics_from_image(rgb, K, dist, board, square, origin, yaw_deg) -> dict:
    """T_world_cam from one frame with the board flat on the table (see calib_extrinsics). K at the frame's size.
    Returns {"err", "T" (4x4), "cam_pos", "vis" (RGB with corner 0 / the 0->1 direction marked)}; ValueError if the
    corners are not found or PnP fails."""
    import cv2
    dist = np.asarray(dist, float)
    ok, c = _find(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), board)
    if not ok:
        raise ValueError("체커보드 코너를 찾지 못했어요")
    best = None
    for flip in (1.0, -1.0):                       # board y axis left or right of x: pick the one with the camera above
        obj_b = _board_points(board, square) * np.array([1, flip, 1], np.float32)
        yaw = np.deg2rad(yaw_deg)
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        obj_w = (obj_b @ Rz.T + np.array([origin[0], origin[1], 0.0])).astype(np.float32)
        okp, rvec, tvec = cv2.solvePnP(obj_w, c, K, dist)
        R, _ = cv2.Rodrigues(rvec)
        cam_pos = -R.T @ tvec.ravel()
        proj, _ = cv2.projectPoints(obj_w, rvec, tvec, K, dist)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - c.reshape(-1, 2), axis=1).mean())
        if okp and cam_pos[2] > 0 and (best is None or err < best[0]):
            best = (err, R, tvec.ravel(), cam_pos)
    if best is None:
        raise ValueError("PnP 실패 (카메라가 테이블 위로 안 나와요)")
    err, R, t, cam_pos = best
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    vis = cv2.drawChessboardCorners(rgb.copy(), board, c, True)
    c0, c1 = c.reshape(-1, 2)[0], c.reshape(-1, 2)[1]
    cv2.circle(vis, tuple(int(v) for v in c0), 8, (255, 0, 0), 2)
    cv2.arrowedLine(vis, tuple(int(v) for v in c0), tuple(int(v) for v in c0 + 3 * (c1 - c0)), (255, 0, 0), 2)
    return {"err": err, "T": T, "cam_pos": cam_pos, "vis": vis}


def calib_extrinsics(rc, board, square, origin, yaw_deg, out: Path, image=None):
    """Board flat on the table. OpenCV's corner 0 (marked in the saved image) is at world (origin x, y, 0); the
    direction corner 0 -> corner 1 is at yaw_deg in the world. The other board axis (left / right of it) is chosen so
    that the camera comes out above the table."""
    import cv2
    if rc.overview.K is None:
        sys.exit("먼저 calibration.overview.K 를 채우세요 (--calib-intrinsics)")
    if image:
        rgb = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
    else:
        hw = _hw(rc, motors=False)
        try:
            rgb = hw.frame("overview")
        finally:
            hw.close(torque_off=True)
    h, w = rgb.shape[:2]
    try:
        r = extrinsics_from_image(rgb, rc.overview.K_at(w, h), rc.overview.dist, board, square, origin, yaw_deg)
    except ValueError as e:
        sys.exit(str(e))
    print(f"재투영 오차 {r['err']:.2f} px, 카메라 위치(world) {np.round(r['cam_pos'], 3).tolist()} m. configs/real.yaml:\n"
          f"  calibration:\n    overview:\n      T_world_cam:")
    for row in r["T"]:
        print(f"        - [{', '.join(f'{v:.6f}' for v in row)}]")
    _save(out / "extrinsics_board.png", r["vis"])
    print("확인: 이미지의 파란 원 = 코너 0 (--board-origin 이 그 코너의 world x,y), 화살표 = 코너 0→1 방향 "
          "(--board-yaw = 그 방향의 world 각도). 카메라 위치가 실제와 다르면 두 값을 고쳐 다시 실행하세요.")


def projection_overlay(rc, cfg, rgb):
    """Reach circles, the robot base and world +x drawn through calibration.overview K / T_world_cam."""
    import cv2
    h, w = rgb.shape[:2]
    K, T = rc.overview.K_at(w, h), rc.overview.T
    img = rgb.copy()

    def proj(p):
        pc = T[:3, :3] @ p + T[:3, 3]
        uv = K @ pc
        return int(uv[0] / uv[2]), int(uv[1] / uv[2])

    base = np.asarray(cfg.robot.base_pos, float)
    for r, col in zip(cfg.reach.radius, [(0, 255, 0), (255, 0, 0)]):
        pts = [proj(base + [r * np.cos(a), r * np.sin(a), 0]) for a in np.linspace(0, 2 * np.pi, 72)]
        cv2.polylines(img, [np.array(pts, np.int32)], True, col, 2)
    cv2.drawMarker(img, proj(base), (255, 255, 0), cv2.MARKER_CROSS, 20, 2)
    cv2.arrowedLine(img, proj(base), proj(base + [0.1, 0, 0]), (255, 0, 255), 2)
    return img


def check_projection(rc, out: Path, image=None):
    import cv2
    cfg = env_config(rc)
    if rc.overview.K is None or rc.overview.T is None:
        sys.exit("calibration.overview.K / T_world_cam 이 필요해요")
    if image:
        rgb = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
    else:
        hw = _hw(rc, motors=False)
        try:
            rgb = hw.frame("overview")
        finally:
            hw.close(torque_off=True)
    _save(out / "projection.png", projection_overlay(rc, cfg, rgb))
    print("초록 / 빨강 원 = 잡을 수 있는 반경(reach.radius), 십자 = 로봇 베이스, 화살표 = world +x 10 cm. 실물과 맞는지 보세요.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m framework.real_check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-config", default=None)
    ap.add_argument("--out", default="outputs/real_check")
    ap.add_argument("--motors", action="store_true")
    ap.add_argument("--watch", type=float, default=0.0, help="--motors: keep printing for this many seconds")
    ap.add_argument("--cameras", action="store_true")
    ap.add_argument("--hsv", action="store_true")
    ap.add_argument("--image", help="--hsv / --calib-extrinsics / --projection: use this image instead of the camera")
    ap.add_argument("--capture-board", type=int, default=0)
    ap.add_argument("--calib-intrinsics", metavar="DIR")
    ap.add_argument("--calib-extrinsics", action="store_true")
    ap.add_argument("--board", default="9x6", help="inner corners, e.g. 9x6")
    ap.add_argument("--square", type=float, default=0.025, help="square size [m]")
    ap.add_argument("--board-origin", default="0.15,-0.06", help="world x,y [m] of the board's first inner corner")
    ap.add_argument("--board-yaw", type=float, default=0.0, help="board x axis angle in the world [deg]")
    ap.add_argument("--projection", action="store_true")
    a = ap.parse_args(argv)
    try:
        rc = load_real_config(a.real_config)
    except RealConfigError as e:
        sys.exit(str(e))
    out = Path(a.out)
    board = tuple(int(x) for x in a.board.lower().split("x"))
    did = False
    if a.motors:
        check_motors(rc, a.watch); did = True                                           # noqa: E702
    if a.cameras:
        check_cameras(rc, out); did = True                                              # noqa: E702
    if a.hsv:
        check_hsv(rc, out, a.image); did = True                                         # noqa: E702
    if a.capture_board:
        capture_board(rc, a.capture_board, out); did = True                             # noqa: E702
    if a.calib_intrinsics:
        calib_intrinsics(Path(a.calib_intrinsics), board, a.square); did = True         # noqa: E702
    if a.calib_extrinsics:
        calib_extrinsics(rc, board, a.square, [float(v) for v in a.board_origin.split(",")], a.board_yaw, out,
                         a.image); did = True                                           # noqa: E702
    if a.projection:
        check_projection(rc, out, a.image); did = True                                  # noqa: E702
    if not did:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
