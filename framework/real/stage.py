"""One stage of the real pipeline at a time (debugging on the robot; the SSH TUI's 인식 / 동작 / Policy Step / 전체 items).

    python -m framework.real.stage STAGE [--backend omx|sim|fake] [--dry-run] [--color red] [--camera both]
                                         [--prep auto|yes|no] [--policy-mode act|scripted] [--confirm-stdin]

  stage          what runs (framework.skills, the same code as the full run)            moves
  perceive       overview: detect_bowl + perceive (target cube xyz / yaw / reach); wrist: HSV   no (read-only)
  choose         every cube candidate (all colors) + the bowl, masked; the target of --color   no (read-only)
                 is chosen (= perceive) and shown: masked PNG + a text map in the log
  (TUI names of the policy steps: choose, Approach_to_obj = mv_to_cube, Pick = grasp, Check = verify,
   Approach_to_bowl = mv_to_bowl, Place = place)
  home           slowly to the home pose (safety.home_speed)                                    yes
  gripper_open   gripper fully open / closed, arm holds                                         yes
  gripper_close
  mv_to_cube     ACT mv-to-cube (timeout -> scripted approach), from the home pose              yes
  grasp          ACT grasp (+ PostCloseLift lift, failed-grip regrasp from mv_to_cube)          yes
  verify         hold closed, gripper + wrist mask -> held?                                     yes (holds)
  mv_to_bowl     ACT mv-to-bowl (timeout -> scripted)                                           yes
  place          ACT place (open over the bowl)                                                 yes
  pipeline       the whole pick-and-place of one cube (= one color command of the real run)     yes

Chaining: every run saves what it perceived (target cube, bowl, masks) to outputs/stages/state.json (+ .npz). A
later stage alone (--prep no) takes its inputs from there and starts from where the arm is now (omx: the arm stays
where the previous stage left it). --prep yes runs the stages before it first in the same process (sim / fake: their
scene does not survive the process, so --prep auto = yes there, no on omx).

Safety = the real run's: configs/real.yaml safety filter on every step (joint limits, speed limit, TCP floor,
re-sync), a confirmation before the first motion (home move, or "start here?" for a mid-chain stage; --confirm-stdin
asks on the TUI input line), Ctrl-C (TUI Space / s) = hold the pose, then "go home?" (default no; a second Ctrl-C
exits holding). --dry-run: nothing is written to the motors (torque untouched); the commands are printed.

Results: outputs/stages/<YYYYmmdd_HHMMSS>_<stage>/ result.json (each step: ok, reason, data), log.txt, images
(start / end frames, perception overlays). Exit code 0 = success, 1 = failed, 2 = could not start, 130 = stopped."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .. import ROOT  # noqa: F401  (sys.path for main/)

STAGES = ["perceive", "choose", "home", "gripper_open", "gripper_close", "mv_to_cube", "grasp", "verify", "mv_to_bowl",
          "place", "pipeline"]
CHAIN = ["choose", "mv_to_cube", "grasp", "verify", "mv_to_bowl", "place"]
READ_ONLY = {"perceive", "choose"}
MOVES = set(STAGES) - READ_ONLY
NEEDS_POLICY = {"mv_to_cube", "grasp", "mv_to_bowl", "place", "pipeline"}
OUT_ROOT = ROOT / "outputs" / "stages"
STATE_MAX_AGE_S = 3600
KO = {"perceive": "인식", "choose": "choose", "home": "홈 이동", "gripper_open": "그리퍼 열기",
      "gripper_close": "그리퍼 닫기", "mv_to_cube": "Approach_to_obj", "grasp": "Pick", "verify": "Check",
      "mv_to_bowl": "Approach_to_bowl", "place": "Place",
      "pipeline": "전체 1회"}


class Tee:
    def __init__(self, real, path: Path):
        self.real, self.f = real, open(path, "a", encoding="utf-8")

    def write(self, s):
        self.real.write(s)
        if not s.startswith("[stats] "):
            self.f.write(s)
        return len(s)

    def flush(self):
        self.real.flush()
        self.f.flush()

    def isatty(self):
        return False


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


class StageRun:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out_root) / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.stage}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.images, self.done, self.phase = [], [], "시작"
        self.R = self.env = None
        self.r1 = self.bowl = None
        self.state_src, self.dirty, self.start_err = None, False, ""
        self.STATE = Path(args.out_root) / "state.json"          # chaining between stage runs

    # ------------------------------------------------------------------ output
    def stats(self):
        R = self.R
        steps = [{"step": s.step, "ok": s.ok, "reason": s.reason} for s in (R.steps if R else [])]
        print("[stats] " + json.dumps({"type": "stage", "stage": self.args.stage, "phase": self.phase,
                                       "steps": steps[-12:], "dir": rel(self.out), "dry_run": self.args.dry_run,
                                       "backend": self.args.backend, "map": getattr(self, "panel_map", None),
                                       "target": getattr(self, "panel_target", None)}, ensure_ascii=False),
              flush=True)

    def save_img(self, name, rgb, why=""):
        import cv2
        p = self.out / f"{name}.png"
        cv2.imwrite(str(p), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
        self.images.append(rel(p))
        print(f"[stage] 이미지: {rel(p)}" + (f"  ({why})" if why else ""), flush=True)

    def snapshot(self, tag):
        """Both camera frames now (start / end)."""
        for cam in ("overview", "wrist"):
            try:
                self.env._frames = {}
                self.save_img(f"{tag}_{cam}", self.env._native(cam), f"{cam} {tag}")
            except Exception as e:                               # noqa: BLE001
                print(f"[stage] {cam} 프레임 저장 못 함: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ state (chaining)
    def save_state(self):
        d = {"time": time.time(), "when": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": self.args.backend,
             "stage": self.args.stage, "dir": rel(self.out), "done": self.done}
        arrays = {}
        if self.r1 is not None:
            d["r1"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.r1.items()
                       if k != "mask" and not k.startswith("gt_")}
            arrays["r1_mask"] = self.r1["mask"]
        if self.bowl is not None:
            d["bowl"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.bowl.items() if k != "mask"}
            arrays["bowl_mask"] = self.bowl["mask"]
        self.STATE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.STATE.with_suffix(".npz"), **arrays)
        self.STATE.write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str))

    def load_state(self, color):
        if not self.STATE.exists():
            return "저장된 상태 없음"
        d = json.loads(self.STATE.read_text())
        age = time.time() - d.get("time", 0)
        if d.get("backend") != self.args.backend:
            return f"저장된 상태의 backend {d.get('backend')} ≠ {self.args.backend}"
        if age > STATE_MAX_AGE_S:
            return f"저장된 상태가 오래됨 ({age / 60:.0f}분 전)"
        z = np.load(self.STATE.with_suffix(".npz"))
        if "r1" in d and "r1_mask" in z.files and d["r1"].get("color") == color:
            r1 = dict(d["r1"], mask=z["r1_mask"].astype(bool))
            r1["xyz"] = np.asarray(r1["xyz"], float)
            self.r1 = r1
        if "bowl" in d and "bowl_mask" in z.files:
            self.bowl = dict(d["bowl"], mask=z["bowl_mask"].astype(bool), center=np.asarray(d["bowl"]["center"], float))
        self.state_src = f"{rel(self.STATE)} ({d.get('when')}, {d.get('stage')} 단계, {d.get('dir')})"
        if self.r1 is None and "r1" in d:
            return f"저장된 목표 색이 {d['r1'].get('color')} (지금 {color})"
        return ""

    # ------------------------------------------------------------------ setup
    def setup(self) -> int:
        from ..app import build_robot
        from .config import RealConfigError, env_config, load_real_config
        from .env import RealEnv
        from .run import CONFIRM_STDIN, make_hardware
        a = self.args
        CONFIRM_STDIN["on"] = bool(a.confirm_stdin)
        try:
            rc = load_real_config(a.real_config)
            cfg = env_config(rc, a.config, a.set)
            hw = make_hardware(a, rc, cfg)
            if a.stage in MOVES and not a.dry_run:
                rc.validate(a.backend)
            else:
                rc.validate("sim")                               # perception / dry run: no motor value is written
                if rc.grip_open_pct is None:                     # reading only: placeholder units, never written
                    rc.grip_open_pct, rc.grip_closed_pct = 100.0, 0.0
                    print("[stage] 그리퍼 보정값(gripper_open/closed_pct)이 비어 있어 읽기용 임시값(100/0)을 써요")
                if rc.current_min_mA is None:
                    rc.current_min_mA = 1.0
        except RealConfigError as e:
            print(f"[stage] 설정 오류: {e}")
            self.start_err = f"설정 오류: {e}"
            return 2
        self.rc, self.cfg = rc, cfg
        read_only = a.dry_run or a.stage in READ_ONLY
        a.env_cfg, a.viewer = cfg, False
        print(f"[stage] {KO[a.stage]} ({a.stage}) · backend {a.backend} · "
              + ("DRY-RUN: 모터에 아무것도 쓰지 않음 (토크 그대로)" if read_only and a.stage not in READ_ONLY else
                 "읽기 전용 (움직이지 않음)" if read_only else "실제 동작")
              + f" · 색 {a.color} · 결과 {rel(self.out)}", flush=True)
        box = {}

        def make_env(c):
            env = RealEnv(c, rc, hw, dry_run=read_only)
            box["env"] = env
            print("[stage] 하드웨어 연결 중 (" + ("읽기 전용" if read_only else "토크 켬, 현재 자세 유지") + ")…", flush=True)
            return env.connect(read_only=read_only, cameras=True)

        self.phase = "정책 로딩" if a.stage in NEEDS_POLICY or a.prep_on else "연결"
        self.stats()
        try:
            if a.stage in NEEDS_POLICY or (a.prep_on and a.stage in CHAIN[1:]):
                print("[stage] 정책 로딩 중…", flush=True)
                self.R = build_robot(a, make_env)
            else:
                from perception import TargetFinder
                from verify import make_verifier
                from ..skills import Robot
                env = make_env(cfg)
                finder = TargetFinder(env) if env._ov_K is not None else None
                self.R = Robot(env, finder, None, None, make_verifier(cfg.pipeline.verify), say=print)
        except KeyboardInterrupt:
            print("\n[stage] 시작 중 중단")
            if "env" in box:
                box["env"].hold()
                box["env"].close()
            return 130
        except SystemExit as e:                                  # build_robot: missing checkpoint
            print(f"[stage] 시작 실패: {e}")
            self.start_err = str(e)
            if "env" in box:
                box["env"].close()
            return 2
        except Exception as e:                                   # noqa: BLE001
            print(f"[stage] 시작 실패: {type(e).__name__}: {e}")
            self.start_err = f"{type(e).__name__}: {e}"
            if "env" in box:
                box["env"].close()
            return 2
        self.env = self.R.env
        if a.backend == "sim" and hasattr(self.env.hw, "new_scene"):
            print(f"[stage] sim 장면 seed {self.env.hw.seed}")
        return 0

    # ------------------------------------------------------------------ helpers
    def ask(self, prompt, default=False) -> bool:
        from .run import _ask
        if self.args.yes:
            print(prompt + "y (--yes)")
            return True
        return _ask(prompt, default)

    def pose_text(self):
        env = self.env
        q = env.get_joint_positions()
        p = env.tcp_pose()[0]
        d = np.rad2deg(np.abs(q - env.home_q)).max()
        return (f"관절 {np.round(np.rad2deg(q), 1).tolist()} deg, TCP {np.round(p * 1000).astype(int).tolist()} mm, "
                f"그리퍼 {env.get_gripper_state()['position']:.2f}, 홈과 최대 {d:.1f}°"), d

    def go_home(self, why=""):
        env = self.env
        print(f"[stage] 홈으로 이동: {np.round(np.rad2deg(env.home_q), 1).tolist()} deg (최대 {self.rc.home_speed} rad/s)"
              + (f" — {why}" if why else ""), flush=True)
        self.R.run("home", lambda R: R.env.go_home() or {}, status=lambda o: "홈 자세 도착")

    # ------------------------------------------------------------------ stages
    def st_perceive(self):
        from .. import skills as S
        from ..executor import _bowl_status, _perceive_status
        a, R = self.args, self.R
        txt, d = self.pose_text()
        if d > 5:
            print(f"[stage] 주의: 팔이 홈 자세가 아니에요 ({txt}) — overview에서 팔이 큐브/그릇을 가릴 수 있어요")
        cams = ["overview", "wrist"] if a.camera == "both" else [a.camera]
        self.env._frames = {}
        if "overview" in cams and R.finder is None:            # no overview calibration: 2D HSV only
            from ..real_check import hsv_overlay, print_hsv_report
            rgb = self.env.render("overview")
            self.save_img("overview", rgb, "overview")
            over, rep = hsv_overlay(rgb, self.cfg)
            print_hsv_report(rep)
            self.save_img("overview_hsv", over, "overview HSV (3D 위치 없음: calibration.overview K / T_world_cam 전)")
            n = rep.get(a.color, {}).get("n", 0)
            R.steps.append(_step("overview_hsv", bool(n), f"overview: {a.color} {n}개, 그릇 "
                                 f"{rep.get('bowl', {}).get('n', '?')} (보정 전이라 위치·도달 판단 없음)", {"report": rep}))
            print(f"  [overview_hsv] {'✓' if n else '✗'} {R.steps[-1].reason}")
        elif "overview" in cams:
            rgb = self.env.render("overview")
            self.save_img("overview", rgb, "인식에 쓴 overview")
            self.dirty = True
            try:
                self.bowl = R.run("detect_bowl", S.detect_bowl, "stage", status=_bowl_status)
            except S.SkillFailed:
                pass
            try:
                self.r1 = R.run("perceive", S.perceive, a.color, 0, status=_perceive_status)
            finally:
                self.save_img("overview_detect", self.draw_overview(rgb), "검출: 노랑 = 그 색 큐브, 초록 = 목표, 하늘 = 그릇")
        if "wrist" in cams:
            from ..real_check import hsv_overlay, print_hsv_report
            wr = self.env.render("wrist")
            self.save_img("wrist", wr, "wrist")
            over, rep = hsv_overlay(wr, self.cfg, wrist=True)
            print_hsv_report(rep)
            self.save_img("wrist_hsv", over, "wrist HSV (색 = 검출 픽셀, 갈색 = 그릇)")
            R.steps.append(_step("wrist_hsv", bool(rep.get(a.color, {}).get("n")),
                                 f"wrist: {a.color} {rep.get(a.color, {}).get('n', 0)}개, 그릇 {rep.get('bowl', {}).get('n', '?')}",
                                 {"report": rep}))
            print(f"  [wrist_hsv  ] {'✓' if R.steps[-1].ok else '✗'} {R.steps[-1].reason}")
            if not R.steps[-1].ok and "overview" not in cams:
                raise S.SkillFailed(f"wrist에서 {a.color} 큐브가 안 보여요", "fail", "not_found")

    # ------------------------------------------------------------------ choose
    PAL = {"red": (255, 40, 40), "orange": (255, 140, 0), "yellow": (255, 230, 0), "green": (0, 210, 0),
           "blue": (40, 110, 255), "purple": (180, 60, 255)}
    LETTER = {"red": "r", "orange": "o", "yellow": "y", "green": "g", "blue": "b", "purple": "p"}

    def st_choose(self):
        """Every candidate cube of every color + the bowl as masks; the --color target picked by the pipeline's
        own rule (skills.perceive: reachable, not in the bowl, select_rule); masked image + text map."""
        from .. import skills as S
        from ..executor import _bowl_status, _perceive_status
        a, R = self.args, self.R
        txt, d = self.pose_text()
        if d > 5:
            print(f"[stage] 주의: 팔이 홈 자세가 아니에요 ({txt}) — overview에서 팔이 큐브/그릇을 가릴 수 있어요")
        self.env._frames = {}
        rgb = self.env.render("overview")
        self.save_img("choose_overview", rgb, "overview 원본")
        if R.finder is None:
            raise S.SkillFailed("overview 보정(calibration.overview K / T_world_cam)이 없어 위치·도달을 몰라요: "
                                "'인식만'(HSV)으로 색 검출만 볼 수 있어요", "refusal", "no_calibration")
        self.dirty = True
        try:
            self.bowl = R.run("detect_bowl", S.detect_bowl, "choose", status=_bowl_status)
        except S.SkillFailed:
            self.bowl = None
        cands = []
        for c in self.cfg.cubes.colors:
            res = R.finder.find(rgb, c)
            for i, inst in enumerate(res["instances"]):
                xyz = res["xyz_all"][i]
                ok = res["reach"][i][0] if i < len(res["reach"]) else False
                cands.append({"color": c, "mask": inst.mask, "uv": [int(v) for v in inst.centroid],
                              "xyz": None if xyz is None else np.round(np.asarray(xyz, float), 3).tolist(),
                              "reach": bool(ok), "in_bowl": S.in_bowl(R, xyz)})
        print(f"[stage] 후보 {len(cands)}개 (번호 = 이미지의 숫자):")
        print(f"   #  {'색':<7} {'픽셀(u,v)':<11} {'위치 xyz [m]':<24} 상태")
        for k, c in enumerate(cands):
            state = "그릇 안" if c["in_bowl"] else ("닿음" if c["reach"] else "안 닿음")
            print(f"  {k:2d}  {c['color']:<7} {str(tuple(c['uv'])):<11} {str(c['xyz']):<24} {state}")
        try:
            self.r1 = R.run("choose", S.perceive, a.color, 0, status=_perceive_status)
        finally:
            tgt = None if self.r1 is None else next(
                (k for k, c in enumerate(cands) if c["color"] == a.color and np.array_equal(c["mask"], self.r1["mask"])),
                None)
            img, only = self.draw_choose(rgb, cands, tgt)
            self.save_img("choose_masked", img, "마스킹 화면: 색 = 후보 마스크, 흰 테두리 + TARGET = 고른 물체, 갈색 = 그릇")
            self.save_img("choose_mask_only", only, "마스크만 (검은 배경)")
            self.print_map(rgb.shape[:2], cands, tgt)
            if tgt is not None:
                self.panel_target = (f"고른 물체 @: #{tgt} {a.color}, xyz {cands[tgt]['xyz']} m, "
                                     f"yaw {np.rad2deg(self.r1['yaw']):.0f}°")
                print(f"[stage] 고른 물체: #{tgt} {a.color} 큐브, xyz {cands[tgt]['xyz']} m, "
                      f"yaw {np.rad2deg(self.r1['yaw']):.0f}° → 다음 단계(Approach_to_obj)가 이걸 써요")
            else:
                self.panel_target = f"고를 {a.color} 큐브 없음 (후보 {len(cands)}개)"
            self.stats()

    def draw_choose(self, rgb, cands, tgt):
        import cv2
        rgb = np.asarray(rgb)
        img = (rgb * 0.35).astype(np.uint8)                         # dimmed scene, masks in full color
        only = np.zeros_like(rgb)
        if self.bowl is not None and self.bowl.get("mask") is not None:
            b = self.bowl["mask"]
            img[b] = (0.5 * rgb[b] + 0.5 * np.array([150, 90, 40])).astype(np.uint8)
            only[b] = (150, 90, 40)
        for k, c in enumerate(cands):
            m = c["mask"]
            col = np.array(self.PAL.get(c["color"], (255, 255, 255)))
            img[m] = (0.3 * rgb[m] + 0.7 * col).astype(np.uint8)
            only[m] = col
            u, v = c["uv"]
            tag = f"{k}" + ("" if c["reach"] else " x") + (" in" if c["in_bowl"] else "")
            cv2.putText(img, tag, (u + 8, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if tgt is not None:
            m = cands[tgt]["mask"].astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for im in (img, only):
                cv2.drawContours(im, cnts, -1, (255, 255, 255), 3)
            u, v = cands[tgt]["uv"]
            cv2.putText(img, "TARGET", (u - 30, v - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"choose: {self.args.color}  (x = out of reach, in = in bowl)", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img, only

    def text_map(self, hw, cands, tgt, cols=48, max_rows=22) -> list[str]:
        """The masked screen as text (the TUI shows no images), cropped to the objects: letter = cube color,
        @ = target, ~ = bowl."""
        h, w = hw
        layers = []
        if self.bowl is not None and self.bowl.get("mask") is not None:
            layers.append((self.bowl["mask"], "~"))
        layers += [(c["mask"], self.LETTER.get(c["color"], "?")) for c in cands]
        if tgt is not None:
            layers.append((cands[tgt]["mask"], "@"))
        y0, y1, x0, x1 = 0, h, 0, w
        if layers:                                     # crop to the objects (+ margin): bigger letters
            ys_, xs_ = np.nonzero(np.any([m for m, _ in layers], axis=0))
            pad = 30
            y0, y1 = max(0, ys_.min() - pad), min(h, ys_.max() + pad)
            x0, x1 = max(0, xs_.min() - pad), min(w, xs_.max() + pad)
        rows = int(np.clip(round(cols * (y1 - y0) / max(x1 - x0, 1) / 2), 6, max_rows))
        ys = np.linspace(y0, y1, rows + 1).astype(int)
        xs = np.linspace(x0, x1, cols + 1).astype(int)
        grid = [[" "] * cols for _ in range(rows)]
        for m, ch in layers:
            for r in range(rows):
                band = m[ys[r]:ys[r + 1]]
                if not band.any():
                    continue
                for q in range(cols):
                    if band[:, xs[q]:xs[q + 1]].any():
                        grid[r][q] = ch
        return ["".join(r) for r in grid]

    def print_map(self, hw, cands, tgt):
        rows = self.text_map(hw, cands, tgt)
        print("[stage] 마스킹 화면 (overview, r o y g b p = 큐브 색, @ = 고른 물체, ~ = 그릇):")
        print("  +" + "-" * len(rows[0]) + "+")
        for row in rows:
            print("  |" + row + "|")
        print("  +" + "-" * len(rows[0]) + "+")
        self.panel_map = self.text_map(hw, cands, tgt, cols=46, max_rows=10)      # the TUI panel (no scrolling)

    def draw_overview(self, rgb):
        import cv2
        img = np.asarray(rgb).copy()
        try:
            res = self.R.finder.find(rgb, self.args.color)
        except Exception:                                        # noqa: BLE001
            return img
        for i, inst in enumerate(res["instances"]):
            cnts, _ = cv2.findContours(inst.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            tgt = self.r1 is not None and np.array_equal(inst.mask, self.r1.get("mask"))
            cv2.drawContours(img, cnts, -1, (0, 255, 0) if tgt else (255, 230, 0), 3 if tgt else 1)
            u, v = (int(x) for x in inst.centroid)
            ok = res["reach"][i][0] if i < len(res["reach"]) else None
            cv2.putText(img, f"{i}{'' if ok else ' x'}", (u + 6, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 0) if tgt else (255, 230, 0), 1)
        if self.bowl is not None and self.bowl.get("mask") is not None:
            cnts, _ = cv2.findContours(self.bowl["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 200, 255), 2)
        return img

    def need_r1(self):
        from .. import skills as S
        if self.r1 is None:
            why = self.load_state(self.args.color) if not self.args.prep_on else "준비 단계에서 인식 실패"
            if self.r1 is None:
                raise S.SkillFailed(f"목표 큐브 정보가 없어요 ({why}): 먼저 'choose' 또는 'Approach_to_obj'를 실행하세요 "
                                    f"(또는 준비=yes)", "refusal", "no_state")
            print(f"[stage] 목표 큐브: 저장된 상태에서 ({self.state_src}): {self.args.color} xyz "
                  f"{np.round(self.r1['xyz'], 3).tolist()}, yaw {np.rad2deg(self.r1['yaw']):.0f}°")

    def need_bowl(self):
        from .. import skills as S
        if self.bowl is None:
            self.load_state(self.args.color)
        if self.bowl is None:
            try:
                self.bowl = self.R.run("detect_bowl", S.detect_bowl, "now")
                self.dirty = True
            except S.SkillFailed:
                raise S.SkillFailed("그릇 위치를 몰라요: 먼저 'choose'를 실행하세요 (홈 자세에서)", "refusal", "no_bowl")
        self.R.bowl = self.bowl
        print(f"[stage] 그릇: 중심 {np.round(self.bowl['center'][:2], 3).tolist()} ({self.bowl.get('where')})")

    def tracker_after_grasp(self, phase_bowl=False):
        """A fresh process after the grasp: the tracker as the pipeline has it then (cube closed in the hand)."""
        import run_pipeline as rp
        R, r1, env = self.R, self.r1, self.env
        if R.tracker is not None and getattr(R.tracker, "closed", False):
            tr = R.tracker
        else:
            tr = R.new_tracker()
            p = env.tcp_pose()[0]
            in_hand = p - np.array([0.0, 0.0, rp.P.grasp_dz])
            tr.set_cube(r1["mask"], in_hand, r1["yaw"], None, r1["color"])
            tr.on_close()
            print("[stage] 마스크 추적기: 지금 TCP 아래에 쥔 큐브가 있다고 보고 시작 (잡기를 다른 실행에서 했음)")
        if self.bowl is not None:
            tr.set_bowl(self.bowl["mask"], self.bowl["center"])
        if phase_bowl:
            tr.switch_to_bowl()
        return tr

    def st_mv_to_cube(self):
        from .. import skills as S
        from ..executor import _mv_status
        self.need_r1()
        self.R.new_tracker()
        self.R.run("mv_to_cube", S.mv_to_cube, self.r1, status=_mv_status)

    def st_grasp(self):
        from .. import skills as S
        from ..executor import MAX_REGRASPS, _grasp_status, _mv_status
        self.need_r1()
        R = self.R
        if R.tracker is None:
            R.new_tracker()
        p = self.env.tcp_pose()[0]
        dxy = float(np.linalg.norm(p[:2] - self.r1["xyz"][:2]))
        if dxy > 0.06:
            print(f"[stage] 주의: TCP가 목표 큐브에서 {dxy * 100:.1f} cm 떨어져 있어요 (보통 'Approach_to_obj' 다음에 실행)")
        for k in range(MAX_REGRASPS + 1):
            try:
                R.run("grasp", S.grasp, self.r1, status=_grasp_status)
                return
            except S.SkillFailed as e:
                if e.code != "failed_grip" or R.mv_pol is None or k == MAX_REGRASPS:
                    raise
                R.say(f"  [grasp      ] 다시 잡기 {k + 1}/{MAX_REGRASPS} (지금 위치에서 Approach_to_obj부터)")
                R.run("mv_to_cube", S.mv_to_cube, self.r1, status=_mv_status)

    def st_verify(self):
        from .. import skills as S
        self.need_r1()
        R = self.R
        try:
            self.need_bowl()
        except S.SkillFailed:
            print("[stage] 그릇 위치 없이 확인 (마스크는 큐브에 머묾)")
        if not (R.tracker is not None and getattr(R.tracker, "closed", False)):
            self.tracker_after_grasp()
            R.verifier.begin(self.env, R.tracker)
        elif self.bowl is not None:
            R.tracker.set_bowl(self.bowl["mask"], self.bowl["center"])
        R.run("verify", S.verify, self.r1, status=lambda o: "큐브를 쥐고 있어요")

    def st_mv_to_bowl(self):
        from .. import skills as S
        from ..executor import _mtb_status
        self.need_r1()
        self.need_bowl()
        if not (self.R.tracker is not None and self.R.tracker.phase == "bowl"):
            self.tracker_after_grasp(phase_bowl=True)
        self.R.run("mv_to_bowl", S.mv_to_bowl, status=_mtb_status)

    def st_place(self):
        from .. import skills as S
        self.need_r1()
        self.need_bowl()
        if not (self.R.tracker is not None and self.R.tracker.phase == "bowl"):
            self.tracker_after_grasp(phase_bowl=True)
        self.R.run("place", S.place, self.r1, status=lambda o: f"그릇에 놓았어요 ({o['steps']} steps)")

    def st_home(self):
        self.go_home()

    def st_gripper(self, open_):
        env = self.env
        g = env.grip_open if open_ else env.grip_closed
        self.R.run("gripper", lambda R: R.env.move_to(R.env.get_joint_positions(), g) or
                   {"position": R.env.get_gripper_state()["position"]},
                   status=lambda o: f"그리퍼 {'열림' if open_ else '닫힘'} (측정 {o['position']:.2f}, "
                                    f"전류 {env.get_gripper_state()['current_mA']:.0f} mA)")

    def st_pipeline(self):
        from ..executor import pick_place
        res = pick_place(self.R, self.args.color)
        self.pick = res.to_dict()
        from .. import skills as S
        if not res.ok:
            raise S.SkillFailed(res.reason, res.kind, "pipeline")

    # ------------------------------------------------------------------ main flow
    def plan(self) -> list[str]:
        a = self.args
        if a.stage in CHAIN and a.prep_on:
            return CHAIN[:CHAIN.index(a.stage) + 1]
        return [a.stage]

    def run(self) -> int:
        from .. import skills as S
        a = self.args
        code = self.setup()
        if code:
            self.write("start_failed", code, f"시작 실패: {self.start_err}")
            return code
        env = self.env
        plan = self.plan()
        if len(plan) > 1:
            print(f"[stage] 준비 포함 순서: {' → '.join(KO[s] for s in plan)}")
        moving = a.stage in MOVES and not a.dry_run
        kind, reason, code = "success", "", 0
        try:
            self.snapshot("start")
            txt, d = self.pose_text()
            print(f"[stage] 현재: {txt}", flush=True)
            if moving:
                first_move = next(s for s in plan if s in MOVES)
                from_home = first_move in ("mv_to_cube", "pipeline", "home")
                if from_home and first_move != "home":
                    if not self.ask("홈 자세로 천천히 이동한 뒤 시작할까요? 팔 주변을 비우세요 [y/N] ", False):
                        raise _Cancel()
                elif first_move != "home":
                    if not self.ask(f"지금 자세에서 '{KO[first_move]}'를 시작할까요? 팔 주변을 비우세요 [y/N] ", False):
                        raise _Cancel()
                elif not self.ask("홈 자세로 천천히 이동할까요? 팔 주변을 비우세요 [y/N] ", False):
                    raise _Cancel()
            for s in plan:
                self.phase = KO[s]
                self.stats()
                print(f"[stage] ▶ {KO[s]} ({s})", flush=True)
                if s in ("mv_to_cube", "pipeline") and moving:
                    self.go_home("시작 자세")
                    if s == "mv_to_cube" and self.r1 is None and not a.prep_on:
                        self.load_state(a.color)
                if s.startswith("gripper"):
                    self.st_gripper(s == "gripper_open")
                else:
                    getattr(self, f"st_{s}")()
                self.done.append(s)
                self.stats()
            reason = "; ".join(st.reason for st in self.R.steps[-3:]) or "완료"
        except _Cancel:
            env.hold()
            kind, reason, code = "cancel", "취소 (현재 자세 유지)", 1
            print("[stage] 취소했어요. (현재 자세 유지)")
        except S.SkillFailed as e:
            env.hold()
            kind, reason, code = e.kind, e.reason, 1
        except KeyboardInterrupt:
            env.hold()
            kind, reason, code = "stopped", "중단 (Ctrl-C / Space): 현재 자세 유지", 130
            print("\n[stage] 중단: 현재 자세를 유지해요.", flush=True)
        except Exception as e:                                   # noqa: BLE001
            import traceback
            traceback.print_exc()
            env.hold()
            kind, reason, code = "error", f"{type(e).__name__}: {e}", 1
            print(f"\n[stage] 오류로 정지 (현재 자세 유지): {reason}")
        finally:
            self.phase = "마무리"
            self.stats()
            try:
                if self.dirty:                       # this run perceived something new
                    self.save_state()
                    print(f"[stage] 상태 저장: {rel(self.STATE)} (다음 단계가 이어서 씀)")
                self.snapshot("end")
                ends_ok = kind == "success" and a.stage in ("home", "pipeline", "gripper_open", "gripper_close")
                if moving and kind != "cancel" and env.stats["steps"] and not ends_ok:
                    if not a.yes and self.ask("홈 자세로 천천히 돌아갈까요? (다음 단계를 이어서 하려면 n) [y/N] ", False):
                        self.go_home("종료")
            except KeyboardInterrupt:
                env.hold()
                print("\n[stage] 홈 복귀 안 함: 현재 자세 유지")
            except Exception as e:                               # noqa: BLE001
                env.hold()
                print(f"[stage] 홈 복귀 실패 (현재 자세 유지): {e}")
            st = env.stats
            print(f"[stage] 안전 필터: {st['steps']} 스텝 중 속도 제한 {st['rate_limited']}, 관절 한계 {st['joint_clipped']}, "
                  f"바닥 정지 {st['floor_holds']}, 재동기 {st['resyncs']}, 주기 초과 {st['overruns']}")
            self.write(kind, code, reason)
            env.close()
            print("[stage] 종료" + ("" if not moving or self.rc.torque_off_on_exit else " (토크 유지)"), flush=True)
        return code

    def write(self, kind, code, reason=""):
        from ..play import _json_default
        a = self.args
        steps = [s.to_dict() for s in self.R.steps] if self.R else []
        ok = code == 0
        res = {"stage": a.stage, "ko": KO[a.stage], "ok": ok, "kind": kind, "reason": reason, "exit_code": code,
               "backend": a.backend, "dry_run": a.dry_run, "color": a.color, "prep": a.prep_on, "done": self.done,
               "steps": steps, "images": self.images, "state_from": self.state_src,
               "safety": self.env.stats if self.env else None, "pick": getattr(self, "pick", None),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (self.out / "result.json").write_text(json.dumps(res, indent=1, default=_json_default, ensure_ascii=False))
        mark = "성공 ✓" if ok else ("취소" if kind == "cancel" else "중단" if code == 130 else "실패 ✗")
        print(f"[stage] 결과: {mark} — {KO[a.stage]}: {reason or kind}"
              + ("  [DRY-RUN: 팔은 움직이지 않았어요]" if a.dry_run and a.stage in MOVES else ""))
        for s in steps:
            print(f"[stage]   {'✓' if s['ok'] else '✗'} {s['step']}: {s['reason']}")
        print(f"[stage] 결과 폴더: {rel(self.out)} (result.json, log.txt, 이미지 {len(self.images)}장)", flush=True)
        self.phase = mark
        self.stats()


class _Cancel(Exception):
    pass


def _step(name, ok, reason, data):
    from ..skills import StepResult
    return StepResult(name, ok, reason, 0.0, 0.0, data)


def main(argv=None) -> int:
    from ..app import add_args
    from .run import add_real_args
    ap = argparse.ArgumentParser(prog="python -m framework.real.stage", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    add_args(ap)
    add_real_args(ap)
    ap.add_argument("--color", default="red", help="target cube color")
    ap.add_argument("--camera", choices=["overview", "wrist", "both"], default="both", help="perceive: which camera")
    ap.add_argument("--prep", choices=["auto", "yes", "no"], default="auto",
                    help="run the stages before this one first (auto: sim / fake yes, omx no = saved state)")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    a = ap.parse_args(argv)
    a.seed = a.seed if "--seed" in (argv or sys.argv) else None
    a.prep_on = a.prep == "yes" or (a.prep == "auto" and a.backend != "omx")
    if a.color not in ("red", "orange", "yellow", "green", "blue", "purple"):
        ap.error(f"--color: {a.color}")
    run = StageRun(a)
    sys.stdout = Tee(sys.stdout, run.out / "log.txt")
    return run.run()


if __name__ == "__main__":
    sys.exit(main())
