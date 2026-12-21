"""./run_framework.sh --real [--dry-run] [--backend omx|sim|fake]: the interactive program on the real OMX.

Same policies, perception and skills as the simulation (framework.play), on framework.real.env.RealEnv. No MuJoCo
on the omx / fake backends. GT scoring (--score) does not exist here.

Start: policies load, the hardware connects (dry run: torque stays off), then after a confirmation the arm moves
slowly to the home pose. Ctrl-C during a command: the arm holds its current pose and the program shuts down
(asks whether to go home slowly first). q / 종료: the same shutdown."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

from ..executor import execute
from ..parser import make_parser
from .config import RealConfigError, env_config, load_real_config
from .env import RealEnv

BACKENDS = ("omx", "sim", "fake")


def add_real_args(ap):
    g = ap.add_argument_group("real robot (--real)")
    g.add_argument("--real", action="store_true", help="real OMX + cameras (configs/real.yaml) instead of the simulation")
    g.add_argument("--dry-run", action="store_true",
                   help="--real: torque off; cameras, perception and policy inference run, the commands are only "
                        "printed")
    g.add_argument("--backend", choices=BACKENDS, default="omx",
                   help="--real: omx = the robot (default); sim = MuJoCo as the hardware (test); fake = recorded "
                        "frames + a simulated joint follower (test, no MuJoCo; --fake-frames)")
    g.add_argument("--real-config", default=None, help="real-robot YAML (default configs/real.yaml)")
    g.add_argument("--fake-frames", default=None, help="--backend fake: .npz from python -m framework.real.fake --record")
    g.add_argument("--yes", action="store_true", help="--real: do not ask before moving to the home pose (tests)")
    g.add_argument("--confirm-stdin", action="store_true",
                   help="--real: ask the confirmations on stdin even without a terminal (the SSH TUI pipes its "
                        "input line); without it a non-terminal stdin takes the default answer")


CONFIRM_STDIN = {"on": False}


def _ask(prompt: str, default: bool) -> bool:
    if not sys.stdin.isatty() and not CONFIRM_STDIN["on"]:
        return default
    try:
        a = input(prompt).strip().lower()
    except EOFError:
        return default
    return default if not a else a in ("y", "yes", "ㅇ", "예", "네")


def make_hardware(args, rc, cfg):
    from .hardware import FakeHardware, OmxHardware, SimHardware
    if args.backend == "omx":
        return OmxHardware(rc)
    if args.backend == "sim":
        hw = SimHardware(rc, cfg, seed=args.seed if args.seed is not None else random.randrange(1_000_000))
    else:
        if not args.fake_frames:
            raise RealConfigError("--backend fake 에는 --fake-frames <npz> 가 필요해요 (python -m framework.real.fake --record)")
        from sim.robots import get_robot
        home = cfg.robot.home_q if cfg.robot.home_q is not None else get_robot(cfg.robot.name).home_q
        hw = FakeHardware(rc, args.fake_frames, home)
    hw.fill_calibration(rc)
    return hw


def run_real(args) -> int:
    from ..app import build_robot, save_video
    from ..play import HELP, QUIT, RESET, USAGE, _json_default, scene_colors
    if args.score:
        sys.exit("--score 는 시뮬 전용(정답 GT 비교)이라 --real 에서는 쓸 수 없어요")
    CONFIRM_STDIN["on"] = bool(getattr(args, "confirm_stdin", False))
    if args.web or getattr(args, "viewer", False):
        print("[real] --web / viewer 는 시뮬 전용이라 무시해요")
    try:
        rc = load_real_config(args.real_config)
        cfg = env_config(rc, args.config, args.set)
        hw = make_hardware(args, rc, cfg)
        rc.validate(args.backend)
    except RealConfigError as e:
        print(f"[real] 설정 오류: {e}")
        return 2
    args.env_cfg = cfg
    args.viewer = False
    mode = "DRY-RUN (토크 끔, 명령은 출력만)" if args.dry_run else "실제 동작"
    print(f"[real] 백엔드 {args.backend}, {mode}, 제어 {cfg.sim.control_hz} Hz, 설정 {rc.path}")
    print("정책 로딩 중...")
    env_box = {}

    def make_env(c):
        env = RealEnv(c, rc, hw, dry_run=args.dry_run)
        env_box["env"] = env
        print("[real] 하드웨어 연결 중..." if args.backend == "omx" else f"[real] {args.backend} 백엔드 연결")
        return env.connect()

    try:
        R = build_robot(args, make_env)
    except KeyboardInterrupt:                                    # Ctrl-C while loading / connecting
        print("\n[real] 시작 중 중단")
        if "env" in env_box:
            env_box["env"].hold()
            env_box["env"].close()
        return 130
    except Exception as e:                                       # noqa: BLE001
        print(f"[real] 시작 실패: {type(e).__name__}: {e}")
        if "env" in env_box:
            env_box["env"].close()
        return 2
    env: RealEnv = R.env
    if not args.quiet:
        R.say = lambda *a, **k: None if a and str(a[0]).startswith("결과:") else print(*a, **k)
    parser = make_parser(args.parser, cfg.cubes.colors)
    q = env.get_joint_positions()
    print(f"[real] 현재 관절 {np.round(q, 3).tolist()} rad → 홈 {np.round(env.home_q, 3).tolist()} rad "
          f"(최대 {rc.home_speed} rad/s)")
    try:
        go = args.dry_run or args.yes or _ask("홈 자세로 천천히 이동할까요? 팔 주변을 비우세요 [y/N] ", False)
    except KeyboardInterrupt:
        go = False
        print()
    if not go:
        env.hold()
        print("취소했어요. (현재 자세 유지)")
        env.close()
        return 1
    log, code = [], 0

    def reset(first=False):
        seed = None
        if args.backend == "sim":
            seed = args.seed if (first and args.seed is not None) else random.randrange(1_000_000)
        R.reset_scene(seed)
        print("\n홈 자세" + (f" (sim 장면 seed {seed})" if seed is not None else "") + ". 테이블을 다시 봅니다.")
        log.append({"seed": seed, "results": []})

    try:
        reset(first=True)
        print("색을 입력하면 그 큐브를 그릇에 넣어요. help / ? = 사용법, r = 홈으로 가서 다시 보기, q = 종료")
        while True:
            try:
                print(f"\n남은 큐브: {scene_colors(R)}")
                line = input("색/명령> ").strip()
            except EOFError:
                print()
                break
            if not line:
                continue
            low = line.lower()
            if low in QUIT:
                break
            if low in HELP:
                print(USAGE.replace("새 랜덤 장면", "홈으로 가서 다시 보기 (실물)"))
                continue
            if low in RESET:
                reset()
                continue
            res = execute(R, parser, line)
            log[-1]["results"].append(res.to_dict())
            mark = {"success": "성공", "partial": "일부 성공", "refusal": "거절", "parse_error": "실행 안 함"}.get(res.kind, "실패")
            print(f"==> {mark}: {res.reason}  ({res.wall_s:.0f} s)")
    except KeyboardInterrupt:
        env.hold()
        print("\n[real] 중단: 현재 자세를 유지해요.")
        code = 130
    except Exception as e:                                       # noqa: BLE001
        env.hold()
        print(f"\n[real] 오류로 정지 (현재 자세 유지): {type(e).__name__}: {e}")
        code = 1
    finally:
        try:
            if not args.dry_run and _ask("홈 자세로 천천히 돌아갈까요? [Y/n] ", True):
                env.go_home()
        except KeyboardInterrupt:
            env.hold()
        except Exception as e:                                   # noqa: BLE001
            env.hold()
            print(f"[real] 홈 복귀 실패 (현재 자세 유지): {e}")
        st = env.stats
        print(f"[real] 안전 필터: {st['steps']} 스텝 중 속도 제한 {st['rate_limited']}, 관절 한계 {st['joint_clipped']}, "
              f"바닥 정지 {st['floor_holds']}, 재동기 {st['resyncs']}, 주기 초과 {st['overruns']}")
        save_video(args, R)
        if args.log_json:
            Path(args.log_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.log_json).write_text(json.dumps({"backend": args.backend, "dry_run": args.dry_run,
                                                       "safety": st, "sessions": log}, indent=1,
                                                      default=_json_default, ensure_ascii=False))
        env.close()
        print("종료" + (" (토크 유지)" if not (rc.torque_off_on_exit or args.dry_run) else ""))
    return code
