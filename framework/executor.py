"""Executor: Task -> skills, with main/run_pipeline.run_episode's retry / fallback policy.

  per cube (pick_place):
    detect_bowl at home (every command; previous estimate kept if not found)
    for attempt in 0 .. pipeline.max_retries:
      perceive                              attempt 0: refusal if not found / unreachable / already in the bowl
      loop: mv_to_cube, grasp               failed-grip exit -> mv_to_cube + grasp again from there (<= 2 regrasps,
                                            learned mv only)
      detect_bowl at the grasp done         only while the bowl is still unknown
      verify                                not held -> retry_reset (open, home), next attempt
      held but bowl unknown -> carry_home (closed) + detect_bowl (not found -> fail)
    mv_to_bowl, place, go_home, confirm (perceived cube of that color now in the bowl)

  per command (run_task):
    colors in the order mentioned, one cube each; "all" -> every cube of those colors (or of every color) until none
    is left outside the bowl within reach (a color stops at its first failure)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import skills as S
from .parser import Task
from .skills import SkillFailed, ko

MAX_REGRASPS = 2                  # = main/run_pipeline.MAX_REGRASPS (learned mv only)
MAX_ALL_PICKS = 24                # safety cap for "all"


@dataclass
class PickResult:
    color: str
    ok: bool
    kind: str                     # success | refusal | fail
    reason: str
    steps: list = field(default_factory=list)       # StepResult dicts
    info: dict = field(default_factory=dict)

    def to_dict(self):
        return {"color": self.color, "ok": self.ok, "kind": self.kind, "reason": self.reason, "info": self.info,
                "steps": self.steps}


@dataclass
class CommandResult:
    text: str
    ok: bool
    kind: str                     # success | partial | refusal | fail | parse_error
    reason: str
    task: dict | None = None
    picks: list = field(default_factory=list)
    wall_s: float = 0.0

    def to_dict(self):
        return {"text": self.text, "ok": self.ok, "kind": self.kind, "reason": self.reason, "task": self.task,
                "picks": [p.to_dict() for p in self.picks], "wall_s": round(self.wall_s, 2)}


def pick_place(R: S.Robot, color: str) -> PickResult:
    env = R.env
    max_retries = env.cfg.pipeline.max_retries
    k0 = len(R.steps)
    info = {"attempts": []}
    R.say(f"▶ {ko(color)} 큐브를 그릇에 넣을게요")
    R.new_tracker()
    try:
        prev = R.bowl
        try:
            R.run("detect_bowl", S.detect_bowl, "home", status=_bowl_status)
        except SkillFailed:
            R.bowl = prev                       # keep the earlier estimate (static bowl); else look again later
            if prev is not None:
                R.say("  [detect_bowl] 이전에 찾은 그릇 위치를 그대로 써요")
        for attempt in range(max_retries + 1):
            r1 = R.run("perceive", S.perceive, color, attempt, status=_perceive_status)
            if R.score:
                R.tracker.gt_cube_id = r1["gt_cube_id"]
            regrasps, r3, grasp_err = 0, None, None
            while True:
                r2 = R.run("mv_to_cube", S.mv_to_cube, r1, status=_mv_status)
                try:
                    r3 = R.run("grasp", S.grasp, r1, status=_grasp_status)
                    grasp_err = None
                except SkillFailed as e:
                    r3, grasp_err = e.data, e
                if (R.mv_pol is None or grasp_err is None or grasp_err.code != "failed_grip"
                        or regrasps >= MAX_REGRASPS):
                    break
                regrasps += 1
                R.say(f"  [grasp      ] 다시 잡기 {regrasps}/{MAX_REGRASPS} (지금 위치에서 큐브 위로 이동부터)")
            if R.bowl is None:
                try:
                    R.run("detect_bowl", S.detect_bowl, "grasp done", status=_bowl_status)
                except SkillFailed:
                    pass
            if R.bowl is not None:
                R.tracker.set_bowl(R.bowl["mask"], R.bowl["center"])
            att = {"attempt": attempt, "regrasps": regrasps, "mv_fallback": bool(r2.get("fallback")),
                   "grasp": None if grasp_err is None else grasp_err.code}
            held = False
            if grasp_err is None:
                try:
                    rv = R.run("verify", S.verify, r1, status=lambda o: "큐브를 쥐고 있어요")
                    held = True
                except SkillFailed as e:
                    rv = e.data
                att.update(held=held, gt_held=rv.get("gt_held"))
            info["attempts"].append(att)
            if held:
                if R.bowl is None:
                    R.run("carry_home", S.carry_home, status=lambda o: "큐브를 쥔 채 홈으로 (그릇을 다시 찾기)")
                    R.run("detect_bowl", S.detect_bowl, "home (carried)", status=_bowl_status)
                    R.tracker.set_bowl(R.bowl["mask"], R.bowl["center"])
                    R.tracker.switch_to_bowl()
                break
            if attempt == max_retries:
                raise SkillFailed(f"{max_retries + 1}번 시도했지만 {ko(color)} 큐브를 잡지 못했어요", "fail", "not_held")
            R.run("retry_reset", S.retry_reset, status=lambda o: f"그리퍼 열고 홈으로 → 다시 시도 ({attempt + 2}번째)")
        r5 = R.run("mv_to_bowl", S.mv_to_bowl, status=_mtb_status)
        info["mtb_fallback"] = bool(r5.get("fallback"))
        R.run("place", S.place, r1, status=lambda o: f"그릇에 놓았어요 ({o['steps']} steps)")
        R.run("go_home", S.go_home, status=lambda o: "홈으로 돌아왔어요")
        R.run("confirm", S.confirm, color, r1,
              status=lambda o: f"그릇 밖 {ko(color)} 큐브 {o['n_out_before']}→{o['n_out']}개, 그릇 안 영역에 보임")
        res = PickResult(color, True, "success", f"{ko(color)} 큐브를 그릇에 넣었어요")
    except SkillFailed as e:
        if e.kind == "fail" and R.steps and R.steps[-1].step not in ("go_home", "confirm", "retry_reset", "perceive"):
            _safe_home(R)
        res = PickResult(color, False, e.kind, e.reason)
    info["bowl_where"] = None if R.bowl is None else R.bowl.get("where")
    if R.score:
        info.update(_gt_score(R, color, k0))
    res.steps = [s.to_dict() for s in R.steps[k0:]]
    res.info = info
    R.say(f"  → {'성공' if res.ok else ('거절' if res.kind == 'refusal' else '실패')}: {res.reason}"
          + (f"   [GT: 그릇 안 {info.get('gt_in_bowl')}]" if R.score else ""))
    return res


def _safe_home(R):
    """After a failure mid-motion: open the gripper and go home so the next command starts from home."""
    try:
        R.run("retry_reset", S.retry_reset, status=lambda o: "그리퍼 열고 홈으로 (다음 명령 준비)")
    except SkillFailed:
        pass


def _gt_score(R, color, k0: int = 0) -> dict:
    """GT (evaluation only): did a cube of this color newly land in the bowl; masks IoU; yaw error."""
    env = R.env
    in_now = {c["id"] for c in env.cube_poses() if env.cube_in_bowl(c["id"])}
    new = in_now - R.gt_in_bowl
    R.gt_in_bowl = in_now
    p = [s for s in R.steps[k0:] if s.step == "perceive" and s.ok]
    tgt = p[-1].data.get("gt_cube_id") if p else None
    tpos = None if tgt is None else env.cube_pose(tgt)["pos"]
    out = {"gt_in_bowl": any(env.cube_pose(i)["color"] == color for i in new), "gt_new_in_bowl": sorted(new),
           # xy inside the bowl rim at any height (a cube resting on cubes stacked above the rim counts here only)
           "gt_target_in_bowl_xy": None if tpos is None else
           bool(np.linalg.norm(tpos[:2] - env.bowl_xy) < env.bowl_top_radius()),
           "gt_target_pos": None if tgt is None else env.cube_pose(tgt)["pos"].round(4).tolist(),
           "gt_wrong_color_in_bowl": any(env.cube_pose(i)["color"] != color for i in new)}
    if R.tracker is not None and hasattr(R.tracker, "summary"):
        out["gt_wrist_iou"] = R.tracker.summary()
    if p:
        out["gt_yaw_err_deg"] = p[-1].data.get("gt_yaw_err_deg")
        out["gt_xy_err_cm"] = p[-1].data.get("gt_xy_err_cm")
    b = [s for s in R.steps[k0:] if s.step == "detect_bowl" and s.ok]
    if b:
        out["gt_bowl_err_cm"] = b[-1].data.get("gt_center_err_cm")
    return out


def run_task(R: S.Robot, task: Task) -> list[PickResult]:
    palette = list(R.env.cfg.cubes.colors)
    if not task.all:
        return [pick_place(R, c) for c in task.colors]
    colors = task.colors or palette
    picks, stopped = [], set()
    while len(picks) < MAX_ALL_PICKS:
        progressed = False
        for c in colors:
            if c in stopped:
                continue
            r = pick_place(R, c)
            picks.append(r)
            if not r.ok:
                stopped.add(c)                  # nothing left (refusal) or a failure: stop this color
            progressed = progressed or r.ok
            if len(picks) >= MAX_ALL_PICKS:
                break
        if not progressed:
            break
    return picks


def summarize(text: str, task: Task, picks: list[PickResult]) -> CommandResult:
    ok = [p for p in picks if p.ok]
    if task.all:
        refusals = [p for p in picks if p.kind == "refusal"]
        fails = [p for p in picks if p.kind == "fail"]
        left = {p.color: p.reason for p in refusals}
        msg = f"{len(ok)}개를 그릇에 넣었어요"
        if fails:
            msg += f", {len(fails)}개 실패 ({'; '.join(p.reason for p in fails)})"
        unreach = [r for r in left.values() if "닿지 않는" in r]
        if unreach:
            msg += f". 남은 것: {'; '.join(unreach)}"
        if not ok and not fails:
            return CommandResult(text, False, "refusal", "옮길 수 있는 큐브가 없어요: " + "; ".join(left.values()),
                                 picks=picks)
        kind = "success" if not fails else ("partial" if ok else "fail")
        return CommandResult(text, not fails and bool(ok), kind, msg, picks=picks)
    if all(p.ok for p in picks):
        return CommandResult(text, True, "success", "; ".join(p.reason for p in picks), picks=picks)
    if len(picks) == 1:
        p = picks[0]
        return CommandResult(text, False, p.kind, p.reason, picks=picks)
    kind = "partial" if ok else ("refusal" if all(p.kind == "refusal" for p in picks) else "fail")
    return CommandResult(text, False, kind, "; ".join(f"{'✓' if p.ok else '✗'} {p.reason}" for p in picks), picks=picks)


def execute(R: S.Robot, parser, text: str) -> CommandResult:
    """One command end to end: parse (no motion on error) -> run_task -> summary. The scene is NOT reset."""
    t0 = time.perf_counter()
    R.say(f"명령: {text}")
    pr = parser.parse(text)
    if not pr.ok:
        R.say(f"  → 실행하지 않아요: {pr.error}")
        return CommandResult(text, False, "parse_error", pr.error, wall_s=time.perf_counter() - t0)
    R.say(f"  해석: {pr.task.describe()}")
    picks = run_task(R, pr.task)
    res = summarize(text, pr.task, picks)
    res.task = {"colors": pr.task.colors, "all": pr.task.all, "goal": pr.task.goal}
    res.wall_s = time.perf_counter() - t0
    R.say(f"결과: {'성공' if res.ok else {'refusal': '거절', 'partial': '일부 성공'}.get(res.kind, '실패')} — {res.reason}")
    return res


# ---------------------------------------------------------------------- status lines
def _bowl_status(o):
    return f"그릇 중심 {o['center'][:2].round(3).tolist()} [{o['where']}" + \
        (", 그릇 안 큐브 보정" if o.get("method") == "with cubes" else "") + "]" + (
        f" (GT 오차 {o['gt_center_err_cm']:.2f} cm)" if "gt_center_err_cm" in o else "")


def _perceive_status(o):
    s = (f"{ko(o['color'])} 큐브 {o['n_detected']}개 보임 (그릇 안 {o['n_in_bowl']}, 닿음 {o['n_reachable']}) → "
         f"xyz {o['xyz'].round(3).tolist()}, yaw {o['yaw'] * 57.2958:.0f}°")
    if "gt_yaw_err_deg" in o:
        s += f" (GT 오차 xy {o['gt_xy_err_cm']:.2f} cm, yaw {o['gt_yaw_err_deg']:.1f}°)"
    return s


def _mv_status(o):
    if o.get("fallback"):
        return f"학습 이동 시간 초과 → 스크립트 이동으로 큐브 위 도착"
    return f"큐브 위 도착 ({o.get('steps', 0)} steps)"


def _grasp_status(o):
    return f"잡고 들어 올렸어요 ({o['steps']} steps)"


def _mtb_status(o):
    if o.get("fallback"):
        return "학습 이동 시간 초과 → 스크립트 이동으로 그릇 위 도착"
    return f"그릇 위 도착 ({o.get('steps', 0)} steps, TCP 오차 {o.get('tcp_err_cm', 0):.2f} cm)"
