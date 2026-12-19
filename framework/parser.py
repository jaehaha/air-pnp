"""Command -> Task. Rule-based (no LLM, no network), Korean + English.

    p = RuleParser(palette)                      # palette = env.cfg.cubes.colors (names: red, orange, ...)
    r = p.parse("빨간 큐브 그릇에 넣어")          # ParseResult(task=Task(colors=['red'], ...), error=None)
    r = p.parse("분홍색 넣어")                    # ParseResult(task=None, error='분홍색 큐브는 없어요. ...')

The parser interface is CommandParser.parse(text) -> ParseResult: an LLM-backed parser can be dropped in later
by implementing the same method (make_parser(name) picks one)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# palette color -> words that name it (lowercase; Korean stems match with any suffix: 빨간색, 빨강이랑, ...)
COLOR_WORDS = {
    "red": ["빨강", "빨간", "빨갛", "붉은", "적색", "레드", "red"],
    "orange": ["주황", "오렌지", "orange"],
    "yellow": ["노랑", "노란", "노랗", "옐로", "yellow"],
    "green": ["초록", "녹색", "연두", "그린", "green"],
    "blue": ["파랑", "파란", "파랗", "청색", "블루", "blue"],
    "purple": ["보라", "퍼플", "바이올렛", "purple", "violet"],
}
KO_NAME = {"red": "빨간", "orange": "주황", "yellow": "노란", "green": "초록", "blue": "파란", "purple": "보라"}

# colors the scene does not have: recognized only to answer "there is no such cube"
OTHER_COLORS = {"분홍": "분홍색", "핑크": "분홍색", "pink": "pink", "검정": "검은색", "검은": "검은색", "black": "black",
                "하양": "흰색", "하얀": "흰색", "흰": "흰색", "white": "white", "회색": "회색", "gray": "gray", "grey": "gray",
                "갈색": "갈색", "brown": "brown", "하늘색": "하늘색", "남색": "남색", "금색": "금색", "은색": "은색"}

ALL_WORDS = ["전부", "모두", "모든", "전체", "싹", "all", "every", "everything", "each"]
ALL_TOKENS = {"다"}                         # whole-token only ("다 넣어"), not the verb ending "-다"
# destinations other than the bowl (as a goal: "상자에", "into the box"): refused (the only goal is the bowl)
OTHER_GOALS_KO = ["상자", "박스", "바구니", "선반", "컵", "접시", "바닥", "테이블", "책상", "로봇"]
OTHER_GOALS_EN = ["box", "basket", "shelf", "cup", "plate", "floor", "table", "desk", "robot"]
GOAL_RE_KO = re.compile(r"(" + "|".join(OTHER_GOALS_KO) + r")\s*(에다가|에다|에|으로|로|안에|위에|속에)")
GOAL_RE_EN = re.compile(r"\b(in|into|on|onto|to|inside)\s+(the\s+|a\s+|an\s+)?(" + "|".join(OTHER_GOALS_EN) + r")\b")
# picking one cube of a color by where it is: not supported (the perception picks the target)
SPATIAL = ["왼쪽", "오른쪽", "앞쪽", "뒤쪽", "가까운", "먼 ", "멀리", "가운데", "옆에", "left", "right", "nearest", "closest",
           "farthest", "front", "behind", "next to", "middle"]
# verbs that ask for something other than pick-and-place into the bowl
OTHER_ACTIONS = ["빼", "꺼내", "치워", "버려", "던져", "쌓아", "stack", "throw", "remove", "take out", "흔들", "밀어", "push"]
NEGATION = ["지 마", "지마", "지 말", "don't", "do not", "never"]
EXCLUDE = ["말고", "빼고", "제외", "except", "but not", "other than"]
WORD_RE = re.compile(r"[a-z]+|[가-힣]+|\S")


@dataclass
class Task:
    colors: list[str] = field(default_factory=list)     # palette names, in the order mentioned; [] + all -> every color
    goal: str = "bowl"
    all: bool = False                                    # every reachable cube of `colors` (or of every color), one by one
    text: str = ""

    def describe(self) -> str:
        what = ", ".join(KO_NAME.get(c, c) for c in self.colors) if self.colors else "모든 색"
        return f"{what} 큐브{' 전부' if self.all else ''} → 그릇"


@dataclass
class ParseResult:
    task: Task | None
    error: str | None = None             # Korean message for the user when task is None (no motion)

    @property
    def ok(self) -> bool:
        return self.task is not None


class CommandParser:
    """Interface: parse(text) -> ParseResult. Implementations must not move the robot."""
    name = "base"

    def __init__(self, palette):
        self.palette = list(palette)

    def parse(self, text: str) -> ParseResult:
        raise NotImplementedError


def _palette_ko(palette) -> str:
    return ", ".join(f"{KO_NAME.get(c, c)}({c})" for c in palette)


class RuleParser(CommandParser):
    name = "rule"

    def parse(self, text: str) -> ParseResult:
        raw = (text or "").strip()
        t = raw.lower()
        if not t:
            return ParseResult(None, "명령이 비어 있어요. 예: \"빨간 큐브 그릇에 넣어\"")
        if any(n in t for n in NEGATION):
            return ParseResult(None, f"부정 명령(\"{raw}\")은 실행하지 않아요. 옮길 큐브 색을 말해 주세요.")
        tokens = WORD_RE.findall(t)
        # colors in mention order (one entry per color)
        hits = []
        for c in self.palette:
            for w in COLOR_WORDS.get(c, [c]):
                for m in re.finditer(re.escape(w), t):
                    if w.isascii() and not _whole_word(t, m.start(), m.end()):
                        continue
                    hits.append((m.start(), c))
        colors = []
        for _, c in sorted(hits):
            if c not in colors:
                colors.append(c)
        others = sorted({v for k, v in OTHER_COLORS.items() if (k in t if not k.isascii() else
                                                                  any(_whole_word(t, m.start(), m.end())
                                                                      for m in re.finditer(re.escape(k), t)))})
        want_all = any(w in t for w in ALL_WORDS if not w.isascii()) or \
            any(w in tokens for w in ALL_WORDS if w.isascii()) or any(w in tokens for w in ALL_TOKENS)
        if any(e in t for e in EXCLUDE):
            return ParseResult(None, "제외 조건(\"~말고\", \"except\")은 아직 지원하지 않아요. 옮길 색을 직접 말해 주세요.")
        if any(a in t for a in OTHER_ACTIONS):
            return ParseResult(None, "큐브를 집어서 그릇에 넣는 것만 할 수 있어요.")
        g = GOAL_RE_KO.search(t) or GOAL_RE_EN.search(t)
        if g:
            name = g.group(1) if g.re is GOAL_RE_KO else g.group(3)
            return ParseResult(None, f"\"{name}\"(으)로는 옮길 수 없어요. 큐브는 그릇에만 넣을 수 있어요.")
        sp = [w for w in SPATIAL if (w in t if not w.isascii() else
                                     any(_whole_word(t, m.start(), m.end()) for m in re.finditer(re.escape(w), t)))]
        if sp:
            return ParseResult(None, f"위치(\"{sp[0].strip()}\")로 큐브를 고르는 건 아직 못 해요. 색만 말해 주면 "
                                     f"닿을 수 있는 큐브 중에서 골라요.")
        if others and not colors:
            return ParseResult(None, f"{others[0]} 큐브는 없어요. 가능한 색: {_palette_ko(self.palette)}")
        if others:
            return ParseResult(None, f"{others[0]} 큐브는 없어요. 가능한 색만 말해 주세요: {_palette_ko(self.palette)}")
        if not colors and not want_all:
            return ParseResult(None, f"어떤 색 큐브를 옮길지 모르겠어요. 가능한 색: {_palette_ko(self.palette)} "
                                     f"(또는 \"전부\")")
        return ParseResult(Task(colors=colors, goal="bowl", all=want_all, text=raw))


def _whole_word(t: str, a: int, b: int) -> bool:
    return (a == 0 or not t[a - 1].isalpha()) and (b == len(t) or not t[b].isalpha())


PARSERS = {"rule": RuleParser}


def make_parser(name: str, palette) -> CommandParser:
    if name not in PARSERS:
        raise ValueError(f"unknown parser {name!r}; available: {list(PARSERS)}")
    return PARSERS[name](palette)
