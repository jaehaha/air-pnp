"""Parser unit tests (no sim):  .venv/bin/python -m unittest framework.tests.test_parser -v"""
import unittest

from framework.parser import RuleParser, make_parser

PALETTE = ["red", "orange", "yellow", "green", "blue", "purple"]


class TestRuleParser(unittest.TestCase):
    def setUp(self):
        self.p = RuleParser(PALETTE)

    def ok(self, text, colors, all_=False):
        r = self.p.parse(text)
        self.assertTrue(r.ok, f"{text!r} -> error {r.error!r}")
        self.assertEqual(r.task.colors, colors, text)
        self.assertEqual(r.task.all, all_, text)
        self.assertEqual(r.task.goal, "bowl")

    def err(self, text, contains=""):
        r = self.p.parse(text)
        self.assertFalse(r.ok, f"{text!r} should be refused, got {r.task}")
        self.assertTrue(r.error and contains in r.error, f"{text!r}: {r.error!r}")
        self.assertTrue(any("가" <= ch <= "힣" for ch in r.error), "message must be Korean")

    def test_single_word(self):                       # framework.play: one color word is a full command
        for words, c in [(["빨강", "빨간", "빨간색", "red", "RED", "레드"], "red"), (["주황", "주황색", "orange"], "orange"),
                         (["노랑", "노란", "노란색", "yellow"], "yellow"), (["초록", "초록색", "녹색", "green"], "green"),
                         (["파랑", "파란", "파란색", "blue"], "blue"), (["보라", "보라색", "purple"], "purple")]:
            for w in words:
                self.ok(w, [c])
        self.ok("전부", [], True)
        self.ok("all", [], True)

    def test_korean_single(self):
        self.ok("빨간 큐브 그릇에 넣어", ["red"])
        self.ok("파란거 집어서 넣어줘", ["blue"])
        self.ok("노란색 큐브 옮겨", ["yellow"])
        self.ok("초록 큐브를 그릇에 넣어 줘", ["green"])
        self.ok("녹색", ["green"])
        self.ok("주황색 집어", ["orange"])
        self.ok("보라색 큐브 넣어주세요", ["purple"])
        self.ok("빨강", ["red"])
        self.ok("붉은 큐브", ["red"])
        self.ok("오렌지 큐브 그릇에", ["orange"])

    def test_english_single(self):
        self.ok("pick the red cube", ["red"])
        self.ok("red", ["red"])
        self.ok("Put the BLUE cube in the bowl", ["blue"])
        self.ok("move the violet one into the bowl", ["purple"])
        self.ok("green please", ["green"])

    def test_multi_and_order(self):
        self.ok("빨간 거랑 파란 거 넣어", ["red", "blue"])
        self.ok("파란 큐브 다음에 빨간 큐브", ["blue", "red"])
        self.ok("red and yellow", ["red", "yellow"])
        self.ok("빨간색 빨강 red", ["red"])                   # duplicates collapse

    def test_all(self):
        self.ok("전부 그릇에 넣어", [], True)
        self.ok("모두 넣어줘", [], True)
        self.ok("다 넣어", [], True)
        self.ok("put all cubes in the bowl", [], True)
        self.ok("everything", [], True)
        self.ok("빨간 거 전부", ["red"], True)
        self.ok("all the blue cubes", ["blue"], True)

    def test_not_all(self):
        self.ok("빨간 큐브 넣었다", ["red"])                   # verb ending "-다" is not "다" (all)
        self.ok("reddish? no: red", ["red"])

    def test_unknown_or_ambiguous(self):
        self.err("", "비어")
        self.err("   ", "비어")
        self.err("큐브 넣어", "어떤 색")
        self.err("hello", "어떤 색")
        self.err("안녕", "어떤 색")
        self.err("분홍색 큐브 넣어", "분홍색 큐브는 없어요")
        self.err("pink cube", "pink 큐브는 없어요")
        self.err("빨간 거랑 검은 거", "검은색")
        self.err("redo", "어떤 색")                            # English words match whole words only

    def test_other_goal_and_action(self):
        self.err("빨간 큐브 상자에 넣어", "그릇에만")
        self.err("put the red cube on the table", "그릇에만")
        self.err("빨간 큐브 그릇에서 꺼내", "그릇에 넣는 것만")
        self.err("stack the red cube", "그릇에 넣는 것만")
        self.err("빨간 거 말고 다 넣어", "제외")
        self.err("빨간 큐브 넣지 마", "부정")
        self.err("don't move the red cube", "부정")
        self.err("왼쪽 빨간 큐브", "위치")
        self.err("the nearest blue cube", "위치")

    def test_source_table_is_fine(self):
        self.ok("pick the red cube from the table", ["red"])

    def test_describe_and_factory(self):
        t = make_parser("rule", PALETTE).parse("빨간 거 전부").task
        self.assertEqual(t.describe(), "빨간 큐브 전부 → 그릇")
        with self.assertRaises(ValueError):
            make_parser("llm", PALETTE)


if __name__ == "__main__":
    unittest.main()
