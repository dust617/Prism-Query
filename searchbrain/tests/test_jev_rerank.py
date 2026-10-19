# -*- coding: utf-8 -*-
"""Jev 证据重排单测：只测本地排序逻辑，不发真实网络请求。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain import jev, orchestrator
from searchbrain.models import Evidence, SearchLevel


def _ev(title: str, snippet: str, authority: float = 0.5,
        provider: str = "x") -> Evidence:
    return Evidence(url=f"https://example.com/{title}", title=title,
                    snippet=snippet, provider=provider, authority=authority,
                    relevance=0.0)


class JevRerankTests(unittest.TestCase):
    def setUp(self) -> None:
        jev._MEMO.clear()

    def _evs(self) -> list[Evidence]:
        return [
            _ev("a", "完全跑题的内容", 0.6),
            _ev("b", "正是用户要的答案", 0.2),
            _ev("c", "部分相关", 0.4),
        ]

    def test_deep_level_reorders_by_jev_score(self) -> None:
        evs = self._evs()
        # 让 b（权威度最低）拿到最高语义分
        with patch.object(jev, "available", return_value=True), \
                patch.object(jev, "score_many",
                             return_value={"e0": 0.0, "e1": 1.0, "e2": 0.3}):
            out = orchestrator._jev_rerank("问题", evs, SearchLevel.S3)
        self.assertIsNotNone(out)
        self.assertEqual(out[0].title, "b")

    def test_shallow_level_does_not_call_jev(self) -> None:
        with patch.object(jev, "available", return_value=True), \
                patch.object(jev, "score_many") as m:
            out = orchestrator._jev_rerank("问题", self._evs(), SearchLevel.S2)
        self.assertIsNone(out)
        m.assert_not_called()

    def test_too_few_evidences_skips(self) -> None:
        evs = self._evs()[:2]
        with patch.object(jev, "available", return_value=True), \
                patch.object(jev, "score_many") as m:
            self.assertIsNone(orchestrator._jev_rerank("q", evs, SearchLevel.S3))
        m.assert_not_called()

    def test_failure_returns_none(self) -> None:
        with patch.object(jev, "available", return_value=True), \
                patch.object(jev, "score_many", side_effect=RuntimeError("x")):
            self.assertIsNone(
                orchestrator._jev_rerank("q", self._evs(), SearchLevel.S3))

    def test_env_switch_disables(self) -> None:
        with patch.dict("os.environ", {"SEARCHBRAIN_JEV_RERANK": "0"}), \
                patch.object(jev, "available", return_value=True), \
                patch.object(jev, "score_many") as m:
            self.assertIsNone(
                orchestrator._jev_rerank("q", self._evs(), SearchLevel.S3))
        m.assert_not_called()

    def test_blend_keeps_authority_matters(self) -> None:
        """语义分相同（都拿不到）时，不能把权威度差异抹掉。"""
        evs = [_ev("hi", "x", 0.9), _ev("lo", "x", 0.1), _ev("mid", "x", 0.5)]
        with patch.object(jev, "available", return_value=True), \
                patch.object(jev, "score_many", return_value={}):
            out = orchestrator._jev_rerank("q", evs, SearchLevel.S3)
        self.assertIsNone(out, "空分数应视为失败并保持原排序")


class ScoreManyTests(unittest.TestCase):
    def setUp(self) -> None:
        jev._MEMO.clear()

    def test_maps_multiple_questions_in_one_request(self) -> None:
        answers = {
            "e0": {"type": "score", "score": 0.0},
            "e1": {"type": "score", "score": 3.0},
        }
        spec = {"e0": ("i", ["a", "b", "c", "d"]),
                "e1": ("i", ["a", "b", "c", "d"])}
        with patch.object(jev, "get_key", return_value="k"), \
                patch.object(jev, "decide", return_value=answers) as m:
            got = jev.score_many("state", spec)
        self.assertEqual(m.call_count, 1, "多条证据只应发一次请求")
        self.assertEqual(got["e0"], 0.0)
        self.assertEqual(got["e1"], 1.0)

    def test_returns_none_when_no_answers(self) -> None:
        with patch.object(jev, "get_key", return_value="k"), \
                patch.object(jev, "decide", return_value=None):
            self.assertIsNone(jev.score_many("s", {"e0": ("i", ["a", "b"])}))


if __name__ == "__main__":
    unittest.main()
