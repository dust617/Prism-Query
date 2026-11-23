# -*- coding: utf-8 -*-
"""Jev 决策层单测：只测本地封装逻辑，不发真实网络请求。"""
from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain import jev


class _FakeResp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class JevWrapTests(unittest.TestCase):
    def setUp(self) -> None:
        jev._MEMO.clear()

    def test_noul_returns_probability(self):
        payload = {"answers": {"q": {"type": "noul", "noul": 0.87}}}
        with patch("searchbrain.jev.get_key", return_value="k"), \
                patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
            self.assertAlmostEqual(jev.noul("state", "q?"), 0.87)

    def test_noul_memoizes(self):
        payload = {"answers": {"q": {"type": "noul", "noul": 0.4}}}
        with patch("searchbrain.jev.get_key", return_value="k"), \
                patch("urllib.request.urlopen",
                      return_value=_FakeResp(payload)) as m:
            jev.noul("s", "i")
            jev.noul("s", "i")
        self.assertEqual(m.call_count, 1)

    def test_noul_failure_returns_none(self):
        with patch("searchbrain.jev.get_key", return_value="k"), \
                patch("urllib.request.urlopen", side_effect=OSError("boom")):
            self.assertIsNone(jev.noul("s", "i"))

    def test_disabled_by_env(self):
        with patch.dict("os.environ", {"SEARCHBRAIN_JEV": "0"}), \
                patch("searchbrain.jev.get_key", return_value="k"):
            self.assertFalse(jev.available())
            self.assertIsNone(jev.noul("s", "i"))

    def test_no_key_means_unavailable(self):
        with patch("searchbrain.jev.get_key", return_value=None):
            self.assertFalse(jev.available())

    def test_choice_picks_known_option(self):
        payload = {"answers": {"q": {"type": "choice", "choice": "official",
                                     "probabilities": {"official": 0.9},
                                     "confidence": 0.9}}}
        with patch("searchbrain.jev.get_key", return_value="k"), \
                patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
            got = jev.choice("s", "i", {"official": "x", "news": "y"})
        self.assertEqual(got[0], "official")
        self.assertAlmostEqual(got[2], 0.9)

    def test_choice_rejects_unknown_option(self):
        payload = {"answers": {"q": {"type": "choice", "choice": "bogus"}}}
        with patch("searchbrain.jev.get_key", return_value="k"), \
                patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
            self.assertIsNone(jev.choice("s", "i", {"official": "x"}))

    def test_score_normalizes_to_unit_range(self):
        payload = {"answers": {"q": {"type": "score", "score": 1.5,
                                     "probabilities": {"0": 0.1}}}}
        with patch("searchbrain.jev.get_key", return_value="k"), \
                patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
            got = jev.score("s", "i", ["a", "b", "c"])
        self.assertAlmostEqual(got[0], 0.75)


class TriggerArbitrateFallsBackTests(unittest.TestCase):
    def setUp(self) -> None:
        from searchbrain import trigger_model
        trigger_model._MEMO.clear()

    def test_uses_jev_when_available(self):
        from searchbrain import trigger_model
        with patch.object(trigger_model.jev, "available", return_value=True), \
                patch.object(trigger_model.jev, "noul", return_value=0.9):
            self.assertTrue(trigger_model.arbitrate("某渠道怎么样"))
        with patch.object(trigger_model.jev, "available", return_value=True), \
                patch.object(trigger_model.jev, "noul", return_value=0.1):
            self.assertFalse(trigger_model.arbitrate("TCP 与 UDP 的区别"))

    def test_falls_back_to_llm_when_jev_missing(self):
        from searchbrain import trigger_model
        with patch.object(trigger_model.jev, "noul", return_value=None), \
                patch.object(trigger_model.llm, "call",
                             return_value='{"search": true, "reason": "x"}'):
            self.assertTrue(trigger_model.arbitrate("全新问题"))


if __name__ == "__main__":
    unittest.main()
