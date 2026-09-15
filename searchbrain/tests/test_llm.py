"""统一小模型调用层测试：最便宜优先路由 + 失败兜底 + 未配置跳过。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain import llm


def _all_configured(name: str) -> str | None:
    return {
        "ARK_API_KEY": "k", "DEEPSEEK_API_KEY": "k",
        "DEEPSEEK_VOLC_MODEL": "volc-model",
        "DOUBAO_MODEL": "doubao-model",
        "DEEPSEEK_MODEL": "ds-model",
    }.get(name)


class LLMRoutingTests(unittest.TestCase):
    def test_cheapest_candidate_tried_first(self) -> None:
        calls: list[str] = []

        def fake_chat(url, key, model, system, prompt, max_tokens, temperature, timeout=None):
            calls.append(model)
            return "ok"

        with mock.patch.object(llm, "get_key", side_effect=_all_configured), \
                mock.patch.object(llm, "_chat", side_effect=fake_chat):
            r = llm.call("q")
        self.assertEqual(r, "ok")
        # 只调了第一个候选（deepseek_volc，免费优先）
        self.assertEqual(calls, ["volc-model"])

    def test_fallback_through_pool_on_failure(self) -> None:
        calls: list[str] = []

        def fake_chat(url, key, model, system, prompt, max_tokens, temperature, timeout=None):
            calls.append(model)
            return None if len(calls) < 3 else "ok"

        with mock.patch.object(llm, "get_key", side_effect=_all_configured), \
                mock.patch.object(llm, "_chat", side_effect=fake_chat):
            r = llm.call("q")
        self.assertEqual(r, "ok")
        self.assertEqual(calls, ["volc-model", "doubao-model", "ds-model"])

    def test_skips_unconfigured_candidates(self) -> None:
        calls: list[str] = []

        def fake_get_key(name):
            # 前两个候选的 key/model 未配置，只有 deepseek 可用
            if name == "DEEPSEEK_API_KEY":
                return "k"
            return None

        def fake_chat(url, key, model, system, prompt, max_tokens, temperature, timeout=None):
            calls.append(model)
            return "ok"

        with mock.patch.object(llm, "get_key", side_effect=fake_get_key), \
                mock.patch.object(llm, "_chat", side_effect=fake_chat):
            r = llm.call("q")
        self.assertEqual(r, "ok")
        self.assertEqual(calls, ["deepseek-chat"])

    def test_all_fail_returns_none(self) -> None:
        with mock.patch.object(llm, "get_key", side_effect=_all_configured), \
                mock.patch.object(llm, "_chat", return_value=None):
            self.assertIsNone(llm.call("q"))


if __name__ == "__main__":
    unittest.main()
