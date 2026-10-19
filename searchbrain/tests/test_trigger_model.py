"""Trigger 灰区模型仲裁（trigger_model）单元测试：mock 小模型，不发真实请求。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain import trigger_model
from searchbrain.trigger_model import arbitrate


class ArbitrateTests(unittest.TestCase):
    """这些用例测的是 **chat 模型回退路径**。

    arbitrate() 现在优先用 Jev（见 test_jev.py）；这里显式把 Jev 关掉，
    确保用例只校验 LLM 解析逻辑，也不会因为本机有 OpenRouter key 而访问网络。
    """

    def setUp(self) -> None:
        trigger_model._MEMO.clear()
        patcher = patch.object(trigger_model.jev, "available", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_verdict_true(self) -> None:
        with patch.object(trigger_model.llm, "call",
                          return_value='{"search": true, "reason": "工具生态变化快"}'):
            self.assertTrue(arbitrate("pnpm 和 npm 有什么区别"))

    def test_verdict_false(self) -> None:
        with patch.object(trigger_model.llm, "call",
                          return_value='{"search": false, "reason": "稳定知识"}'):
            self.assertFalse(arbitrate("TCP 和 UDP 有什么区别"))

    def test_tolerates_code_fence_and_noise(self) -> None:
        with patch.object(trigger_model.llm, "call",
                          return_value='好的。```json\n{"search": true, "reason": "r"}\n```'):
            self.assertTrue(arbitrate("某开源项目最近有维护吗"))

    def test_unparseable_returns_none(self) -> None:
        with patch.object(trigger_model.llm, "call", return_value="我不知道"):
            self.assertIsNone(arbitrate("随便聊聊"))

    def test_model_unavailable_returns_none(self) -> None:
        with patch.object(trigger_model.llm, "call", return_value=None):
            self.assertIsNone(arbitrate("pnpm 和 npm 有什么区别"))

    def test_memo_avoids_second_call(self) -> None:
        with patch.object(trigger_model.llm, "call",
                          return_value='{"search": true}') as fake:
            self.assertTrue(arbitrate("pnpm 和 npm 有什么区别"))
            self.assertTrue(arbitrate("pnpm 和 npm 有什么区别 "))
            self.assertEqual(fake.call_count, 1)

    def test_empty_query(self) -> None:
        self.assertIsNone(arbitrate(""))
        self.assertIsNone(arbitrate("   "))


if __name__ == "__main__":
    unittest.main()
