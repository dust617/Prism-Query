"""VolcProvider 引用提取 + 多答案合并（遗留优化点）测试。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain.models import ProviderResult, SearchRequest
from searchbrain.orchestrator import _pick_answer, _text_overlap
from searchbrain.providers.doubao import VolcProvider


def _volc_response():
    """模拟火山方舟 responses 响应：过程 message + 最终 message（带 url_citation）。"""
    return {
        "output": [
            {"type": "web_search_call", "id": "1"},
            {"type": "message", "content": [
                {"type": "output_text", "text": "我来搜索一下。"}]},
            {"type": "message", "content": [
                {"type": "output_text", "text": "## 答案总结",
                 "annotations": [
                     {"type": "url_citation", "url": "https://docs.python.org/3/",
                      "title": "Python 官方文档"},
                     {"type": "url_citation", "url": "https://docs.python.org/3/",
                      "title": "重复 URL 应去重"},
                     {"type": "url_citation",
                      "url": "https://peps.python.org/pep-0008/",
                      "title": "PEP 8"}]}]},
        ],
        "usage": {"total_tokens": 1234},
    }


class VolcProviderCitationTests(unittest.TestCase):
    def test_extracts_url_citations_as_items(self) -> None:
        prov = VolcProvider(name="deepseek_volc", model_env="TEST_MODEL")
        prov._key = "k"
        prov._model = "m"
        resp_bytes = json.dumps(_volc_response()).encode()

        class _FakeResp:  # 支持 with 的响应包装（mock urlopen 返回它）
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return resp_bytes

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            result = prov.search(SearchRequest(query="Python 文档"))
        # 引用条目：重复 URL 只保留一个
        self.assertEqual([it.url for it in result.items],
                         ["https://docs.python.org/3/",
                          "https://peps.python.org/pep-0008/"])
        # 答案是最后一条 message 的文本，不含过程文本"我来搜索一下"
        self.assertIn("答案总结", result.answer)
        self.assertNotIn("我来搜索一下", result.answer)
        self.assertEqual(result.raw_metadata["tokens"], 1234)


class PickAnswerMergeTests(unittest.TestCase):
    def _r(self, answer):
        return ProviderResult(provider="p", query="q", answer=answer)

    def test_single_answer_returned(self) -> None:
        self.assertEqual(_pick_answer([self._r("只有这一个")]), "只有这一个")

    def test_multiple_distinct_answers_merged(self) -> None:
        # 真实形态：不同对象的答案模板相似但实体/细节不同（重叠率约 0.29）
        out = _pick_answer([self._r("Tavily 的优点是开箱即用，缺点是免费额度较少，适合 RAG 场景。"),
                            self._r("Exa 的优点是语义检索强，缺点是价格较高，适合找研究报告。")])
        self.assertIn("Tavily", out)
        self.assertIn("Exa", out)
        self.assertEqual(out.count("---"), 1)

    def test_near_duplicate_answers_deduplicated(self) -> None:
        # 几乎相同的答案（重叠率 >0.85）应去重，避免冗余
        a = "Python 3.14.7 于 2026-08-05 发布，是 3.14 系列维护版本。"
        b = "Python 3.14.7 于 2026-08-05 发布，属于 3.14 系列维护版本。"
        out = _pick_answer([self._r(a), self._r(b)])
        self.assertNotIn("---", out)  # 未重复拼接

    def test_overlap_rate(self) -> None:
        self.assertGreater(_text_overlap("同一段文字内容", "同一段文字内容"), 0.9)


if __name__ == "__main__":
    unittest.main()