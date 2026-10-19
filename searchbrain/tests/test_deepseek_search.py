# -*- coding: utf-8 -*-
"""DeepSeek Search provider 单测：只测本地映射逻辑，不发真实网络请求。"""
from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain.models import SearchRequest
from searchbrain.providers.deepseek_search import (
    DeepSeekSearchProvider,
    build_query,
    fetch_markdown,
)

_FIXTURE = {
    "results": [
        {"rerank_score": 2.4, "title": "T1", "url": "https://a.example/x",
         "snippet": "short", "summary": "LONG SUMMARY",
         "content": "", "site_name": "Ex", "date": "2026-10-01T00:00:00+00:00",
         "authority": 3},
        {"rerank_score": 0.5, "title": "T2", "url": "https://b.example/y",
         "snippet": "s2", "summary": "other", "content": "",
         "site_name": "Ex2", "date": None, "authority": 1},
    ]
}


class _FakeResp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class QueryBuildTests(unittest.TestCase):
    def test_domains_become_site_syntax(self):
        q = build_query(SearchRequest(
            query="DeepSeek 模型",
            domains=["github.com", "huggingface.co"]))
        self.assertIn("site:github.com", q)
        self.assertIn("OR site:huggingface.co", q)

    def test_exclude_and_freshness(self):
        q = build_query(SearchRequest(
            query="DeepSeek", exclude_domains=["example.com"],
            freshness_days=30))
        self.assertIn("-site:example.com", q)
        self.assertRegex(q, r"after:\d{4}-\d{2}-\d{2}")

    def test_plain_query_untouched(self):
        self.assertEqual(build_query(SearchRequest(query="abc")), "abc")


class MappingTests(unittest.TestCase):
    def _provider(self) -> DeepSeekSearchProvider:
        with patch(
                "searchbrain.providers.deepseek_search.get_key",
                return_value="dummy"):
            return DeepSeekSearchProvider()

    def test_success_maps_items_and_answer(self):
        p = self._provider()
        with patch("urllib.request.urlopen",
                   return_value=_FakeResp(_FIXTURE)):
            r = p.search(SearchRequest(query="q", max_results=5))
        self.assertEqual(len(r.items), 2)
        self.assertEqual(r.items[0].url, "https://a.example/x")
        # rerank 2.4/3 = 0.8
        self.assertAlmostEqual(r.items[0].score, 0.8)
        self.assertEqual(r.items[0].published_at,
                         "2026-10-01T00:00:00+00:00")
        # 首条优质结果的 summary 成为 answer
        self.assertEqual(r.answer, "LONG SUMMARY")
        self.assertGreater(r.estimated_cost, 0)
        self.assertNotIn("summaries", {})  # raw_metadata 键存在性由下式验证
        self.assertIn("https://a.example/x", r.raw_metadata["summaries"])

    def test_empty_results_free_and_not_failure(self):
        from searchbrain.providers.base import is_failure
        p = self._provider()
        with patch("urllib.request.urlopen",
                   return_value=_FakeResp({"results": []})):
            r = p.search(SearchRequest(query="q"))
        self.assertEqual(r.items, [])
        self.assertEqual(r.estimated_cost, 0.0)
        self.assertFalse(is_failure(r))

    def test_http_error_mapped(self):
        p = self._provider()
        err = urllib.error.HTTPError(
            "https://x", 429, "Too Many Requests", {}, io.BytesIO(b"{}"))
        with patch("urllib.request.urlopen", side_effect=err):
            r = p.search(SearchRequest(query="q"))
        self.assertIn("429", r.raw_metadata.get("error", ""))

    def test_fetch_short_content_rejected(self):
        with patch("urllib.request.urlopen",
                   return_value=_FakeResp({"title": "T", "content": "太短"})):
            title, body = fetch_markdown("https://a.example/x")
        self.assertEqual((title, body), ("", ""))


if __name__ == "__main__":
    unittest.main()
