import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from searchbrain import orchestrator
from searchbrain.depth import Budget
from searchbrain.models import ProviderResult, SearchItem, SearchLevel, SearchMode, SearchRequest
from searchbrain.providers.exa import ExaProvider
from searchbrain.providers.gnews import GoogleNewsProvider
from searchbrain.router import choose


class LimitsTests(unittest.TestCase):
    def test_explicit_limit_applies_before_escalation(self):
        budget = Budget(SearchLevel.S4, max_queries=1)
        budget.consume()
        self.assertFalse(budget.can_continue)
        self.assertFalse(budget.can_escalate())

    def test_cost_limit_cannot_be_overridden_by_escalation(self):
        budget = Budget(SearchLevel.S1, max_cost=0.01)
        budget.consume(cost=0.02)
        self.assertFalse(budget.can_escalate())

    def test_failed_provider_consumes_limit_but_can_fall_back_with_room(self):
        failed = ProviderResult("bad", "fixture", raw_metadata={"error": "timed out"})
        success = ProviderResult("ok", "fixture", items=[
            SearchItem("fixture", "https://example.com/", snippet="a" * 300)
        ])
        for limit, expected in ((1, ["bad"]), (2, ["bad", "ok"])):
            with (patch.object(orchestrator, "_ensure_providers"),
                  patch.object(orchestrator, "choose", side_effect=["bad", "ok"]),
                  patch.object(orchestrator, "get", side_effect=[object(), object()]),
                  patch.object(orchestrator, "search_with_retry", side_effect=[failed, success]) as run,
                  patch.object(orchestrator, "plan", return_value=[]),
                  patch.object(orchestrator._cache, "get", return_value=None),
                  patch.object(orchestrator._cache, "put"),
                  patch.object(orchestrator._usage, "record")):
                resp = orchestrator.search(SearchRequest("fixture protocol price", mode=SearchMode.ECONOMY,
                                                         max_queries=limit))
            self.assertEqual(run.call_count, limit)
            self.assertEqual(resp.trace.attempted_providers, expected)
            self.assertEqual(resp.trace.queries, limit - 1)
            if limit == 1:
                self.assertEqual(resp.trace.stop_reason, "budget_exhausted")
                self.assertEqual(resp.confidence, 0)

    def test_release_check_uses_web_and_news_still_available(self):
        with patch("searchbrain.router.available", return_value=[GoogleNewsProvider(), ExaProvider()]):
            stable = "Python 最新稳定版 Python.org downloads"
            self.assertEqual(choose(stable, set(), SearchLevel.S1, SearchRequest(stable)), "exa")
            self.assertIsNone(choose(stable, {"exa"}, SearchLevel.S1, SearchRequest(stable)))
            news = "最新行业新闻"
            self.assertEqual(choose(news, {"exa"}, SearchLevel.S1, SearchRequest(news)), "gnews")
            pt = "tendências do mercado brasileiro"
            self.assertEqual(choose(pt, {"exa"}, SearchLevel.S1, SearchRequest(pt)), "gnews")

    def test_keyless_isolates_inherited_keys_and_auth_files(self):
        env = {**os.environ, "SEARCHBRAIN_KEYLESS": "1", "EXA_API_KEY": "fixture-only",
               "OPENAI_CODEX_TOKEN": "fixture-only", "OPENAI_API_KEY": "fixture-only",
               "GITHUB_TOKEN": "fixture-only", "BRAVE_API_KEY": "fixture-only",
               "SERPER_API_KEY": "fixture-only", "BOCHA_API_KEY": "fixture-only",
               "XAI_API_KEY": "fixture-only", "SEARCHBRAIN_SEARXNG_URL": "http://127.0.0.1:8888"}
        # Any credential file read would fail before the assertions.
        source = """
from unittest.mock import patch
with patch('pathlib.Path.read_text', side_effect=AssertionError('unexpected credential read')):
    from searchbrain import config
    from searchbrain.providers import register, base
    register.load_providers()
    assert config.resolve_openai_auth() is None
    assert config.get_key('EXA_API_KEY') is None
    assert config.get_key('GITHUB_TOKEN') is None
    assert config.get_key('BRAVE_API_KEY') is None
    assert {p.name for p in base.available()} == {
        'exa', 'ddg', 'gnews', 'keenable', 'parallel',
        'hn', 'github', 'openalex', 'wikipedia',
    }
    assert all(p.billing == 'free' for p in base.available())
"""
        subprocess.run([sys.executable, "-c", source], env=env, check=True, timeout=10,
                       cwd=Path(__file__).resolve().parent.parent)
