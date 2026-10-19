from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain.config import normalize_search_bias
from searchbrain.models import SearchLevel, SearchRequest, SearchResponse, SearchTrace
from searchbrain import router


class SearchBiasTests(unittest.TestCase):
    def test_default_bias_flips_current_point_three_boundary(self) -> None:
        bias = normalize_search_bias(None, 1.20)
        self.assertEqual(bias, 1.20)
        self.assertGreaterEqual(0.30 * bias, 0.35)

    def test_bias_is_finite_and_bounded(self) -> None:
        self.assertEqual(normalize_search_bias(float("nan"), 1.2), 1.2)
        self.assertEqual(normalize_search_bias(float("inf"), 1.2), 1.2)
        self.assertEqual(normalize_search_bias(-2.0, 1.2), 0.5)
        self.assertEqual(normalize_search_bias(99.0, 1.2), 3.0)
        self.assertTrue(math.isfinite(normalize_search_bias(None, 1.2)))

    def test_trace_serializes_effective_bias_and_scores(self) -> None:
        response = SearchResponse(
            query="fixture",
            trace=SearchTrace(
                searched=False,
                level=SearchLevel.S0.value,
                need_score=0.36,
                search_bias=1.2,
                depth_score=0.25,
            ),
        )
        trace = response.to_dict()["trace"]
        self.assertEqual(trace["need_score"], 0.36)
        self.assertEqual(trace["search_bias"], 1.2)
        self.assertEqual(trace["depth_score"], 0.25)
        self.assertEqual(response.compact_dict()["trace"]["search_bias"], 1.2)

    def test_official_pricing_prefers_sampled_high_quality_raw_search(self) -> None:
        original = router.available
        glm = SimpleNamespace(
            name="glm", capabilities={"search_web", "zh", "cheap"},
            cost_level="low",
        )
        volc = SimpleNamespace(
            name="deepseek_volc",
            capabilities={"search_web", "zh", "global", "cheap", "free"},
            cost_level="low",
        )
        exa = SimpleNamespace(
            name="exa", capabilities={"search_web", "global"},
            cost_level="medium",
        )
        router.available = lambda: [glm, volc, exa]
        try:
            selected = router.choose(
                "火山引擎联网内容插件官方价格和免费额度 2026", set(),
                SearchLevel.S2, SearchRequest(query="fixture"),
            )
        finally:
            router.available = original
        self.assertEqual(selected, "exa")

    def test_technical_query_prefers_exa_search_code_capability(self) -> None:
        original = router.available
        exa = SimpleNamespace(
            name="exa", capabilities={"search_web", "search_code", "global"},
            cost_level="medium",
        )
        generic = SimpleNamespace(
            name="generic", capabilities={"search_web", "global", "free"},
            cost_level="low",
        )
        router.available = lambda: [generic, exa]
        try:
            selected = router.choose(
                "某 GitHub 项目的 issues 和活跃度", set(), SearchLevel.S2,
                SearchRequest(query="fixture"),
            )
        finally:
            router.available = original
        self.assertEqual(selected, "exa")

    def test_free_provider_bonus_breaks_an_equal_fit_tie(self) -> None:
        original = router.available
        paid = SimpleNamespace(
            name="paid", capabilities={"search_web", "global"},
            cost_level="medium",
        )
        free = SimpleNamespace(
            name="free", capabilities={"search_web", "global", "free"},
            cost_level="medium",
        )
        router.available = lambda: [paid, free]
        try:
            selected = router.choose(
                "latest protocol update", set(), SearchLevel.S1,
                SearchRequest(query="latest protocol update"),
            )
        finally:
            router.available = original
        self.assertEqual(selected, "free")


class LatencyAndEvidenceTests(unittest.TestCase):
    """2026-10-19 全渠道审计后的路由修正：慢源限深、答案型源降权。"""

    def _providers(self):
        slow = SimpleNamespace(
            name="slow_src", capabilities={"search_web", "global", "free"},
            cost_level="low", latency_class="slow", evidence_mode="urls",
        )
        fast = SimpleNamespace(
            name="fast_src", capabilities={"search_web", "global"},
            cost_level="low", latency_class="fast", evidence_mode="urls",
        )
        return slow, fast

    def test_slow_provider_excluded_from_shallow_levels(self) -> None:
        original = router.available
        slow, fast = self._providers()
        # slow 有 free 加分也不应压过快源
        router.available = lambda: [slow, fast]
        try:
            selected = router.choose(
                "latest protocol update", set(), SearchLevel.S2,
                SearchRequest(query="latest protocol update"),
            )
        finally:
            router.available = original
        self.assertEqual(selected, "fast_src")

    def test_slow_provider_allowed_at_deep_level(self) -> None:
        original = router.available
        slow, _ = self._providers()
        router.available = lambda: [slow]
        try:
            selected = router.choose(
                "latest protocol update", set(), SearchLevel.S3,
                SearchRequest(query="latest protocol update"),
            )
        finally:
            router.available = original
        self.assertEqual(selected, "slow_src")

    def test_answer_only_provider_demoted_when_citations_required(self) -> None:
        original = router.available
        answer_only = SimpleNamespace(
            name="answer_only", capabilities={"search_web", "global", "free"},
            cost_level="low", latency_class="fast",
            evidence_mode="answer_only",
        )
        urls = SimpleNamespace(
            name="urls_src", capabilities={"search_web", "global"},
            cost_level="low", latency_class="fast", evidence_mode="urls",
        )
        router.available = lambda: [answer_only, urls]
        try:
            selected = router.choose(
                "latest protocol update", set(), SearchLevel.S2,
                SearchRequest(query="latest protocol update",
                              require_citations=True),
            )
        finally:
            router.available = original
        self.assertEqual(selected, "urls_src")


if __name__ == "__main__":
    unittest.main()
