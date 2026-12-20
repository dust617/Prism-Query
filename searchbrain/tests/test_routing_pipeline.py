"""离线覆盖免密钥优先、失败补位、结果质量及时间预算。"""
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from searchbrain import orchestrator, router, timing
from searchbrain.depth import Budget
from searchbrain.evidence import dedupe, evidence_sources, filter_items
from searchbrain.gap_model import _parse_gaps
from searchbrain.models import (Evidence, ProviderResult, SearchItem, SearchLevel,
                                SearchMode, SearchRequest, SubQuery)
from searchbrain.official_release import lookup_official_release
from searchbrain.planner import _parse_subqueries
from searchbrain.providers import base
from searchbrain.providers.ddg import DuckDuckGoProvider
from searchbrain.providers.exa import ExaProvider
from searchbrain.providers.fetch_local import _CheckRedirect
from searchbrain.providers.gnews import GoogleNewsProvider
from searchbrain.providers.keyless_web import KeenableProvider, ParallelProvider
from searchbrain.providers.openai import OpenAIProvider
from searchbrain.trigger import compute_need_score


class RoutingTests(unittest.TestCase):
    def setUp(self):
        paid = SimpleNamespace(name="deepseek_search", latency_class="fast", cost_level="low",
                               billing="per_search", capabilities={"global", "zh", "search_web",
                                                                   "answer_with_citations"})
        with patch("searchbrain.providers.exa.get_key", return_value="fixture"):
            self.providers = [paid, ExaProvider(), DuckDuckGoProvider(), GoogleNewsProvider(),
                              ParallelProvider(), KeenableProvider(), ExaProvider(public_only=True)]
        for p in (patch.object(router, "available", return_value=self.providers),
                  patch.object(base, "_BREAKER", {})):
            p.start()
            self.addCleanup(p.stop)

    def test_public_sources_cover_specialist_queries_before_paid_and_slow(self):
        for query, expected in (("普通网页检索", "keenable"), ("使用反馈", "keenable"),
                                ("Keenable API pricing", "exa_mcp"), ("GitHub repo", "exa_mcp"),
                                ("notícias do Brasil", "gnews")):
            with self.subTest(query=query):
                order = [row[0] for row in router.rank_candidates(
                    query, set(), SearchLevel.S2, SearchRequest(query))]
                self.assertEqual(order[0], expected)
                self.assertLess(order.index("parallel"), order.index("deepseek_search"))
                self.assertLess(order.index("parallel"), order.index("exa"))
                self.assertEqual(order[-1], "ddg")
                if expected != "gnews":
                    self.assertNotIn("gnews", order)

    def test_explicit_hint_does_not_override_circuit_breaker(self):
        q = "API pricing"
        req = SearchRequest(q, provider_hint="parallel")
        self.assertEqual(router.choose(q, set(), SearchLevel.S1, req), "parallel")
        base._record_failure("parallel", "429", open_now=True)
        self.assertEqual(router.choose(q, set(), SearchLevel.S1, req), "exa_mcp")

    def test_openai_key_is_not_a_subscription(self):
        with patch("searchbrain.providers.openai.resolve_openai_auth", return_value=("fixture", "key")):
            p = OpenAIProvider()
        self.assertEqual(p.billing, "per_search")
        self.assertNotIn("free", p.capabilities)

    def test_wrong_language_or_template_is_not_forced_on_release_schedule(self):
        self.assertIsNone(lookup_official_release("Node.js LTS release schedule",
                                                 fetch=lambda _: self.fail("unexpected lookup")))
        for q in ("深圳地铁官方网站", "Keenable Rate Limits", "杭州博物馆开放时间"):
            self.assertGreaterEqual(compute_need_score(q)[0], 0.35)

    def test_budget_can_expand_without_overriding_explicit_limits(self):
        for level, initial, maximum in ((SearchLevel.S2, 2, 4), (SearchLevel.S3, 4, 8),
                                        (SearchLevel.S4, 8, 12)):
            b = Budget(level)
            for _ in range(initial):
                self.assertTrue(b.can_continue)
                b.consume()
            self.assertFalse(b.can_continue)
            self.assertTrue(b.can_escalate())
            b.escalate()
            for _ in range(maximum - initial):
                self.assertTrue(b.can_continue)
                b.consume()
            self.assertFalse(b.can_escalate())

    def test_nested_deadlines_only_tighten_and_restore(self):
        with timing.until(time.monotonic() + 2):
            with timing.until(time.monotonic() + 40):
                self.assertLessEqual(timing.timeout(30), 2)
            with timing.until(time.monotonic() - 1):
                with self.assertRaises(TimeoutError):
                    timing.timeout(30)
        self.assertEqual(timing.timeout(30), 30)

    def test_blocked_redirect_is_not_followed(self):
        with patch("searchbrain.providers.fetch_local._ssrf_blocked", return_value="blocked") as check:
            self.assertIsNone(_CheckRedirect().redirect_request(
                None, None, 302, "", {}, "https://blocked.example/"))
            check.assert_called_once_with("https://blocked.example/")

    def test_filter_checks_host_boundary_and_dates(self):
        req = SearchRequest("fixture", domains=["example.org"], exclude_domains=["ads.example.org"],
                            freshness_days=7)
        from datetime import datetime, timezone
        today = datetime.now(timezone.utc).date().isoformat()
        items = [SearchItem("page", "https://" + host, published_at=today)
                 for host in ("docs.example.org", "badexample.org", "ads.example.org", "example.org.net")]
        items.extend([SearchItem("undated", "https://example.org/"),
                      SearchItem("old", "https://example.org/old", published_at="2000-01-01")])
        self.assertEqual(filter_items(items, req), items[:1])

    def test_fair_dedupe_and_independent_providers(self):
        rows = [Evidence(url=f"https://a.org/{i}", provider="exa") for i in range(9)]
        rows.append(Evidence(url="https://b.org/", provider="exa_mcp"))
        kept = dedupe(rows, 7)
        self.assertEqual(len(kept), 7)
        self.assertEqual(kept[1].url, "https://b.org/")
        self.assertEqual(evidence_sources(kept), {"exa"})

    def test_malformed_model_payloads(self):
        self.assertIsNone(_parse_subqueries('{"sub_queries":[{"query":9},{"query":"x"}]}', "q"))
        self.assertIsNone(_parse_subqueries('{"sub_queries":[{"query":"X"},{"query":" x "}]}', "q"))
        self.assertEqual(_parse_gaps('{"missing_information":[null,{"importance":"oops"}]}'), [])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(orchestrator, "_ensure_providers"),
                  patch.object(orchestrator, "_jev_rerank", return_value=None),
                  patch.object(orchestrator, "_fetch_missing_pages", side_effect=AssertionError("fetch")),
                  patch.object(orchestrator, "detect_gap_with_model", side_effect=AssertionError("gap")),
                  patch.object(orchestrator._cache, "get", return_value=None),
                  patch.object(orchestrator._cache, "put"), patch.object(orchestrator._usage, "record"),
                  patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"})):
            p.start()
            self.addCleanup(p.stop)

    def run_search(self, req, replies, plan=None):
        with (patch.object(orchestrator, "get", return_value=object()),
              patch.object(orchestrator, "plan", return_value=plan or [SubQuery(req.query)]),
              patch.object(orchestrator, "choose", side_effect=[r.provider for r in replies]),
              patch.object(orchestrator, "search_with_retry", side_effect=replies) as run):
            resp = orchestrator.search(req)
        return resp, [call.args[1] for call in run.call_args_list]

    def test_cross_check_precedes_fetch_and_gap_model(self):
        req = SearchRequest("example", mode=SearchMode.QUALITY, max_queries=3)
        a = ProviderResult("keenable", "example", items=[SearchItem("a", "https://a.org")])
        b = ProviderResult("parallel", "example", items=[SearchItem("b", "https://b.org")])
        result, calls = self.run_search(req, [a, b])
        self.assertEqual(len(calls), 2)
        self.assertTrue(result.cross_validated)
        self.assertEqual(result.trace.stop_reason, "sufficient_information")

    def test_duplicate_page_does_not_verify_itself(self):
        req = SearchRequest("example", mode=SearchMode.QUALITY, max_queries=2)
        replies = [ProviderResult(p, "example", items=[SearchItem("a", "https://a.org")])
                   for p in ("keenable", "parallel")]
        result, _ = self.run_search(req, replies)
        self.assertFalse(result.cross_validated)
        self.assertEqual(result.trace.stop_reason, "budget_exhausted")

    def test_exact_misses_do_not_drain_deep_budget(self):
        req = SearchRequest("docs", mode=SearchMode.DEEP, exact="--flag")
        replies = [ProviderResult(p, "docs", items=[SearchItem("unrelated", "https://a.org")])
                   for p in ("exa_mcp", "parallel", "keenable")]
        result, calls = self.run_search(req, replies)
        self.assertEqual(len(calls), 3)
        self.assertEqual(result.trace.stop_reason, "exact_not_found_in_preview")

    def test_no_uncited_answer_when_citations_required(self):
        req = SearchRequest("docs", mode=SearchMode.ECONOMY, max_queries=2)
        empty = ProviderResult("first", "docs", answer="unverified")
        good = ProviderResult("second", "docs", items=[SearchItem("doc", "https://docs.example")])
        result, calls = self.run_search(req, [empty, good])
        self.assertEqual(len(calls), 2)
        self.assertIsNone(result.answer)
        self.assertEqual(result.sources, ["https://docs.example"])

    def test_failure_reserves_a_slot_for_each_subject(self):
        req = SearchRequest("compare a and b", mode=SearchMode.QUALITY, max_queries=2)
        fail = ProviderResult("keenable", "a", raw_metadata={"error": "timeout"})
        good = ProviderResult("parallel", "b", items=[SearchItem("b", "https://b.org")])
        result, calls = self.run_search(req, [fail, good], [SubQuery("a"), SubQuery("b")])
        self.assertEqual([r.query for r in calls], ["a", "b"])
        self.assertEqual(result.trace.covered_subqueries, 1)

    def test_filters_propagate_without_cache_or_out_of_scope_answer(self):
        req = SearchRequest("docs", domains=["example.org"], mode=SearchMode.ECONOMY, max_queries=1)
        reply = ProviderResult("keenable", "docs", answer="unchecked", items=[
            SearchItem("a", "https://example.org"), SearchItem("b", "https://other.org")])
        result, calls = self.run_search(req, [reply])
        self.assertEqual(calls[0].domains, req.domains)
        self.assertEqual(result.sources, ["https://example.org"])
        self.assertIsNone(result.answer)
        orchestrator._cache.get.assert_not_called()
        orchestrator._cache.put.assert_not_called()

    def test_economy_skips_model_even_with_many_hits(self):
        req = SearchRequest("gardens", mode=SearchMode.ECONOMY)
        reply = ProviderResult("keenable", "gardens", items=[
            SearchItem("garden", f"https://example.org/{i}") for i in range(6)])
        os.environ.pop("SEARCHBRAIN_SYNTH")
        with patch.object(orchestrator, "_synthesize_answer") as synth:
            result, _ = self.run_search(req, [reply])
        synth.assert_not_called()
        self.assertEqual(len(result.sources), 6)

    def test_zero_budget_never_starts_planning_or_search(self):
        with patch.object(orchestrator, "_trigger_arbitrate") as arb:
            result, calls = self.run_search(SearchRequest("fixture", max_queries=0), [])
        arb.assert_not_called()
        self.assertFalse(calls)
        self.assertFalse(result.trace.searched)
