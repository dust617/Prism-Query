import json
import unittest
from unittest.mock import patch

from searchbrain import orchestrator
from searchbrain.evaluator import adjust_confidence
from searchbrain.evidence import blended_relevance
from searchbrain.models import Evidence, ProviderResult, SearchItem, SearchMode, SearchRequest, SubQuery
from searchbrain.orchestrator import _rank_evidence
from searchbrain.providers.ddg import DuckDuckGoProvider
from searchbrain.providers.exa import ExaProvider


class SearchQualityTests(unittest.TestCase):
    def run_fixture(self, request, plan, respond):
        with (patch.object(orchestrator, "_ensure_providers"),
              patch.object(orchestrator, "choose", side_effect=lambda q, used, *_: None if "fixture" in used else "fixture"),
              patch.object(orchestrator, "get", return_value=object()),
              patch.object(orchestrator, "search_with_retry", side_effect=lambda p, req: respond(req)) as run,
              patch.object(orchestrator, "plan", return_value=[SubQuery(q) for q in plan]),
              patch.object(orchestrator, "_fetch_missing_pages", return_value=([], False)),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record")):
            result = orchestrator.search(request)
        return result, [inv.args[1].query for inv in run.call_args_list]

    def test_explicit_mode_searches_short_query_that_auto_skips(self):
        def respond(req):
            return ProviderResult("fixture", req.query, items=[SearchItem("test", "https://example.com/")])
        req = SearchRequest("uv sync --locked", mode=SearchMode.ECONOMY, max_queries=1)
        result, calls = self.run_fixture(req, [req.query], respond)
        self.assertEqual(calls, [req.query])
        self.assertEqual(result.trace.trigger_model, "explicit_mode")

    def test_same_good_engine_can_cover_two_subjects(self):
        def respond(req):
            return ProviderResult("fixture", req.query, items=[SearchItem(req.query, f"https://example.com/{req.query}")])
        req = SearchRequest("比较 A 和 B 的架构", mode=SearchMode.QUALITY, max_queries=2)
        result, calls = self.run_fixture(req, ["a", "b"], respond)
        self.assertEqual(calls, ["a", "b"])
        self.assertEqual(result.trace.covered_subqueries, 2)
        self.assertEqual(len(result.sources), 2)
        self.assertFalse(result.cross_validated)

    def test_exact_requires_visible_evidence_and_drops_unverified_answer(self):
        def respond(req):
            return ProviderResult("fixture", req.query, answer="hypothetical", items=[
                SearchItem("Actual flag --locked", "https://example.com/good"),
                SearchItem("General documentation", "https://example.com/general")])
        req = SearchRequest("uv sync", mode=SearchMode.ECONOMY, max_queries=1, exact="--LOCKED")
        result, calls = self.run_fixture(req, [req.query], respond)
        self.assertEqual(calls, ["uv sync --LOCKED"])
        self.assertEqual(result.sources, ["https://example.com/good"])
        self.assertIsNone(result.answer)
        req.exact = "--nonexistent-fixture"
        result, _ = self.run_fixture(req, [req.query], respond)
        self.assertEqual(result.trace.stop_reason, "exact_not_found_in_preview")
        self.assertEqual(result.confidence, 0)

    def test_exa_mcp_supports_json_and_sse_and_ignores_error_text(self):
        body = {"result": {"content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]}}
        self.assertEqual(ExaProvider._mcp_text(json.dumps(body)), "first\nsecond")
        self.assertEqual(ExaProvider._mcp_text("event: message\ndata:" + json.dumps(body)), "first\nsecond")
        body["result"]["isError"] = True
        self.assertEqual(ExaProvider._mcp_text(json.dumps(body)), "")

    def test_thin_mirror_ranks_below_a_direct_page(self):
        thin = Evidence(
            url="https://www.python.org/downloads/windows/",
            title="Python Releases for Windows",
            snippet="This page displays a fallback because interactive content is unavailable",
            source_type="official_docs", authority=1.0, relevance=0.9)
        direct = Evidence(
            url="https://www.python.org/downloads/",
            title="Python 3.14 latest stable",
            snippet="The latest stable Python version number",
            source_type="web", authority=0.4, relevance=0.45)
        ordered = _rank_evidence("Python 最新稳定版本号", [thin, direct])
        self.assertEqual(ordered[0].url, direct.url)

    def test_current_version_query_demotes_previous_release_lists(self):
        old = Evidence(url="https://nodejs.org/en/about/previous-releases",
                       title="Node.js Releases", snippet="previous releases",
                       authority=1.0, relevance=0.9)
        current = Evidence(url="https://example.com/node-lts",
                           title="Node.js 26 Active LTS",
                           snippet="当前 LTS 版本",
                           authority=0.4, relevance=0.5)
        ordered = _rank_evidence("Node.js 当前 LTS 版本", [old, current])
        self.assertEqual(ordered[0].url, current.url)

    def test_locale_mirror_ranks_below_same_site_default_path(self):
        ja = Evidence(url="https://nodejs.org/ja/about/previous-releases",
                      title="Node.js Releases", snippet="previous releases",
                      authority=1.0, relevance=0.7)
        en = Evidence(url="https://nodejs.org/en/about/previous-releases",
                      title="Node.js Releases", snippet="previous releases",
                      authority=1.0, relevance=0.7)
        ordered = _rank_evidence("Node.js 当前 LTS 版本", [ja, en])
        self.assertEqual(ordered[0].url, en.url)

    def test_uncertain_answer_cannot_keep_near_perfect_confidence(self):
        self.assertLessEqual(adjust_confidence(0.99, "现有资料无法确定，资料之间存在明显矛盾", []), 0.45)
        self.assertLessEqual(adjust_confidence(0.97, "发表于 2026【摘要】Node.js 26.13.0", []), 0.55)
        self.assertEqual(adjust_confidence(0.8, "Python 3.14.2", []), 0.8)
        thin = [Evidence(url="https://example.com/a", title="x",
                         snippet="This page displays a fallback", authority=1)]
        self.assertLessEqual(adjust_confidence(0.99, "Python 3.14", thin), 0.55)

    def test_low_provider_score_does_not_hide_a_lexical_title_match(self):
        good = Evidence(url="https://a.example/good", title="Python 最新稳定版",
                        snippet="release", relevance=0.1, authority=0.3)
        bad = Evidence(url="https://b.example/bad", title="unrelated notes",
                       snippet="other", relevance=0.2, authority=0.3)
        ordered = _rank_evidence("Python 最新稳定版", [bad, good])
        self.assertEqual(ordered[0].url, good.url)
        self.assertGreater(blended_relevance("Python 最新稳定版", good),
                           blended_relevance("Python 最新稳定版", bad))

    def test_same_engine_keeps_both_subjects_when_results_are_capped(self):
        def respond(req):
            return ProviderResult("fixture", req.query, items=[
                SearchItem(req.query, f"https://example.com/{req.query}/{i}", snippet=req.query)
                for i in range(8)])
        req = SearchRequest("比较 A 和 B 的架构", mode=SearchMode.QUALITY,
                            max_queries=2, max_results=4)
        result, calls = self.run_fixture(req, ["subject-a", "subject-b"], respond)
        self.assertEqual(calls, ["subject-a", "subject-b"])
        urls = " ".join(result.sources)
        self.assertIn("subject-a", urls)
        self.assertIn("subject-b", urls)

    def test_official_release_replaces_a_forum_answer(self):
        fact = (
            "Python 最新稳定版是 3.15.2。",
            Evidence(url="https://www.python.org/downloads/", title="Python 3.15.2",
                     snippet="Python 最新稳定版是 3.15.2。", source_type="official_docs",
                     provider="official", relevance=1, authority=1),
        )

        def respond(req):
            return ProviderResult("fixture", req.query,
                                  answer="yd 发表于 论坛摘录 Python 3.14.3",
                                  items=[SearchItem("old", "https://bbs.example/1",
                                                    snippet="发表于 Python 3.14.3")])

        req = SearchRequest("Python 最新稳定版本号", mode=SearchMode.ECONOMY, max_queries=1)
        with patch.object(orchestrator, "lookup_official_release", return_value=fact):
            result, _ = self.run_fixture(req, [req.query], respond)
        self.assertIn("3.15.2", result.answer)
        self.assertNotIn("发表于", result.answer)
        self.assertEqual(result.sources[0], "https://www.python.org/downloads/")
        self.assertGreaterEqual(result.confidence, 0.9)
        self.assertEqual(result.trace.answer_source, "official_release")

    def test_forum_excerpt_ranks_below_a_direct_version_page(self):
        forum = Evidence(url="https://bbs.example/1", title="Node 讨论",
                         snippet="发表于 2026 【摘要】 Node.js 26.13.0",
                         authority=0.4, relevance=0.9)
        direct = Evidence(url="https://example.com/node", title="Node.js v26.13.1",
                          snippet="Active LTS", authority=0.4, relevance=0.5)
        ordered = _rank_evidence("Node.js 当前 LTS 版本", [forum, direct])
        self.assertEqual(ordered[0].url, direct.url)

    def test_ddg_challenge_is_not_reported_as_a_valid_empty_search(self):
        with patch("urllib.request.urlopen") as urlopen:
            reply = urlopen.return_value.__enter__.return_value
            reply.status = 202
            reply.read.return_value = b"<html>Challenge</html>"
            result = DuckDuckGoProvider().search(SearchRequest("fixture"))
        self.assertIn("challenge", result.raw_metadata["error"])


if __name__ == "__main__":
    unittest.main()
