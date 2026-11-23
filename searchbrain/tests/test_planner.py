"""Query Planner 单元测试 + orchestrator 拆分集成测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain import orchestrator
from searchbrain.models import (ProviderResult, SearchItem, SearchLevel,
                                SearchMode, SearchRequest, SubQuery)
from searchbrain.planner import plan
from searchbrain.providers import base


class PlanTests(unittest.TestCase):
    def test_split_multi_object_compare(self) -> None:
        subs = plan("比较 Tavily、Exa、Firecrawl 的优缺点", SearchLevel.S3)
        texts = [s.text for s in subs]
        self.assertEqual(texts, ["Tavily 优缺点", "Exa 优缺点",
                                 "Firecrawl 优缺点"])

    def test_split_vs(self) -> None:
        subs = plan("Electron vs Tauri 哪个更适合桌面应用", SearchLevel.S3)
        self.assertEqual([s.text for s in subs],
                          ["Electron 桌面应用", "Tauri 桌面应用"])

    def test_official_hint_stays_with_each_subject(self) -> None:
        subs = plan("比较 Tauri 和 Electron 的架构及应用体积，优先官方文档", SearchLevel.S3)
        self.assertEqual([s.text for s in subs], [
            "Tauri official documentation 架构及应用体积",
            "Electron official documentation 架构及应用体积",
        ])
        self.assertEqual([s.source_type for s in subs], ["official", "official"])

    def test_no_split_for_shallow_level(self) -> None:
        subs = plan("比较 Tavily、Exa、Firecrawl 的优缺点", SearchLevel.S1)
        self.assertEqual([s.text for s in subs],
                         ["比较 Tavily、Exa、Firecrawl 的优缺点"])

    def test_no_split_for_abstract_objects(self) -> None:
        # 抽象概念（模型知识足够）：规则拆不出；模型不可用时回退原 query
        from searchbrain import planner
        with mock.patch.object(planner.llm, "call", return_value=None):
            subs = plan("比较两种数据库的一致性模型", SearchLevel.S3)
        self.assertEqual([s.text for s in subs],
                         ["比较两种数据库的一致性模型"])

    def test_no_split_without_compare_signal(self) -> None:
        subs = plan("GLM API 支持什么参数", SearchLevel.S3)
        self.assertEqual([s.text for s in subs], ["GLM API 支持什么参数"])

    def test_model_split_for_complex_research(self) -> None:
        # 复杂调研（规则拆不出）→ 模型版拆分，带 source_type 偏好
        from searchbrain import planner
        fake_json = ('{"sub_queries": ['
                     '{"query": "AI Agent 主要玩家", "source_type": "web"}, '
                     '{"query": "AI Agent 竞争格局 2026", "source_type": "news"}]}')
        with mock.patch.object(planner.llm, "call", return_value=fake_json):
            subs = plan("分析 AI Agent 行业竞争格局", SearchLevel.S3)
        self.assertEqual([s.text for s in subs],
                         ["AI Agent 主要玩家", "AI Agent 竞争格局 2026"])
        self.assertEqual([s.source_type for s in subs], ["web", "news"])

    def test_model_split_fallback_when_model_fails(self) -> None:
        from searchbrain import planner
        with mock.patch.object(planner.llm, "call", return_value=None):
            subs = plan("分析 AI Agent 行业竞争格局", SearchLevel.S3)
        # 模型失败 → 回退原 query
        self.assertEqual([s.text for s in subs], ["分析 AI Agent 行业竞争格局"])

    def test_model_split_fallback_when_parse_invalid(self) -> None:
        from searchbrain import planner
        with mock.patch.object(planner.llm, "call", return_value="不是 JSON"):
            subs = plan("分析 AI Agent 行业竞争格局", SearchLevel.S3)
        self.assertEqual([s.text for s in subs], ["分析 AI Agent 行业竞争格局"])


class _Fake(base.SearchProvider):
    def __init__(self, name: str):
        self.name = name
        self.capabilities = {"search_web", "global", "cheap"}
        self.cost_level = "low"
        self.seen: list[str] = []

    def search(self, request: SearchRequest) -> ProviderResult:
        self.seen.append(request.query)
        return ProviderResult(
            provider=self.name, query=request.query,
            items=[SearchItem(title=request.query,
                              url=f"http://{self.name}.example/{len(self.seen)}",
                              snippet="body text")],
        )


class OrchestratorPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        base._PROVIDERS.clear()

    def tearDown(self) -> None:
        base._PROVIDERS.clear()
        orchestrator._loaded = False

    def test_complex_query_gets_split_and_searched(self) -> None:
        fakes = [_Fake("f1"), _Fake("f2"), _Fake("f3")]
        for f in fakes:
            base.register(f)
        orchestrator._loaded = True
        req = SearchRequest(query="比较 Tavily、Exa、Firecrawl 的优缺点",
                            mode=SearchMode.QUALITY)
        with mock.patch.object(orchestrator._cache, "get", return_value=None), \
                mock.patch.object(orchestrator._cache, "put"), \
                mock.patch.object(orchestrator._usage, "record"), \
                mock.patch.object(orchestrator, "detect_gap_with_model",
                                  return_value=None):
            resp = orchestrator.search(req)
        seen = [q for f in fakes for q in f.seen]
        # 三个对象都被拆出来单独搜
        for obj in ("Tavily", "Exa", "Firecrawl"):
            self.assertTrue(any(obj in q and "优缺点" in q for q in seen),
                            f"未搜到对象 {obj}: {seen}")
        self.assertTrue(resp.trace.searched)

    def test_simple_query_not_split(self) -> None:
        fake = _Fake("f1")
        base.register(fake)
        orchestrator._loaded = True
        req = SearchRequest(query="Python 最新稳定版", mode=SearchMode.ECONOMY)
        with mock.patch.object(orchestrator._cache, "get", return_value=None), \
                mock.patch.object(orchestrator._cache, "put"), \
                mock.patch.object(orchestrator._usage, "record"), \
                mock.patch.object(orchestrator, "detect_gap_with_model",
                                  return_value=None), \
                mock.patch.object(orchestrator, "lookup_official_release",
                                  return_value=None):
            orchestrator.search(req)
        # 不拆分：只搜原 query
        self.assertIn("Python 最新稳定版", fake.seen)

    def test_subquery_source_preference_lands_on_evidence(self) -> None:
        """子查询的 source_type 偏好应落到证据上并影响排序。"""
        class _PrefFake(base.SearchProvider):
            def __init__(self, name: str):
                self.name = name
                self.capabilities = {"search_web", "global", "cheap"}
                self.cost_level = "low"
                self.seen: list[str] = []

            def search(self, request: SearchRequest) -> ProviderResult:
                self.seen.append(request.query)
                # 按子查询返回不同类型来源（模拟官方 vs 社区）
                if request.query == "q1":
                    url = "https://openai.com/docs"   # official_docs
                else:
                    url = "https://github.com/x/y"    # community
                return ProviderResult(
                    provider=self.name, query=request.query,
                    items=[SearchItem(title=request.query, url=url,
                                      snippet="body")])

        fakes = [_PrefFake("f1"), _PrefFake("f2")]
        for f in fakes:
            base.register(f)
        orchestrator._loaded = True
        planned = [SubQuery(text="q1", source_type="official"),
                   SubQuery(text="q2", source_type="community")]
        # query 需触发搜索（need>=0.35）；plan 被 mock，实际搜索用 q1/q2
        req = SearchRequest(query="比较 A 和 B 的优缺点", mode=SearchMode.QUALITY)
        with mock.patch.object(orchestrator, "plan", return_value=planned), \
                mock.patch.object(orchestrator._cache, "get",
                                  return_value=None), \
                mock.patch.object(orchestrator._cache, "put"), \
                mock.patch.object(orchestrator._usage, "record"), \
                mock.patch.object(orchestrator, "detect_gap_with_model",
                                  return_value=None):
            resp = orchestrator.search(req)
        prefs = {e.url: e.source_pref for e in resp.results}
        self.assertEqual(prefs.get("https://openai.com/docs"), "official")
        self.assertEqual(prefs.get("https://github.com/x/y"), "community")

    def test_subquery_preference_influences_rank_order(self) -> None:
        """偏好类型来源应排在无偏好的同类来源前。"""
        from searchbrain.evidence import lexical_relevance
        # 同一 intent 下，带 official 偏好的官方证据 authority 更高 → 排序靠前
        ev_pref = _mk_evidence("https://openai.com/docs", "official_docs",
                               "official", 0.5)
        ev_plain = _mk_evidence("https://peer.example/x", "web", "", 0.5)
        # 直接构造排序：无相关性差异时，authority 高者优先
        from searchbrain.orchestrator import _rank_evidence
        ordered = _rank_evidence("q", [ev_pref, ev_plain])
        self.assertEqual(ordered[0].url, "https://openai.com/docs")


def _mk_evidence(url: str, stype: str, pref: str,
                 relevance: float):
    from searchbrain.models import Evidence
    ev = Evidence(url=url, title="t", snippet="s", source_type=stype,
                  source_pref=pref, relevance=relevance)
    from searchbrain.evidence import apply_source_policy
    apply_source_policy("q", [ev])
    return ev


if __name__ == "__main__":
    unittest.main()
