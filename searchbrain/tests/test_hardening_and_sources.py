"""回归测试：核心缺陷修复、Astra 兜底审查项、安全加固、并行计划、置信度校准及新搜索源自动切源。"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from email.message import Message
from http.client import HTTPConnection, IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from searchbrain import cache, config, evaluator, llm, orchestrator, planner, router, timing
from searchbrain.evidence import detect_locale_lang, filter_items, presentation_factor
from searchbrain.http_server import create_server
from searchbrain.models import (Evidence, ProviderResult, SearchItem, SearchLevel,
                                SearchMode, SearchRequest, SubQuery)
from searchbrain.official_release import eol_fact, lookup_official_release, node_fact, python_fact
from searchbrain.providers import base
from searchbrain.providers.exa import ExaProvider
from searchbrain.providers.fetch_local import _ssrf_blocked
from searchbrain.providers.gnews import _iso_pubdate
from searchbrain.providers.keyless_specialists import (
    GitHubSearchProvider, HackerNewsProvider, OpenAlexProvider, WikipediaProvider)
from searchbrain.providers.keyless_web import KeenableProvider, ParallelProvider
from searchbrain.providers.optional_web import (
    BochaProvider, BraveSearchProvider, SearXNGProvider, SerperProvider, XAIProvider)
from searchbrain.providers.perplexity import PerplexityProvider


def _json_resp(payload: dict) -> io.BytesIO:
    buf = io.BytesIO(json.dumps(payload).encode("utf-8"))
    buf.headers = Message()
    buf.headers["Content-Type"] = "application/json"
    return buf


def _fake_jwt(payload_obj) -> str:
    head = base64.urlsafe_b64encode(b'{"alg":"none"}').decode().rstrip("=")
    body = base64.urlsafe_b64encode(json.dumps(payload_obj).encode()).decode().rstrip("=")
    return f"{head}.{body}.sig"


class CoreFixTests(unittest.TestCase):
    def test_gnews_rfc2822_date_survives_freshness_filter_and_overflow_safe(self) -> None:
        today_rfc = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
        iso = _iso_pubdate(today_rfc)
        self.assertIsNotNone(iso)
        self.assertRegex(iso, r"^\d{4}-\d{2}-\d{2}T")
        items = [
            SearchItem("today-rfc", "https://news.google.com/rss/articles/1", published_at=today_rfc),
            SearchItem("today-iso", "https://news.google.com/rss/articles/2", published_at=iso),
            SearchItem("old", "https://news.google.com/rss/articles/3",
                       published_at="Mon, 01 Jan 2020 00:00:00 GMT"),
            SearchItem("overflow", "https://news.google.com/rss/articles/4",
                       published_at="Mon, 01 Jan 0001 00:00:00 +1200"),
        ]
        kept = filter_items(items, SearchRequest("news", freshness_days=7))
        self.assertEqual([i.title for i in kept], ["today-rfc", "today-iso"])

    def test_perplexity_dict_error_and_list_content_never_crash(self) -> None:
        prov = PerplexityProvider()
        prov._key = "fixture"
        err_payload = {"error": {"code": 429, "message": "Rate limit exceeded"}}
        with (patch.object(base, "_BREAKER", {}),
              patch("urllib.request.urlopen", return_value=_json_resp(err_payload))):
            res = base.search_with_retry(prov, SearchRequest("test"))
            self.assertTrue(base.is_open("perplexity"))
        self.assertTrue(base.is_failure(res))
        self.assertIn("429", base.error_of(res))

        list_payload = {
            "choices": [{"message": {
                "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}],
                "annotations": [{"url_citation": {"url": "https://example.org", "title": "Ex"}}],
            }}]
        }
        with patch("urllib.request.urlopen", return_value=_json_resp(list_payload)):
            ok_res = prov.search(SearchRequest("test"))
        self.assertEqual(ok_res.answer, "Part A\nPart B")

    def test_exa_bad_url_and_empty_timeout_message_convert_to_failure(self) -> None:
        with patch("searchbrain.providers.exa.get_key", return_value="k"):
            exa = ExaProvider()
        bad_payload = {"results": [{"url": {"not": "a str"}, "title": "bad"}]}
        with (patch.object(base, "_BREAKER", {}),
              patch("urllib.request.urlopen", return_value=_json_resp(bad_payload))):
            res = base.search_with_retry(exa, SearchRequest("q"))
        self.assertTrue(base.is_failure(res))
        self.assertEqual(res.estimated_cost, 0.0)
        self.assertEqual(res.items, [])

        with (patch.object(base, "_BREAKER", {}),
              patch("urllib.request.urlopen", side_effect=TimeoutError())):
            res2 = base.search_with_retry(exa, SearchRequest("q"))
        self.assertTrue(base.is_failure(res2))
        self.assertIn("TimeoutError", base.error_of(res2))

    def test_base_sanitize_catches_malformed_result_and_unexpected_exception(self) -> None:
        r = ProviderResult("p", "q", raw_metadata={"error": {"code": 500, "message": "boom"}})
        self.assertIn("boom", base.error_of(r))

        class _BadShape(base.SearchProvider):
            name = "bad_shape"
            def search(self, request):
                return ProviderResult(self.name, request.query,
                                      items=[SearchItem("x", {"bad": 1})],  # type: ignore[arg-type]
                                      answer=["not", "str"])  # type: ignore[arg-type]

        class _Exploding(base.SearchProvider):
            name = "exploding_test"
            def search(self, request):
                raise RuntimeError("unexpected parser crash")

        with patch.object(base, "_BREAKER", {}):
            res_bad = base.search_with_retry(_BadShape(), SearchRequest("q"))
            res_exp = base.search_with_retry(_Exploding(), SearchRequest("q"))
        self.assertTrue(base.is_failure(res_bad))
        self.assertEqual(res_bad.estimated_cost, 0.0)
        self.assertTrue(base.is_failure(res_exp))
        self.assertIn("unexpected parser crash", base.error_of(res_exp))

    def test_concurrent_older_success_does_not_clear_newer_cooldown(self) -> None:
        # 真实双线程事件同步（不人为拉开时间），连续 20 轮验证在 Windows 15.6ms 时钟刻度下永不误清冷却
        for _ in range(20):
            with patch.object(base, "_BREAKER", {}):
                entered = threading.Event()
                cooldown_set = threading.Event()

                class _SlowOk(base.SearchProvider):
                    name = "p_race"
                    def search(self, req):
                        entered.set()
                        cooldown_set.wait(timeout=2)
                        return ProviderResult(self.name, req.query, items=[
                            SearchItem("ok", "https://ok.example/1", snippet="good")
                        ])

                t = threading.Thread(target=base.search_with_retry,
                                     args=(_SlowOk(), SearchRequest("q")))
                t.start()
                self.assertTrue(entered.wait(timeout=2))
                base._record_failure("p_race", "HTTP 429", open_now=True, cooldown=3600)
                cooldown_set.set()
                t.join(timeout=2)
                self.assertTrue(base.is_open("p_race"))

            with patch.object(llm, "_LLM_BREAKER", {}):
                entered_l = threading.Event()
                cd_l = threading.Event()

                def fake_open(req, timeout=None):
                    entered_l.set()
                    cd_l.wait(timeout=2)
                    return _json_resp({"choices": [{"message": {"content": "valid answer"}}]})

                with patch("urllib.request.urlopen", side_effect=fake_open):
                    t2 = threading.Thread(target=llm._chat,
                                          args=("https://example/llm", "k", "m", "sys", "p", 10, 0.0, 2))
                    t2.start()
                    self.assertTrue(entered_l.wait(timeout=2))
                    llm._mark_failure("https://example/llm", "m", open_now=True, cooldown=600)
                    cd_l.set()
                    t2.join(timeout=2)
                    self.assertTrue(llm._is_breaker_open("https://example/llm", "m"))

    def test_resolve_openai_auth_skips_expired_and_malformed_jwt(self) -> None:
        expired = _fake_jwt({"exp": int(time.time()) - 3600})
        array_jwt = _fake_jwt([1, 2, 3])
        fresh = _fake_jwt({"exp": int(time.time()) + 3600})
        self.assertTrue(config._jwt_expired(array_jwt))
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / ".pi" / "agent").mkdir(parents=True)
            (home / ".codex").mkdir(parents=True)
            (home / ".pi" / "agent" / "auth.json").write_text(
                json.dumps({"openai-codex": {"access": array_jwt}}), encoding="utf-8")
            (home / ".codex" / "auth.json").write_text(
                json.dumps({"tokens": {"access_token": fresh}}), encoding="utf-8")
            env = {k: v for k, v in os.environ.items()
                   if k not in ("OPENAI_CODEX_TOKEN", "OPENAI_API_KEY")}
            with (patch.dict(os.environ, env, clear=True),
                  patch.object(config, "KEYLESS", False),
                  patch("pathlib.Path.home", return_value=home)):
                self.assertEqual(config.resolve_openai_auth(), (fresh, "codex"))

            (home / ".codex" / "auth.json").write_text(
                json.dumps({"tokens": {"access_token": expired}}), encoding="utf-8")
            with (patch.dict(os.environ, {**env, "OPENAI_API_KEY": "sk-test"}, clear=True),
                  patch.object(config, "KEYLESS", False),
                  patch("pathlib.Path.home", return_value=home)):
                self.assertEqual(config.resolve_openai_auth(), ("sk-test", "key"))

    def test_cache_dir_fallback_and_safe_sweep_never_deletes_unrelated_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"SEARCHBRAIN_CACHE_DIR": ""}):
                self.assertEqual(cache._dir(), Path(cache._DEFAULT_DIR))

            with patch.dict(os.environ, {
                "SEARCHBRAIN_CACHE_DIR": tmp,
                "SEARCHBRAIN_DISABLE_CACHE": "0",
            }):
                self.assertFalse(cache.disabled())
                valid_key = hashlib.sha1(b"expired-entry").hexdigest()
                expired_cache = Path(tmp) / f"{valid_key}.json"
                expired_cache.write_text(
                    json.dumps({"ts": 1.0, "ttl": 10.0, "result": {"provider": "fake", "items": []}}),
                    encoding="utf-8")
                unrelated = Path(tmp) / "config.json"
                unrelated.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
                corrupt_key = hashlib.sha1(b"corrupt-entry").hexdigest()
                corrupt = Path(tmp) / f"{corrupt_key}.json"
                corrupt.write_text("{broken json", encoding="utf-8")
                arr_key = hashlib.sha1(b"array-entry").hexdigest()
                arr_file = Path(tmp) / f"{arr_key}.json"
                arr_file.write_text("[1, 2, 3]", encoding="utf-8")

                cache._sweep_expired()
                self.assertFalse(expired_cache.exists())
                self.assertTrue(unrelated.exists())
                self.assertTrue(corrupt.exists())
                self.assertTrue(arr_file.exists())

    def test_llm_breaker_and_race_validator_rejects_short_or_array_content(self) -> None:
        calls: list[str] = []

        def fake_urlopen(req, timeout=None):
            calls.append(req.full_url)
            if "ark.cn-beijing" in req.full_url:
                raise HTTPError(req.full_url, 403, "Forbidden", {}, None)
            return _json_resp({"choices": [{"message": {"content": "ok"}}]})

        def fake_key(name: str):
            return {
                "ARK_API_KEY": "k1", "DEEPSEEK_VOLC_MODEL": "m1",
                "DOUBAO_MODEL": "m2", "DEEPSEEK_API_KEY": "k2",
            }.get(name)

        with (patch.object(llm, "_LLM_BREAKER", {}),
              patch.object(llm, "get_key", side_effect=fake_key),
              patch("urllib.request.urlopen", side_effect=fake_urlopen)):
            self.assertEqual(llm.call("hi"), "ok")
            self.assertEqual(len(calls), 3)
            calls.clear()
            self.assertEqual(llm.call("hi2"), "ok")
            self.assertEqual(calls, ["https://api.deepseek.com/chat/completions"])

        # 竞速：快端点返回过短 "ok"，慢端点返回达标长文 -> 必须选达标长文
        def fake_chat(url, key, model, system, prompt, max_tokens, temperature, timeout=None):
            if model == "m1":
                return "ok"
            if model == "m2":
                return "   "
            time.sleep(0.05)
            return "这是一段满足 40 字长度要求的有效合成答案内容，包含明确结论与来源引用 [1][2]。"

        with (patch.object(llm, "_LLM_BREAKER", {}),
              patch.object(llm, "get_key", side_effect=fake_key),
              patch.object(llm, "_chat", side_effect=fake_chat)):
            got = llm.call("q", race=True, validator=lambda t: len(t) >= 40)
        self.assertIsNotNone(got)
        self.assertGreaterEqual(len(got), 40)

    def test_locale_detection_strips_dot_com_and_preserves_pt_es(self) -> None:
        self.assertEqual(detect_locale_lang("precio de example.com"), "es")
        pt_ev = Evidence(url="https://docs.example.com/pt-br/guia", title="Guia", snippet="ok")
        es_ev = Evidence(url="https://docs.example.com/es/guia", title="Guía", snippet="ok")
        self.assertEqual(presentation_factor("precio de example.com", es_ev), 1.0)
        self.assertLess(presentation_factor("precio de example.com", pt_ev), 1.0)
        self.assertEqual(presentation_factor("preço assinatura Brasil", pt_ev), 1.0)

    def test_evaluator_caps_truncated_answer_and_unrelated_answer_plus_evidence(self) -> None:
        ans = "现有资料无法给出一个统一、可靠的最新价，摘要未包含具体单价且价目表被截断。"
        self.assertLessEqual(evaluator.adjust_confidence(0.85, ans, []), 0.45)
        irrelevant = [Evidence(url=f"https://openai.com/{i}", title="unrelated cooking",
                               snippet="tomato soup recipe", authority=0.8) for i in range(5)]
        unrelated_res = [ProviderResult("p", "q", answer="Stir the tomato soup for 20 minutes.")]
        conf = evaluator.compute_confidence("Rust async runtime", irrelevant, unrelated_res, SearchLevel.S2, True)
        self.assertLessEqual(conf, 0.45)

    def test_official_release_guards_compounds_branches_prereleases_unsorted_and_lts(self) -> None:
        # 误判复合词与指定分支不触发
        for q in ("Pokémon GO 最新版本", "React Native 最新稳定版", "Redis 6.2 最新版本"):
            self.assertIsNone(lookup_official_release(q, fetch=lambda _: self.fail("unexpected fetch")))

        # 预发布排除（含连字符 rc1）
        html = "<p>Python 3.13.0-rc1</p><li>Python 3.15.3</li><li>Python 3.14.11</li>"
        ans, ev = python_fact("Python 最新稳定版", html)
        self.assertIn("3.15.3", ans)
        self.assertNotIn("3.13.0", ans)
        self.assertEqual(ev.provider, "official")

        # 乱序 Node.js 清单按数值选最高版本
        unsorted_nodes = [
            {"version": "v20.10.0", "lts": "Iron", "date": "2024-01-01"},
            {"version": "v26.15.1", "lts": "Lithium", "date": "2026-12-17"},
            {"version": "v27.0.0-rc1", "lts": False, "date": "2026-12-19"},
        ]
        n_ans, _ = node_fact("Node.js 当前 LTS 版本", unsorted_nodes)
        self.assertIn("v26.15.1", n_ans)

        # 无 LTS 时返回 None 退回搜索；有稳定版时标注第三方 endoflife 而非 official
        go_cycles = [
            {"cycle": "1.24", "latest": "1.24.2", "latestReleaseDate": "2026-04-01", "lts": False},
            {"cycle": "2.0", "latest": "2.0.0-rc1", "latestReleaseDate": "2026-05-01", "lts": False},
        ]
        self.assertIsNone(eol_fact("Go 当前 LTS 版本", "go", "Go", go_cycles))
        go_res = lookup_official_release("Go 最新稳定版", fetch=lambda _: json.dumps(go_cycles))
        self.assertIsNotNone(go_res)
        self.assertIn("1.24.2", go_res[0])
        self.assertNotIn("2.0.0-rc1", go_res[0])
        self.assertEqual(go_res[1].provider, "endoflife")
        self.assertEqual(go_res[1].source_type, "technical")

    def test_planner_splits_slashes_and_yiji_while_protecting_compounds(self) -> None:
        self.assertEqual([s.text for s in planner.plan("比较 和平精英 和 王者荣耀 的区别", SearchLevel.S3)],
                         ["和平精英 区别", "王者荣耀 区别"])
        self.assertEqual([s.text for s in planner.plan("比较 OpenAI/Anthropic 的区别", SearchLevel.S3)],
                         ["OpenAI 区别", "Anthropic 区别"])
        self.assertEqual([s.text for s in planner.plan("比较 Azure/Oracle/Cloudflare 的价格", SearchLevel.S3)],
                         ["Azure 价格", "Oracle 价格", "Cloudflare 价格"])
        self.assertEqual([s.text for s in planner.plan("比较 React 以及 Vue 的优缺点", SearchLevel.S3)],
                         ["React 优缺点", "Vue 优缺点"])
        self.assertEqual([s.text for s in planner.plan("比较 C/C++ 和 Rust 的性能", SearchLevel.S3)],
                         ["C/C++ 性能", "Rust 性能"])

    def test_ssrf_blocks_localhost_before_dns(self) -> None:
        with patch("socket.getaddrinfo", side_effect=AssertionError("should not resolve localhost")):
            self.assertIsNotNone(_ssrf_blocked("http://localhost:8973/health"))
            self.assertIsNotNone(_ssrf_blocked("http://service.internal/secret"))

    def test_provider_timeout_cap_allows_slow_in_deep(self) -> None:
        slow = SimpleNamespace(latency_class="slow")
        fast = SimpleNamespace(latency_class="fast")
        self.assertGreaterEqual(orchestrator._provider_timeout_cap(slow, deep=True), 20.0)
        self.assertLessEqual(orchestrator._provider_timeout_cap(fast, deep=False), 8.0)


class HTTPSecurityAndFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _req(self, method: str, path: str, payload=None, headers=None, raw_body: str | None = None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = dict(headers or {})
        body = raw_body
        if payload is not None:
            body = json.dumps(payload)
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        res_headers = dict(resp.getheaders())
        conn.close()
        return resp.status, raw, res_headers

    def test_blocks_cross_origin_csrf_and_non_json_post(self) -> None:
        with patch.dict(os.environ, {"SEARCHBRAIN_HTTP_CORS_ORIGIN": ""}):
            status, _, hdrs = self._req("GET", "/health", headers={"Origin": "https://evil.example"})
            self.assertEqual(status, 200)
            self.assertNotIn("Access-Control-Allow-Origin", hdrs)
            opt_status, _, _ = self._req("OPTIONS", "/search", headers={"Origin": "https://evil.example"})
            self.assertEqual(opt_status, 403)
            # 浏览器简单请求（text/plain + 非法 Origin）在调用 search 前被阻断
            with patch("searchbrain.http_server.search", side_effect=AssertionError("must not run")):
                st_origin, _, _ = self._req(
                    "POST", "/search", {"query": "hi"},
                    headers={"Origin": "https://evil.example", "Content-Type": "application/json"})
                self.assertEqual(st_origin, 403)
                st_ctype, _, _ = self._req(
                    "POST", "/search", raw_body='{"query":"hi"}',
                    headers={"Content-Type": "text/plain"})
                self.assertEqual(st_ctype, 415)

    def test_huge_int_and_invalid_domain_rejected_with_400(self) -> None:
        huge = 10 ** 400
        for bad in (
            {"query": "hi", "max_cost": huge},
            {"query": "hi", "search_bias": huge},
            {"query": "hi", "domains": ["https://python.org/docs"]},
            {"query": "hi", "domains": ["bad domain.org"]},
        ):
            st, _, _ = self._req("POST", "/search", bad)
            self.assertEqual(st, 400)

    def test_optional_bearer_token_and_filter_forwarding(self) -> None:
        with patch.dict(os.environ, {"SEARCHBRAIN_HTTP_TOKEN": "secret-tok"}):
            st, _, _ = self._req("POST", "/search", {"query": "hello"})
            self.assertEqual(st, 401)
            with patch("searchbrain.http_server.search",
                       return_value=orchestrator.SearchResponse("hello")) as mock_s:
                st2, _, _ = self._req(
                    "POST", "/search",
                    {"query": "hello", "domains": ["python.org"], "freshness_days": 30,
                     "max_results": 5, "max_cost": 0.05},
                    headers={"Authorization": "Bearer secret-tok"},
                )
            self.assertEqual(st2, 200)
            req = mock_s.call_args.args[0]
            self.assertEqual(req.domains, ["python.org"])
            self.assertEqual(req.freshness_days, 30)
            self.assertEqual(req.max_results, 5)
            self.assertEqual(req.max_cost, 0.05)


class NewProvidersAndFailoverTests(unittest.TestCase):
    def test_embedded_200_errors_and_filter_length_reservation(self) -> None:
        with patch("searchbrain.providers.optional_web.get_key", return_value="k"):
            for prov in (BraveSearchProvider(), SerperProvider(), BochaProvider(), XAIProvider()):
                with (patch.object(base, "_BREAKER", {}),
                      patch("urllib.request.urlopen",
                            return_value=_json_resp({"error": {"code": 429, "message": "limit"}}))):
                    r = base.search_with_retry(prov, SearchRequest("q"))
                    self.assertTrue(base.is_failure(r))
                    self.assertEqual(r.estimated_cost, 0.0)
                    self.assertTrue(base.is_open(prov.name))

            # 450 字长 query 不得截断 site: 与 GitHub pushed:>=
            long_q = "alpha " * 90
            with patch("urllib.request.urlopen", return_value=_json_resp({"organic": []})) as send:
                SerperProvider().search(SearchRequest(long_q, domains=["example.org"]))
            sent_q = json.loads(send.call_args.args[0].data)["q"]
            self.assertIn("site:example.org", sent_q)

        with patch("urllib.request.urlopen", return_value=_json_resp({"items": []})) as send:
            GitHubSearchProvider().search(SearchRequest("foo " * 90, freshness_days=7))
        self.assertIn("pushed%3A%3E%3D", send.call_args.args[0].full_url)

    def test_parallel_disabled_on_explicit_max_cost_to_prevent_overspend(self) -> None:
        class _Paid(base.SearchProvider):
            def __init__(self, name: str):
                self.name = name
                self.capabilities = {"search_web", "global", "zh", "free", "cheap"}
                self.billing = "free"
                self.cost_level = "low"
                self.latency_class = "fast"

            def search(self, request: SearchRequest) -> ProviderResult:
                return ProviderResult(self.name, request.query, estimated_cost=0.005, items=[
                    SearchItem(request.query, f"https://{self.name}.example/1", snippet="real info")
                ])

        provs = {n: _Paid(n) for n in ("p1", "p2", "p3")}
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"})):
            resp = orchestrator.search(
                SearchRequest("比较 Tavily、Exa、Firecrawl 的优缺点",
                              mode=SearchMode.QUALITY, max_cost=0.005))
        self.assertEqual(resp.trace.queries, 1)
        self.assertAlmostEqual(resp.trace.estimated_cost, 0.005, places=5)

    def test_parallel_wave_respects_nested_deadline_without_blocking_on_hung_worker(self) -> None:
        class _FastOrSlow(base.SearchProvider):
            def __init__(self, name: str, hang: bool = False):
                self.name = name
                self.hang = hang
                self.capabilities = {"search_web", "global", "zh", "free", "cheap"}
                self.billing = "free"
                self.cost_level = "low"
                self.latency_class = "fast"

            def search(self, request: SearchRequest) -> ProviderResult:
                if self.hang:
                    time.sleep(3.0)
                return ProviderResult(self.name, request.query, items=[
                    SearchItem(request.query, f"https://{self.name}.example/{abs(hash(request.query))}",
                               snippet=f"details about {request.query}")
                ])

        provs = {"p1": _FastOrSlow("p1", hang=True), "p2": _FastOrSlow("p2"), "p3": _FastOrSlow("p3")}
        t0 = time.monotonic()
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"}),
              timing.until(time.monotonic() + 2.8)):
            resp = orchestrator.search(
                SearchRequest("比较 Tavily、Exa、Firecrawl 的优缺点", mode=SearchMode.QUALITY))
        elapsed = time.monotonic() - t0
        # 绝不等待 3s 卡死线程，且健康源快速补位覆盖
        self.assertLess(elapsed, 2.6)
        self.assertIn("p1", resp.trace.failed_providers)
        self.assertEqual(resp.trace.covered_subqueries, 3)

    def test_unschedulable_and_thin_subqueries_never_claim_sufficient(self) -> None:
        # 仅注册 github 与 openalex：Rust 子查询无渠道，绝不能误报 sufficient_information
        provs = {"github": GitHubSearchProvider(), "openalex": OpenAlexProvider()}

        def fake_urlopen(req, timeout=None):
            if "api.github.com" in req.full_url:
                return _json_resp({"items": [{"full_name": "microsoft/playwright",
                                              "html_url": "https://github.com/microsoft/playwright",
                                              "stargazers_count": 70000}]})
            return _json_resp({"results": [{"id": "https://openalex.org/W1", "title": "NLP survey",
                                            "doi": "https://doi.org/10.1/nlp", "cited_by_count": 10}]})

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"}),
              patch("urllib.request.urlopen", side_effect=fake_urlopen)):
            resp = orchestrator.search(
                SearchRequest("比较 GitHub playwright、Rust、NLP paper 的优缺点", mode=SearchMode.QUALITY))
        self.assertEqual(resp.trace.covered_subqueries, 2)
        self.assertNotEqual(resp.trace.stop_reason, "sufficient_information")

        # 只有壳页 "please enable javascript" 时不算覆盖成功
        class _ThinOnly(base.SearchProvider):
            name = "thin"
            capabilities = {"search_web", "global", "zh", "free", "cheap"}
            billing = "free"
            cost_level = "low"
            latency_class = "fast"

            def search(self, request):
                return ProviderResult(self.name, request.query, items=[
                    SearchItem("Blocked", "https://thin.example/1", snippet="Please enable JavaScript")
                ])

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"thin": _ThinOnly()}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"})):
            resp2 = orchestrator.search(SearchRequest("测试 价格", mode=SearchMode.ECONOMY))
        self.assertEqual(resp2.trace.covered_subqueries, 0)

    def test_fetch_incomplete_read_and_thin_overwrite_isolated(self) -> None:
        # 补抓抛 IncompleteRead 时不得毁掉已有搜索结果；壳页不得覆盖正常摘要
        evs = [Evidence(url="https://api-docs.deepseek.com/pricing", title="Pricing",
                        snippet="short official pricing info", source_type="official_docs",
                        provider="exa_mcp", relevance=0.9)]
        with patch("searchbrain.providers.fetch_local.fetch_web", side_effect=IncompleteRead(b"part")):
            added, ok = orchestrator._fetch_missing_pages(evs, [], max_fetch=1, min_len=400)
        self.assertFalse(ok)
        self.assertEqual(added, [])

        with patch("searchbrain.providers.fetch_local.fetch_web",
                   return_value=("Just a moment... Please enable JavaScript " * 20, "local")):
            added2, ok2 = orchestrator._fetch_missing_pages(evs, [], max_fetch=1, min_len=400)
        self.assertFalse(ok2)
        self.assertEqual(added2, [])

    def test_normal_query_continues_past_three_empty_providers(self) -> None:
        class _Empty(base.SearchProvider):
            def __init__(self, name: str):
                self.name = name
                self.capabilities = {"search_web", "global", "zh", "free", "cheap"}
                self.billing = "free"
                self.cost_level = "low"
                self.latency_class = "fast"

            def search(self, request):
                return ProviderResult(self.name, request.query, items=[])

        class _Good(_Empty):
            def search(self, request):
                return ProviderResult(self.name, request.query, items=[
                    SearchItem("Found", "https://good.example/ok", snippet="real answer details")
                ])

        provs = {"e1": _Empty("e1"), "e2": _Empty("e2"), "e3": _Empty("e3"), "g4": _Good("g4")}
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"})):
            resp = orchestrator.search(
                SearchRequest("某冷门查询", mode=SearchMode.QUALITY, max_queries=5))
        self.assertEqual(resp.sources, ["https://good.example/ok"])
        self.assertEqual(resp.trace.queries, 4)

    def test_domain_matched_github_fallback_xai_gating_and_keenable_filter_priority(self) -> None:
        gh = GitHubSearchProvider()
        k = KeenableProvider()
        sx = SearXNGProvider("http://127.0.0.1:8080")
        xai = XAIProvider()
        with patch.object(base, "_BREAKER", {}):
            # 限定 github.com + 7 天时，Keenable 熔断后自动回退到 github
            base._record_failure("keenable", "429", open_now=True)
            with patch.object(router, "available", return_value=[k, gh, ParallelProvider()]):
                req = SearchRequest("playwright", domains=["github.com"], freshness_days=7)
                self.assertEqual(router.choose(req.query, set(), SearchLevel.S1, req), "github")

        # xai 不入选食谱或限时查询；S1/S2 过滤题 keenable 稳压 searxng
        with (patch.object(base, "_BREAKER", {}),
              patch.object(router, "available", return_value=[sx, k, xai])):
            names_recipe = [r[0] for r in router.rank_candidates(
                "pasta recipe", set(), SearchLevel.S2, SearchRequest("pasta recipe"))]
            self.assertNotIn("xai", names_recipe)
            names_fresh_x = [r[0] for r in router.rank_candidates(
                "X上大家怎么评价 Claude", set(), SearchLevel.S2,
                SearchRequest("X上大家怎么评价 Claude", freshness_days=7))]
            self.assertNotIn("xai", names_fresh_x)
            names_filter = [r[0] for r in router.rank_candidates(
                "OpenAI API pricing", set(), SearchLevel.S2,
                SearchRequest("OpenAI API pricing", domains=["openai.com"]))]
            self.assertEqual(names_filter[0], "keenable")

    def test_github_403_rate_limit_opens_breaker_and_auto_falls_back(self) -> None:
        gh = GitHubSearchProvider()
        keenable = KeenableProvider()
        reset_at = str(int(time.time()) + 120)
        gh_403 = HTTPError("https://api.github.com/search/repositories", 403, "rate limit",
                           {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": reset_at}, None)
        good_resp = _json_resp({"results": [{"title": "Playwright repo",
                                             "url": "https://github.com/microsoft/playwright",
                                             "description": "Playwright testing"}]})

        def fake_urlopen(req, timeout=None):
            if "api.github.com" in req.full_url:
                raise gh_403
            return good_resp

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"github": gh, "keenable": keenable}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch("urllib.request.urlopen", side_effect=fake_urlopen)):
            resp = orchestrator.search(
                SearchRequest("GitHub microsoft playwright repo", mode=SearchMode.ECONOMY, max_queries=2))
            self.assertTrue(base.is_open("github"))
        self.assertIn("github", resp.trace.failed_providers)
        self.assertEqual(resp.trace.providers_used, ["keenable"])
        self.assertEqual(resp.sources, ["https://github.com/microsoft/playwright"])

    def test_s4_after_parallel_wave_checks_gap_before_requerying_and_skips_fetch_without_llm(self) -> None:
        class _Ok(base.SearchProvider):
            def __init__(self, name: str):
                self.name = name
                self.capabilities = {"search_web", "global", "zh", "free", "cheap"}
                self.billing = "free"
                self.cost_level = "low"
                self.latency_class = "fast"

            def search(self, request):
                return ProviderResult(self.name, request.query, items=[
                    SearchItem(request.query, f"https://{self.name}.example/{abs(hash(request.query))}",
                               snippet=f"valid details for {request.query}")
                ])

        provs = {n: _Ok(n) for n in ("p1", "p2", "p3")}
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None) as gap_m,
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"})):
            resp = orchestrator.search(
                SearchRequest("比较 Tavily、Exa、Firecrawl 的优缺点", mode=SearchMode.DEEP))
        self.assertEqual(resp.trace.queries, 3)  # 不重复重搜第一家
        gap_m.assert_called_once()
        self.assertEqual(resp.trace.stop_reason, "sufficient_information")

        # KEYLESS 无小模型时，balanced 官方题不做仅供合成的补抓
        class _ShortOfficial(_Ok):
            def search(self, request):
                return ProviderResult(self.name, request.query, items=[
                    SearchItem(f"Official {i}", f"https://openai.com/docs/{i}", snippet="short")
                    for i in range(3)
                ])

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"p1": _ShortOfficial("p1")}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator._llm, "has_available_candidate", return_value=False),
              patch.object(orchestrator, "_fetch_missing_pages") as mock_fetch,
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record")):
            orchestrator.search(SearchRequest("OpenAI API 官方定价", mode=SearchMode.BALANCED))
            mock_fetch.assert_not_called()

    def test_deep_mode_allows_specialist_paid_source_to_beat_weak_free_source(self) -> None:
        ds = SimpleNamespace(name="deepseek_search", latency_class="fast", cost_level="low",
                             billing="per_search",
                             capabilities={"global", "zh", "search_web", "answer_with_citations"})
        provs = [ds, KeenableProvider(), ParallelProvider()]
        with (patch.object(router, "available", return_value=provs),
              patch.object(base, "_BREAKER", {})):
            s2 = [r[0] for r in router.rank_candidates("中文体验评测", set(), SearchLevel.S2, SearchRequest("中文体验评测"))]
            s4 = [r[0] for r in router.rank_candidates("中文体验评测", set(), SearchLevel.S4, SearchRequest("中文体验评测"))]
        self.assertEqual(s2[:2], ["keenable", "parallel"])
        self.assertEqual(s4[:2], ["keenable", "deepseek_search"])

    def test_wikipedia_steps_in_only_as_backup_when_web_pools_fail(self) -> None:
        k = KeenableProvider()
        w = WikipediaProvider()
        fail_429 = HTTPError("https://api.keenable.ai/v1/search/public", 429, "limit", {}, None)
        wiki_ok = _json_resp({"query": {"search": [{"title": "Alan Turing", "snippet": "Mathematician"}]}})

        def fake_urlopen(req, timeout=None):
            if "keenable.ai" in req.full_url:
                raise fail_429
            return wiki_ok

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"keenable": k, "wikipedia": w}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch("urllib.request.urlopen", side_effect=fake_urlopen)):
            resp = orchestrator.search(
                SearchRequest("Alan Turing biography", mode=SearchMode.ECONOMY, max_queries=2))
        self.assertEqual(resp.trace.failed_providers, ["keenable"])
        self.assertEqual(resp.trace.providers_used, ["wikipedia"])
        self.assertTrue(resp.sources[0].startswith("https://en.wikipedia.org/wiki/"))


class Round2AuditRegressionTests(unittest.TestCase):
    """二轮 Astra 复检指出的 15 项边界与残留问题全量回归。"""

    def test_cache_sweep_respects_max_scan_and_validates_schema_and_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"SEARCHBRAIN_CACHE_DIR": tmp, "SEARCHBRAIN_DISABLE_CACHE": "0"}):
                bad_empty_prov = Path(tmp) / f"{hashlib.sha1(b'b1').hexdigest()}.json"
                bad_empty_prov.write_text(json.dumps({"ts": 1.0, "ttl": 10.0,
                                                      "result": {"provider": "", "items": 123}}),
                                          encoding="utf-8")
                huge_ts = Path(tmp) / f"{hashlib.sha1(b'b2').hexdigest()}.json"
                huge_ts.write_text('{"ts": ' + ("9" * 401) + ', "ttl": 10, "result": {"provider": "p", "items": []}}',
                                   encoding="utf-8")
                cache._sweep_expired()
                self.assertTrue(bad_empty_prov.exists())
                self.assertTrue(huge_ts.exists())

                # 旧缓存超大 score / 无穷 latency_ms 不崩
                k = cache._key("p", "q", "auto", 8)
                (Path(tmp) / f"{k}.json").write_text(
                    '{"ts": ' + str(time.time()) + ', "ttl": 600, "result": {"provider": "p", "query": "q", '
                    '"latency_ms": 1e400, "items": [{"title": "t", "url": "https://a.org", "score": ' + ("9" * 401) + '}]}}',
                    encoding="utf-8")
                got = cache.get("p", "q", "auto", 8)
                self.assertIsNotNone(got)
                self.assertEqual(got.items[0].score, 0.0)

                # max_scan=1 时遇到数组文件也只读取 1 个文件
                for i in range(4):
                    (Path(tmp) / f"{hashlib.sha1(f'arr{i}'.encode()).hexdigest()}.json").write_text("[1]", encoding="utf-8")
                read_calls = 0
                orig_read = Path.read_text

                def counting_read(self_p, *a, **kw):
                    nonlocal read_calls
                    read_calls += 1
                    return orig_read(self_p, *a, **kw)

                with patch.object(Path, "read_text", counting_read):
                    cache._sweep_expired(max_scan=1)
                self.assertEqual(read_calls, 1)

    def test_fixed_unit_cost_respects_explicit_max_cost_budget(self) -> None:
        with patch("searchbrain.providers.optional_web.get_key", return_value="k"):
            brave = BraveSearchProvider()
        brave_ok = {"web": {"results": [{"title": "T", "url": "https://b.example/1", "description": "real info"}]}}
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"brave": brave}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"}),
              patch("urllib.request.urlopen", side_effect=lambda *a, **kw: _json_resp(brave_ok))):
            r1 = orchestrator.search(
                SearchRequest("比较 Tavily、Exa、Firecrawl 的优缺点",
                              mode=SearchMode.QUALITY, provider_hint="brave", max_cost=0.006))
            r2 = orchestrator.search(
                SearchRequest("比较 Tavily、Exa、Firecrawl 的优缺点",
                              mode=SearchMode.QUALITY, provider_hint="brave", max_cost=0.001))
        self.assertEqual(r1.trace.queries, 1)
        self.assertAlmostEqual(r1.trace.estimated_cost, 0.005, places=5)
        self.assertEqual(r2.trace.queries, 0)
        self.assertEqual(r2.trace.stop_reason, "budget_exhausted")

    def test_serial_hard_deadline_does_not_block_on_hung_provider(self) -> None:
        class _Hang(base.SearchProvider):
            name = "hang_s"
            capabilities = {"search_web", "global", "zh", "free", "cheap"}
            billing = "free"
            cost_level = "low"
            latency_class = "fast"

            def search(self, request):
                time.sleep(3.0)
                return ProviderResult(self.name, request.query, items=[])

        t0 = time.monotonic()
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"hang_s": _Hang()}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0"}),
              timing.until(time.monotonic() + 1.0)):
            resp = orchestrator.search(SearchRequest("测试 价格", mode=SearchMode.ECONOMY))
        self.assertLess(time.monotonic() - t0, 1.8)
        self.assertIn("hang_s", resp.trace.failed_providers)

    def test_thin_page_evicted_by_valid_retry_and_result_limit_respected(self) -> None:
        class _P1(base.SearchProvider):
            name = "p1"
            capabilities = {"search_web", "global", "zh", "free", "cheap"}
            billing = "free"
            cost_level = "low"
            latency_class = "fast"

            def search(self, req):
                if "Tavily" in req.query:
                    # 仅壳页 + answer：require_citations=True 时不得算覆盖
                    return ProviderResult(self.name, req.query, answer="guessed", items=[
                        SearchItem("Blocked", "https://thin.example/tavily", snippet="Please enable JavaScript")
                    ])
                return ProviderResult(self.name, req.query, items=[
                    SearchItem(req.query, f"https://p1.example/{abs(hash(req.query))}", snippet=f"valid {req.query}")
                ])

        class _P2(_P1):
            name = "p2"

            def search(self, req):
                return ProviderResult(self.name, req.query, items=[
                    SearchItem(req.query, f"https://p2.example/{abs(hash(req.query))}", snippet=f"real {req.query}")
                ])

        provs = {"p1": _P1(), "p2": _P2()}
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0", "SEARCHBRAIN_PARALLEL_PLAN": "0"})):
            r3 = orchestrator.search(
                SearchRequest("比较 Tavily、Exa、Firecrawl 的优缺点", mode=SearchMode.QUALITY, max_results=3))
            r2 = orchestrator.search(
                SearchRequest("比较 Tavily、Exa、Firecrawl 的优缺点", mode=SearchMode.QUALITY, max_results=2))
        self.assertEqual(r3.trace.covered_subqueries, 3)
        self.assertNotIn("https://thin.example/tavily", r3.sources)
        self.assertEqual(r2.trace.covered_subqueries, 2)
        self.assertEqual(r2.trace.stop_reason, "result_limit")

    def test_perplexity_huge_cost_and_invalid_urls_and_old_providers_embedded_429(self) -> None:
        from searchbrain.providers.anysearch import AnySearchProvider
        from searchbrain.providers.doubao import VolcProvider
        from searchbrain.providers.firecrawl import FirecrawlProvider
        from searchbrain.providers.glm import GLMProvider
        from searchbrain.providers.keyless_specialists import _embedded_error
        from searchbrain.providers.tavily import TavilyProvider

        # 401 位 cost 与非法空格/端口 URL 不崩且过滤
        self.assertIsNone(base._valid_http_url("https://bad host.example/a"))
        self.assertIsNone(base._valid_http_url("https://example.org:abc/a"))
        pplx = PerplexityProvider()
        pplx._key = "k"
        raw_pplx = ('{"choices":[{"message":{"content":"ok","annotations":[{"url_citation":'
                    '{"url":"https://ok.example","title":"ok"}}]}}],"usage":{"cost":' + ("9" * 401) + '}}').encode()
        with patch("urllib.request.urlopen", return_value=io.BytesIO(raw_pplx)):
            res_p = base.search_with_retry(pplx, SearchRequest("q"))
        self.assertFalse(base.is_failure(res_p))

        # 数值 status=429 + 业务 code="RATE_LIMITED" 必须含 429 并触发熔断
        self.assertIn("429", _embedded_error({"error": {"code": "RATE_LIMITED", "status": 429}}))

        # 旧 JSON 渠道 HTTP 200 内嵌 429 一律转失败且估价归 0
        old_provs = []
        for cls in (GLMProvider, FirecrawlProvider, TavilyProvider, AnySearchProvider):
            p = cls()
            p._key = "k"
            old_provs.append(p)
        v = VolcProvider(name="doubao", model_env="DOUBAO_MODEL")
        v._key = "k"
        v._model = "m"
        old_provs.append(v)
        for p in old_provs:
            with (patch.object(base, "_BREAKER", {}),
                  patch("urllib.request.urlopen",
                        return_value=_json_resp({"error": {"code": 429, "message": "rate limit"}}))):
                r = base.search_with_retry(p, SearchRequest("q"))
                self.assertTrue(base.is_failure(r), p.name)
                self.assertEqual(r.estimated_cost, 0.0, p.name)
                self.assertTrue(base.is_open(p.name), p.name)

    def test_official_release_round2_edges(self) -> None:
        from searchbrain.evidence import _source_type
        for q in ("PostgreSQL 15 最新版本", "Redis v6.2 最新版本",
                  "Redis 6.2.x 最新版本", "React-Native 最新版本"):
            self.assertIsNone(lookup_official_release(q, fetch=lambda _: self.fail("unexpected")))
        # 中文紧邻 LTS（无空格）
        nodes = [
            {"version": "v22.5.0", "lts": False, "date": "2026-06-01"},
            {"version": "v20.18.0", "lts": "Iron", "date": "2026-05-01"},
        ]
        ans, _ = node_fact("Node.js 当前LTS版本", nodes)
        self.assertIn("v20.18.0", ans)
        # 空格分隔 rc1 不当正式版
        p_ans, _ = python_fact("Python 最新稳定版", "Python 3.13.0 rc1 and Python 3.12.8")
        self.assertIn("3.12.8", p_ans)
        self.assertNotIn("3.13.0", p_ans)
        # 普通网页路径 endoflife.date 不判官方
        self.assertEqual(_source_type("https://endoflife.date/go"), "technical")

    def test_xai_reddit_excluded_openalex_arxiv_url_and_other_low_fixes(self) -> None:
        # Reddit 讨论不放行 xAI
        xai = XAIProvider()
        with (patch.object(base, "_BREAKER", {}),
              patch.object(router, "available", return_value=[xai])):
            req_r = SearchRequest("Reddit discussion on Rust", domains=["reddit.com"])
            self.assertIsNone(router.choose(req_r.query, set(), SearchLevel.S2, req_r))

        # OpenAlex 限 arxiv.org 时优先返回 arxiv 落地页而非 doi.org
        oa_payload = {"results": [{
            "id": "https://openalex.org/W1",
            "doi": "https://doi.org/10.48550/arxiv.2401.00001",
            "title": "Test Paper",
            "primary_location": {"landing_page_url": "https://arxiv.org/abs/2401.00001"},
            "cited_by_count": 10,
        }]}
        with patch("urllib.request.urlopen", return_value=_json_resp(oa_payload)):
            oa_res = OpenAlexProvider().search(SearchRequest("test paper", domains=["arxiv.org"]))
        self.assertEqual(oa_res.items[0].url, "https://arxiv.org/abs/2401.00001")

        # 单义词擦边答案（rust 除锈）不得把无关烹饪证据抬到 0.87
        cooking = [Evidence(url=f"https://openai.com/{i}", title="tomato soup",
                            snippet="cook pasta and soup", authority=0.8) for i in range(5)]
        ans_res = [ProviderResult("p", "q", answer="Remove rust with vinegar.")]
        self.assertLessEqual(
            evaluator.compute_confidence("Rust async runtime", cooking, ans_res, SearchLevel.S2, True),
            0.45,
        )

        # OpenAI/Oracle 跨词 I/O 不被误遮罩
        self.assertEqual([s.text for s in planner.plan("比较 OpenAI/Oracle 的价格", SearchLevel.S3)],
                         ["OpenAI 价格", "Oracle 价格"])

        # URL 内中文不误判整个查询为中文
        self.assertEqual(detect_locale_lang("precio de https://example.com/中文"), "es")

        # 18 个域名时不把查询主题截丢
        many_domains = [f"subdomain{i}.example.org" for i in range(18)]
        with (patch("searchbrain.providers.optional_web.get_key", return_value="k"),
              patch("urllib.request.urlopen", return_value=_json_resp({"organic": []})) as send):
            SerperProvider().search(SearchRequest("Rust async runtime", domains=many_domains))
        sent_q = json.loads(send.call_args.args[0].data)["q"]
        self.assertIn("Rust async runtime", sent_q)

    def test_http_rejects_4301_digit_int_and_deep_nested_json(self) -> None:
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            for raw_body in ('{"query":"q","max_cost":' + ("9" * 4301) + '}',
                             "[" * 3000 + "]" * 3000):
                conn = HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", "/search", body=raw_body,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                conn.close()
                self.assertEqual(resp.status, 400)
        finally:
            server.shutdown()
            server.server_close()

    def test_round3_blockers_and_adjacent_edges(self) -> None:
        from searchbrain.evidence import dedupe, evidence_sources
        from searchbrain.providers.keyless_specialists import _embedded_error
        from searchbrain.providers.openai import OpenAIProvider

        # 1) 高 2：OpenAI API Key 路径声明单价 $0.002，max_cost=$0.001 时跳过并走免费源
        with patch("searchbrain.providers.openai.resolve_openai_auth", return_value=("sk-k", "key")):
            oa_key = OpenAIProvider()
        with patch("searchbrain.providers.openai.resolve_openai_auth", return_value=("codex-tok", "codex")):
            oa_sub = OpenAIProvider()
        self.assertEqual(oa_key.estimated_unit_cost, 0.002)
        self.assertEqual(oa_sub.estimated_unit_cost, 0.0)
        with (patch.object(base, "_BREAKER", {}),
              patch.object(router, "available", return_value=[oa_key, KeenableProvider()])):
            req_oa = SearchRequest("latest news", provider_hint="openai", max_cost=0.001)
            self.assertEqual(router.choose(req_oa.query, set(), SearchLevel.S1, req_oa, remaining_cost=0.001), "keenable")

        # 2) 高 4：同 URL 旧壳页（含壳标题）被正常命中整体替换，不冒领 provider / 不误报 cross_validated
        thin_p1 = Evidence(url="https://same.example/1", title="Please enable JavaScript",
                           snippet="Please enable JavaScript", provider="p1", batch=1)
        real_p2 = Evidence(url="https://same.example/1", title="Real Guide",
                           snippet="Complete documentation text", provider="p2", batch=1)
        other_p2 = Evidence(url="https://other.example/2", title="Other",
                            snippet="Another valid doc", provider="p2", batch=2)
        kept = dedupe([thin_p1, real_p2, other_p2], max_items=3)
        self.assertEqual(evidence_sources(kept), {"p2"})
        self.assertEqual(kept[0].title, "Real Guide")

        # 3) 高 3：硬超时连续 3 次必须触发熔断，避免占满 16 个在途名额拖垮备用源
        class _SlowHang(base.SearchProvider):
            name = "slow_hang_r3"
            capabilities = {"search_web", "global", "zh", "free", "cheap"}
            billing = "free"
            cost_level = "low"
            latency_class = "fast"

            def search(self, req):
                time.sleep(0.5)
                return ProviderResult(self.name, req.query, items=[
                    SearchItem("late", "https://late.example/1", snippet="late")
                ])

        slow_p = _SlowHang()
        with patch.object(base, "_BREAKER", {}):
            for _ in range(3):
                r = orchestrator._call_with_hard_deadline(
                    slow_p, SearchRequest("q"), time.monotonic() + 0.05, slow_p.name)
                self.assertTrue(base.is_failure(r))
            self.assertTrue(base.is_open(slow_p.name))

        # 4) 高 7：“Python 3.13.0 and Python 3.12.8” 不把 and 误当 alpha；连续空白 rc1 排除；Python LTS 回退
        p_ans, _ = python_fact("Python 最新稳定版", "Python 3.13.0 and Python 3.12.8")
        self.assertIn("3.13.0", p_ans)
        p_ans2, _ = python_fact("Python 最新稳定版", "Python 3.14.0  rc1 and Python 3.12.8")
        self.assertIn("3.12.8", p_ans2)
        self.assertNotIn("3.14.0", p_ans2)
        self.assertIsNone(python_fact("Python 当前LTS版本", "Python 3.13.0"))

        # 5) 中 2：根级 status=429 + error.code="RATE_LIMITED"、Keenable HTTP 200 内嵌 429、Perplexity choices=[]
        self.assertIn("429", _embedded_error({"status": 429, "error": {"code": "RATE_LIMITED"}}))
        with (patch.object(base, "_BREAKER", {}),
              patch("urllib.request.urlopen",
                    return_value=_json_resp({"error": {"status": 429, "code": "RATE_LIMITED"}, "results": []}))):
            kr = base.search_with_retry(KeenableProvider(), SearchRequest("q"))
            self.assertTrue(base.is_failure(kr))
            self.assertTrue(base.is_open("keenable"))
        pplx = PerplexityProvider()
        pplx._key = "k"
        with (patch.object(base, "_BREAKER", {}),
              patch("urllib.request.urlopen",
                    return_value=_json_resp({"status": 429, "error": {"code": "RATE_LIMITED"}, "choices": []}))):
            pr = base.search_with_retry(pplx, SearchRequest("q"))
            self.assertTrue(base.is_failure(pr))
            self.assertTrue(base.is_open("perplexity"))

        # 6) 中 4：三对象 max_results=3 补搜原题（batch=7）不挤掉第 3 个计划对象；单题官方答案限 1 条仍计 1/1
        slots = [
            Evidence(url="https://s1.example", title="s1", snippet="ok1", provider="p1", batch=1),
            Evidence(url="https://s2.example", title="s2", snippet="ok2", provider="p1", batch=2),
            Evidence(url="https://s3.example", title="s3", snippet="ok3", provider="p1", batch=3),
            Evidence(url="https://extra.example", title="ex", snippet="ok", provider="p2", batch=7),
        ]
        kept3 = dedupe(slots, max_items=3, preserve_batches=3)
        self.assertEqual({e.batch for e in kept3}, {1, 2, 3})

        # 7) 中 5：“Linux上如何安装 Docker” / “OpenAlex上搜索论文” 不命中 xAI；“X 上的讨论” 命中 xAI
        xai = XAIProvider()
        with (patch.object(base, "_BREAKER", {}),
              patch.object(router, "available", return_value=[xai])):
            self.assertIsNone(router.choose("Linux上如何安装 Docker", set(), SearchLevel.S2, SearchRequest("Linux上如何安装 Docker")))
            self.assertIsNone(router.choose("OpenAlex上搜索论文", set(), SearchLevel.S2, SearchRequest("OpenAlex上搜索论文")))
            self.assertEqual(router.choose("X 上的讨论", set(), SearchLevel.S2, SearchRequest("X 上的讨论")), "xai")

        # 8) 高 1 邻接：3000 层嵌套 JSON 缓存不抛 RecursionError
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"SEARCHBRAIN_CACHE_DIR": tmp, "SEARCHBRAIN_DISABLE_CACHE": "0"}):
                deep_json = "[" * 3000 + "]" * 3000
                k = cache._key("p", "deep", "auto", 8)
                (Path(tmp) / f"{k}.json").write_text(deep_json, encoding="utf-8")
                self.assertIsNone(cache.get("p", "deep", "auto", 8))
                cache._sweep_expired()
                self.assertTrue((Path(tmp) / f"{k}.json").exists())

    def test_round4_cited_answer_and_result_limit_stop_fruitless_followups(self) -> None:
        from searchbrain.providers.firecrawl import FirecrawlProvider
        from searchbrain.providers.glm import GLMProvider
        from searchbrain.providers.optional_web import BochaProvider, BraveSearchProvider, SerperProvider
        from searchbrain.providers.tavily import TavilyProvider

        # 1) 复现六真实适配器 + 三对象比较：max_results=3 计划槽占满后立即 result_limit 停机，不跑五次无效补搜，
        #    不泄露未留存 Tavily 答案；max_results=4 补 1 路 Bocha 后双源留存 sufficient_information。
        seq = {"n": 0}

        def _make_stub_search(pname: str, unit_cost: float, with_answer: bool = False):
            def _search(self_prov, req: SearchRequest) -> ProviderResult:
                seq["n"] += 1
                idx = seq["n"]
                ans = f"EXCLUSIVE_{pname}_{req.query}" if with_answer else None
                return ProviderResult(
                    provider=pname, query=req.query, answer=ans,
                    estimated_cost=unit_cost,
                    items=[SearchItem(
                        title=f"{req.query} {pname}",
                        url=f"https://{pname}.example/{idx}",
                        snippet=f"Detailed comparison notes for {req.query} from {pname}.",
                    )],
                )
            return _search

        serper = SerperProvider(); serper._key = "k"
        bocha = BochaProvider(); bocha._key = "k"
        glm = GLMProvider(); glm._key = "k"
        brave = BraveSearchProvider(); brave._key = "k"
        tavily = TavilyProvider(); tavily._key = "k"
        firecrawl = FirecrawlProvider(); firecrawl._key = "k"
        real_provs = {
            "serper": serper, "bocha": bocha, "glm": glm,
            "brave": brave, "tavily": tavily, "firecrawl": firecrawl,
        }
        q = "比较 Tavily、Exa、Firecrawl 的优缺点"
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", real_provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator, "lookup_official_release", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.object(SerperProvider, "search", _make_stub_search("serper", 0.001)),
              patch.object(BochaProvider, "search", _make_stub_search("bocha", 0.001)),
              patch.object(GLMProvider, "search", _make_stub_search("glm", 0.001)),
              patch.object(BraveSearchProvider, "search", _make_stub_search("brave", 0.003)),
              patch.object(TavilyProvider, "search", _make_stub_search("tavily", 0.005, with_answer=True)),
              patch.object(FirecrawlProvider, "search", _make_stub_search("firecrawl", 0.005)),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0", "SEARCHBRAIN_PARALLEL_PLAN": "0"})):
            r3 = orchestrator.search(SearchRequest(
                q, mode=SearchMode.QUALITY, max_results=3, max_cost=0.03, require_citations=True))
            r4 = orchestrator.search(SearchRequest(
                q, mode=SearchMode.QUALITY, max_results=4, max_cost=0.03, require_citations=True))

        self.assertEqual(r3.trace.queries, 3)
        self.assertEqual(r3.trace.covered_subqueries, 3)
        self.assertEqual(r3.trace.stop_reason, "result_limit")
        self.assertIsNone(r3.answer)
        self.assertAlmostEqual(r3.trace.estimated_cost, 0.003, places=6)

        self.assertEqual(r4.trace.queries, 4)
        self.assertEqual(r4.trace.covered_subqueries, 3)
        self.assertEqual(r4.trace.stop_reason, "sufficient_information")
        self.assertTrue(r4.cross_validated)
        self.assertAlmostEqual(r4.trace.estimated_cost, 0.004, places=6)

        # 1b) 第五轮回归：Serper 三次分别返回 2、1、1 条且 max_results=4 时，
        #     保底 3 个计划槽后，剩余第 4 个名额必须优先分给补搜的 Bocha（而非 Serper 自己的多余条），
        #     4 次/$0.004/双源/3/3 覆盖即 sufficient_information，绝不连跑五路补搜耗尽预算。
        serper_calls = {"n": 0}

        def _serper_211(self_prov, req: SearchRequest) -> ProviderResult:
            serper_calls["n"] += 1
            count = 2 if serper_calls["n"] == 1 else 1
            items = []
            for k in range(count):
                seq["n"] += 1
                items.append(SearchItem(
                    title=f"{req.query} serper #{k}",
                    url=f"https://serper.example/r5-{seq['n']}",
                    snippet=f"Detailed comparison notes for {req.query} from serper #{k}.",
                ))
            return ProviderResult(
                provider="serper", query=req.query, estimated_cost=0.001, items=items,
            )

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", real_provs),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator, "lookup_official_release", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.object(SerperProvider, "search", _serper_211),
              patch.object(BochaProvider, "search", _make_stub_search("bocha", 0.001)),
              patch.object(GLMProvider, "search", _make_stub_search("glm", 0.001)),
              patch.object(BraveSearchProvider, "search", _make_stub_search("brave", 0.003)),
              patch.object(TavilyProvider, "search", _make_stub_search("tavily", 0.005, with_answer=True)),
              patch.object(FirecrawlProvider, "search", _make_stub_search("firecrawl", 0.005)),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0", "SEARCHBRAIN_PARALLEL_PLAN": "0"})):
            r4_211 = orchestrator.search(SearchRequest(
                q, mode=SearchMode.QUALITY, max_results=4, max_cost=0.03, require_citations=True))
        self.assertEqual(r4_211.trace.queries, 4)
        self.assertEqual(r4_211.trace.covered_subqueries, 3)
        self.assertEqual(r4_211.trace.stop_reason, "sufficient_information")
        self.assertTrue(r4_211.cross_validated)
        self.assertEqual({e.provider for e in r4_211.results}, {"serper", "bocha"})
        self.assertAlmostEqual(r4_211.trace.estimated_cost, 0.004, places=6)
        self.assertIsNone(r4_211.answer)

        # 同时验证 dedupe 归一化 exa/exa_mcp：保底槽全为 exa 时，剩余名额优先给真正独立来源 bocha 而非 exa_mcp
        from searchbrain.evidence import dedupe, evidence_sources
        kept_norm = dedupe([
            Evidence(url="https://exa.example/1", title="a", snippet="ok", provider="exa", batch=1),
            Evidence(url="https://exa.example/2", title="b", snippet="ok", provider="exa", batch=2),
            Evidence(url="https://exa.example/3", title="c", snippet="ok", provider="exa", batch=3),
            Evidence(url="https://exm.example/4", title="d", snippet="ok", provider="exa_mcp", batch=1),
            Evidence(url="https://boc.example/5", title="e", snippet="ok", provider="bocha", batch=7),
        ], max_items=4, preserve_batches=3)
        self.assertEqual(evidence_sources(kept_norm), {"exa", "bocha"})
        self.assertEqual({e.batch for e in kept_norm if 1 <= e.batch <= 3}, {1, 2, 3})

        # 2) 单渠道 Tavily + max_results=2：既不跑第 3 个必裁槽位，且即便同渠道多次调用有某次 URL 被裁，
        #    被裁那次调用的独有答案也不进入 answer 或抬高 confidence。
        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"tavily": tavily}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator, "lookup_official_release", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.object(TavilyProvider, "search", _make_stub_search("tavily", 0.005, with_answer=True)),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0", "SEARCHBRAIN_PARALLEL_PLAN": "0"})):
            rt = orchestrator.search(SearchRequest(
                q, mode=SearchMode.QUALITY, max_results=2, require_citations=True))
        self.assertEqual(rt.trace.queries, 2)
        self.assertEqual(rt.trace.stop_reason, "result_limit")
        self.assertEqual(len(rt.sources), 2)
        self.assertIsNotNone(rt.answer)
        self.assertNotIn("Firecrawl", rt.answer)

        # 同渠道不同调用：same_p 第一次调用留存 URL1（无答案），same_p 第二次调用返回高度相关答案+URL3，
        # other_p 第三次调用返 URL4 使 max_results=2 只保留 [URL1(same_p#0), URL4(other_p#2)]，
        # 裁掉 same_p#1 的 URL3；虽然 same_p 仍在最终来源里，但 same_p#1 的答案与置信度加分都不得采纳！
        call_n = {"i": 0}
        class _SameProvTwoCalls(base.SearchProvider):
            name = "same_p"
            capabilities = {"search_web", "global", "zh", "free", "cheap"}
            billing = "free"
            cost_level = "low"
            latency_class = "fast"

            def search(self, req: SearchRequest) -> ProviderResult:
                call_n["i"] += 1
                if call_n["i"] == 1:
                    return ProviderResult(self.name, req.query, items=[
                        SearchItem("unrelated alpha", "https://same.example/1", snippet="unrelated alpha"),
                        SearchItem("unrelated beta", "https://same.example/2", snippet="unrelated beta"),
                    ])
                return ProviderResult(
                    self.name, req.query,
                    answer="Rust borrow checker rules and lifetime elision guide",
                    items=[SearchItem("unrelated gamma", "https://same.example/3", snippet="gamma")],
                )

        class _OtherProv(_SameProvTwoCalls):
            name = "other_p"

            def search(self, req: SearchRequest) -> ProviderResult:
                return ProviderResult(self.name, req.query, items=[
                    SearchItem("unrelated delta", "https://other.example/4", snippet="unrelated delta"),
                ])

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"same_p": _SameProvTwoCalls(), "other_p": _OtherProv()}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator, "lookup_official_release", return_value=None),
              patch.object(orchestrator, "choose", side_effect=["same_p", "same_p", "other_p", None]),
              patch.object(orchestrator, "plan", return_value=[SubQuery("Rust borrow checker")]),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0", "SEARCHBRAIN_PARALLEL_PLAN": "0"})):
            r_evicted = orchestrator.search(SearchRequest(
                "Rust borrow checker", mode=SearchMode.DEEP, max_results=2,
                require_citations=True, max_queries=4))
        self.assertEqual(call_n["i"], 2)
        self.assertEqual(set(r_evicted.sources), {"https://same.example/1", "https://other.example/4"})
        self.assertIsNone(r_evicted.answer)
        self.assertLessEqual(r_evicted.confidence, 0.45)
        self.assertEqual(r_evicted.trace.stop_reason, "result_limit")

        # 3) max_results=1 时首源仅返壳页不得提前 result_limit，需换二源替掉壳页后再停
        class _ThinOnly(base.SearchProvider):
            name = "thin_only"
            capabilities = {"search_web", "global", "zh", "free", "cheap"}
            billing = "free"
            cost_level = "low"
            latency_class = "fast"

            def search(self, req: SearchRequest) -> ProviderResult:
                return ProviderResult(self.name, req.query, answer="guessed", items=[
                    SearchItem("Access denied", "https://thin.example/only", snippet="Please enable JavaScript")
                ])

        class _RealOne(_ThinOnly):
            name = "real_one"

            def search(self, req: SearchRequest) -> ProviderResult:
                return ProviderResult(self.name, req.query, items=[
                    SearchItem("Real Docs", "https://real.example/doc", snippet="Complete documentation content.")
                ])

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "_PROVIDERS", {"thin_only": _ThinOnly(), "real_one": _RealOne()}),
              patch.object(orchestrator, "_loaded", True),
              patch.object(orchestrator, "_jev_rerank", return_value=None),
              patch.object(orchestrator, "detect_gap_with_model", return_value=None),
              patch.object(orchestrator, "lookup_official_release", return_value=None),
              patch.object(orchestrator._cache, "get", return_value=None),
              patch.object(orchestrator._cache, "put"),
              patch.object(orchestrator._usage, "record"),
              patch.dict(os.environ, {"SEARCHBRAIN_SYNTH": "0", "SEARCHBRAIN_PARALLEL_PLAN": "0"})):
            r1 = orchestrator.search(SearchRequest(
                "比较某工具特性", mode=SearchMode.QUALITY, max_results=1, require_citations=True))
        self.assertEqual(r1.sources, ["https://real.example/doc"])
        self.assertEqual(r1.trace.stop_reason, "result_limit")

    def test_round4_atomic_timeout_and_late_503_single_settlement(self) -> None:
        # 1) 正向竞态（复现 Astra 受控调度）：工作线程完成 sanitize_result 返回 503 后、写熔断前被暂停，
        #    外层硬超时先返回并记账 1 次；再放行工作线程后，同一次 503 绝不重复记账（fails 保持 1 而非 2）。
        class _Fail503(base.SearchProvider):
            name = "race_503"
            capabilities = {"search_web", "global", "zh", "free", "cheap"}
            billing = "free"
            cost_level = "low"
            latency_class = "fast"

            def search(self, req: SearchRequest) -> ProviderResult:
                return ProviderResult(self.name, req.query, raw_metadata={"error": "HTTP 503"})

        p = _Fail503()
        paused = threading.Event()
        release = threading.Event()
        worker_done = threading.Event()
        orig_error_of = base.error_of

        def _hooked_error_of(res: ProviderResult) -> str:
            if res.provider == "race_503" and not paused.is_set():
                paused.set()
                release.wait(timeout=3.0)
            return orig_error_of(res)

        with (patch.object(base, "_BREAKER", {}),
              patch.object(base, "error_of", side_effect=_hooked_error_of)):
            res = orchestrator._call_with_hard_deadline(
                p, SearchRequest("q"), time.monotonic() + 0.08, p.name)
            self.assertTrue(paused.wait(timeout=1.0))
            self.assertEqual(res.raw_metadata.get("error"), "provider hard timeout")
            self.assertEqual(base._BREAKER["race_503"]["fails"], 1)
            release.set()
            # 等工作线程走完剩余路径，确认未二次记账
            time.sleep(0.15)
            self.assertEqual(base._BREAKER["race_503"]["fails"], 1)
            # 再来一次真实 503：fails 从 1 变 2，仍未触发 3 次熔断
            base.search_with_retry(p, SearchRequest("q"))
            self.assertEqual(base._BREAKER["race_503"]["fails"], 2)
            self.assertFalse(base.is_open("race_503"))

        # 2) 反向竞态：工作线程已写完 503 熔断（fails=1），但在通知主线程 done.set() 前延迟触发外层硬超时，
        #    外层硬超时见到 guard.completed=True 不得再叠加一次失败（fails 保持 1）。
        orig_swr = base.search_with_retry
        settled_evt = threading.Event()

        def _slow_after_swr(prov, req):
            out = orig_swr(prov, req)
            settled_evt.set()
            time.sleep(0.25)
            worker_done.set()
            return out

        with (patch.object(base, "_BREAKER", {}),
              patch.object(orchestrator, "search_with_retry", side_effect=_slow_after_swr)):
            res2 = orchestrator._call_with_hard_deadline(
                p, SearchRequest("q"), time.monotonic() + 0.08, p.name)
            self.assertTrue(settled_evt.wait(timeout=1.0))
            self.assertEqual(res2.raw_metadata.get("error"), "provider hard timeout")
            self.assertTrue(worker_done.wait(timeout=1.0))
            self.assertEqual(base._BREAKER["race_503"]["fails"], 1)
            self.assertFalse(base.is_open("race_503"))


if __name__ == "__main__":
    unittest.main()
