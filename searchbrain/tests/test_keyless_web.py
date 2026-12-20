import io
import json
import unittest
from email.message import Message
from unittest.mock import patch
from urllib.error import HTTPError

from searchbrain.models import SearchLevel, SearchRequest
from searchbrain.providers import base
from searchbrain.providers.keyless_web import KeenableProvider, ParallelProvider
from searchbrain.router import choose


def response(data, sse=False):
    body = json.dumps(data).encode()
    if sse:
        body = b'event: message\r\ndata: {"method":"progress"}\r\n\r\ndata: ' + body + b"\r\n\r\n"
    stream = io.BytesIO(body)
    stream.headers = Message()
    stream.headers["Content-Type"] = "text/event-stream" if sse else "application/json"
    return stream


class KeylessWebTests(unittest.TestCase):
    def test_keenable_public_only(self):
        rows = [{"url": "javascript:bad"}, {"url": "https://example.org/",
                 "description": "摘要", "published_at": "2026-12-01"}, {"url": "https://other.org/"}]
        with patch("urllib.request.urlopen", return_value=response({"results": rows})) as send:
            result = KeenableProvider().search(SearchRequest("文档", max_results=1))
        req = send.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.keenable.ai/v1/search/public")
        self.assertEqual(set(map(str.lower, req.headers)), {"content-type", "x-keenable-title"})
        self.assertEqual(json.loads(req.data)["mode"], "pro")
        self.assertEqual(len(result.items), 1)
        self.assertEqual(result.items[0].snippet, "摘要")
        self.assertEqual(result.items[0].published_at, "2026-12-01")
        self.assertEqual(result.estimated_cost, 0)

    def test_parallel_sse_and_json(self):
        data = {"results": [{"url": "https://example.org/", "excerpts": ["one", "two"],
                             "publish_date": "2026-12-01"}]}
        for sse, payload in ((True, {"structuredContent": data}),
                             (False, {"content": [{"type": "text", "text": json.dumps(data)}]})):
            with patch("urllib.request.urlopen", return_value=response({"id": 1, "result": payload}, sse)) as send:
                result = ParallelProvider().search(SearchRequest("query"))
            req = send.call_args.args[0]
            self.assertEqual(req.full_url, "https://mcp.parallel.ai/mcp")
            self.assertEqual(set(map(str.lower, req.headers)),
                             {"content-type", "accept", "mcp-protocol-version"})
            self.assertEqual(json.loads(req.data)["params"]["name"], "web_search")
            self.assertEqual(result.items[0].snippet, "one\ntwo")
            self.assertEqual(result.items[0].published_at, "2026-12-01")
            self.assertEqual(result.estimated_cost, 0)

    def test_parallel_errors_do_not_become_evidence(self):
        for msg in ({"error": {"code": -1}}, {"result": {"isError": True}},
                    {"result": {"structuredContent": {"results": None}}}):
            with patch("urllib.request.urlopen", return_value=response(msg)):
                self.assertTrue(base.is_failure(ParallelProvider().search(SearchRequest("query"))))

    def test_rate_limit_skips_provider_until_reset(self):
        providers = [KeenableProvider(), ParallelProvider()]
        request = SearchRequest("garden plants")
        limited = HTTPError("https://example.org", 429, "limit", {"Retry-After": "60"}, None)
        with (patch.object(base, "_BREAKER", {}), patch("searchbrain.router.available", return_value=providers),
              patch("urllib.request.urlopen", side_effect=limited) as send,
              patch.object(base.time, "time", return_value=1000) as clock):
            self.assertTrue(base.is_failure(base.search_with_retry(providers[0], request)))
            send.assert_called_once()
            self.assertEqual(choose(request.query, set(), SearchLevel.S1, request), "parallel")
            clock.return_value = 1061
            self.assertEqual(choose(request.query, set(), SearchLevel.S1, request), "keenable")
