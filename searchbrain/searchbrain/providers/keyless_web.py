"""Keenable 公共 API 和 Parallel 匿名 MCP；只使用免账户入口。"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from http.client import HTTPException
from urllib.parse import urlsplit

from ..models import ProviderResult, SearchItem, SearchRequest
from ..timing import timeout
from .base import SearchProvider
from .keyless_specialists import _embedded_error


class _UpstreamError(Exception):
    pass


class _PublicWebProvider(SearchProvider):
    capabilities = {"search_web", "global", "cheap", "free"}
    cost_level = "low"
    billing = "free"
    latency_class = "medium"

    def _request(self, request: SearchRequest) -> urllib.request.Request:
        raise NotImplementedError

    def _results(self, response) -> list:
        payload = json.load(response)
        emb = _embedded_error(payload)
        if emb:
            raise _UpstreamError(emb)
        return payload["results"]

    def search(self, request: SearchRequest) -> ProviderResult:
        result = ProviderResult(provider=self.name, query=request.query)
        try:
            with urllib.request.urlopen(self._request(request), timeout=timeout(8)) as response:
                rows = self._results(response)
            if not isinstance(rows, list):
                raise ValueError("invalid results")
            for row in rows:
                if len(result.items) >= request.max_results:
                    break
                if not isinstance(row, dict) or not isinstance(row.get("url"), str):
                    continue
                url = row["url"].strip()
                try:
                    parsed = urlsplit(url)
                    if parsed.scheme not in ("https", "http") or not parsed.hostname:
                        continue
                except ValueError:
                    continue
                snippet = row.get("snippet") or row.get("description") or ""
                if isinstance(row.get("excerpts"), list):
                    snippet = "\n".join(s for s in row["excerpts"] if isinstance(s, str))
                date = row.get("published_at") or row.get("publish_date")
                result.items.append(SearchItem(
                    title=str(row.get("title") or url), url=url, source=self.name,
                    snippet=str(snippet).strip()[:800],
                    published_at=date if isinstance(date, str) else None))
            if rows and not result.items:
                result.raw_metadata["error"] = "no valid web results"
        except urllib.error.HTTPError as exc:
            result.raw_metadata["error"] = f"HTTP {exc.code}"
            if exc.code == 429:
                wait = (exc.headers or {}).get("Retry-After", "")
                if wait.isdecimal() and len(wait) <= 6:
                    result.raw_metadata["retry_after_s"] = int(wait)
            exc.close()
        except _UpstreamError as exc:
            result.raw_metadata["error"] = str(exc)[:240]
        except (OSError, HTTPException) as exc:
            result.raw_metadata["error"] = str(exc)[:200] or type(exc).__name__
        except (KeyError, TypeError, ValueError):
            result.raw_metadata["error"] = "invalid search response"
        return result


class KeenableProvider(_PublicWebProvider):
    name = "keenable"
    latency_class = "fast"
    capabilities = _PublicWebProvider.capabilities | {"zh"}

    def _request(self, request: SearchRequest) -> urllib.request.Request:
        body = {"query": request.query, "mode": "pro",
                "max_results": min(request.max_results, 50), "snippet_max_length": 800}
        if request.domains and "site:" not in request.query.lower():
            if len(request.domains) == 1:
                body["site"] = request.domains[0]
            else:
                body["query"] += " " + " OR ".join(f"site:{d}" for d in request.domains)
        if request.exclude_domains:
            body["exclude_domains"] = request.exclude_domains
        if request.freshness_days:
            body["published_after"] = f"{request.freshness_days}d"
        return urllib.request.Request(
            "https://api.keenable.ai/v1/search/public", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Keenable-Title": "SearchBrain"})


class ParallelProvider(_PublicWebProvider):
    name = "parallel"

    def _request(self, request: SearchRequest) -> urllib.request.Request:
        # 匿名 web_search 固定使用 Fast；不带认证头，不启用付费模式。
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "web_search",
                           "arguments": {"objective": request.query,
                                         "search_queries": [request.query]}}}
        return urllib.request.Request(
            "https://mcp.parallel.ai/mcp", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream",
                     "MCP-Protocol-Version": "2025-06-18"})

    def _results(self, response) -> list:
        # SSE 收到本次调用的结果就返回，不等待长连接关闭。
        if response.headers.get_content_type() == "text/event-stream":
            for line in response:
                timeout(8)
                if line.startswith(b"data:"):
                    message = json.loads(line[5:])
                    if isinstance(message, dict) and message.get("id") == 1:
                        break
            else:
                raise ValueError("missing MCP result")
        else:
            message = json.load(response)
        if isinstance(message, dict):
            if "error" in message or (isinstance(message.get("result"), dict)
                                      and message["result"].get("isError")):
                details = str(message).lower()
                if "429" in details or "rate limit" in details or "too many requests" in details:
                    raise urllib.error.HTTPError("https://mcp.parallel.ai/mcp", 429, "rate limit", {}, None)
                raise ValueError("MCP tool error")
        result = message["result"]
        if not isinstance(result, dict) or result.get("isError"):
            raise ValueError("MCP tool error")
        structured = result.get("structuredContent")
        if isinstance(structured, dict) and "results" in structured:
            return structured["results"]
        for block in result["content"]:
            if isinstance(block, dict) and block.get("type") == "text":
                return json.loads(block["text"])["results"]
        raise ValueError("missing search results")
