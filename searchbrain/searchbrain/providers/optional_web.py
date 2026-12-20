"""按需启用的增强搜索源：Brave / Serper / 博查(Bocha) / SearXNG / xAI(x_search)。

仅在对应环境变量配置后注册，未配置时零开销；全部在 SEARCHBRAIN_KEYLESS=1 时自动屏蔽。
任何上游 HTTP/超时/限流/HTTP 200 内嵌错误/格式错误一律返回 raw_metadata["error"]（成本归 0），
确保单源异常时立即熔断并自动切到其他可用渠道。
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from ..config import get_key
from ..models import ProviderResult, SearchItem, SearchRequest
from ..timing import timeout
from .base import SearchProvider
from .keyless_specialists import _embedded_error, _http_error_meta, _join_bounded

_UA = "SearchBrain/0.2 (+https://github.com/dust617/Prism-Query)"
_ZH = re.compile(r"[\u4e00-\u9fff]")


def _query_with_sites(request: SearchRequest, max_len: int = 400) -> str:
    """保留查询主题，按完整过滤项拼接 site:/-site:（超长域列表交由末端 filter_items 完整校验）。"""
    tokens: list[str] = []
    if request.domains and "site:" not in request.query.lower():
        if len(request.domains) == 1:
            tokens.append(f"site:{request.domains[0]}")
        else:
            or_expr = "(" + " OR ".join(f"site:{d}" for d in request.domains) + ")"
            if len(or_expr) <= max_len // 2:
                tokens.append(or_expr)
    for d in request.exclude_domains:
        tokens.append(f"-site:{d}")
    return _join_bounded(request.query, tokens, max_len)


class BraveSearchProvider(SearchProvider):
    """Brave Search API（独立网页索引，支持真多源独立交叉验证）。"""
    name = "brave"
    capabilities = {"search_web", "global", "news", "cheap"}
    cost_level = "low"
    billing = "quota"
    latency_class = "fast"
    estimated_unit_cost = 0.005

    def __init__(self):
        self._key = get_key("BRAVE_API_KEY")

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        params: dict[str, str] = {
            "q": _query_with_sites(request, 400),
            "count": str(max(1, min(request.max_results, 20))),
        }
        if request.freshness_days:
            d = request.freshness_days
            params["freshness"] = "pd" if d <= 1 else "pw" if d <= 7 else "pm" if d <= 31 else "py"
        url = f"https://api.search.brave.com/res/v1/web/search?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={
            "Accept": "application/json",
            "X-Subscription-Token": self._key,
            "User-Agent": _UA,
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout(8)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        rows = ((data.get("web") or {}).get("results") or [])[:request.max_results]
        items: list[SearchItem] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_u = row.get("url")
            if not isinstance(raw_u, str):
                continue
            u = raw_u.strip()
            if not u.startswith(("http://", "https://")):
                continue
            extra = row.get("extra_snippets") or []
            desc = str(row.get("description") or "").strip()
            if isinstance(extra, list) and extra:
                desc = (desc + "\n" + "\n".join(str(x) for x in extra[:2])).strip()
            pub = row.get("page_age") or row.get("age")
            items.append(SearchItem(
                title=str(row.get("title") or u), url=u, snippet=desc[:800],
                source=self.name, published_at=pub if isinstance(pub, str) else None,
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.005 if items else 0.0)


class SerperProvider(SearchProvider):
    """Serper.dev（低延迟 Google SERP JSON，支持 gl/hl 与时间过滤）。"""
    name = "serper"
    capabilities = {"search_web", "zh", "pt", "es", "global", "news", "cheap"}
    cost_level = "low"
    billing = "quota"
    latency_class = "fast"
    estimated_unit_cost = 0.001

    def __init__(self):
        self._key = get_key("SERPER_API_KEY")

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        body: dict = {
            "q": _query_with_sites(request, 400),
            "num": max(1, min(request.max_results, 10)),
        }
        if _ZH.search(request.query):
            body["hl"] = "zh-cn"
        if request.freshness_days:
            d = request.freshness_days
            body["tbs"] = "qdr:d" if d <= 1 else "qdr:w" if d <= 7 else "qdr:m" if d <= 31 else "qdr:y"
        req = urllib.request.Request(
            "https://google.serper.dev/search",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-API-KEY": self._key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout(8)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        items: list[SearchItem] = []
        for row in (data.get("organic") or [])[:request.max_results]:
            if not isinstance(row, dict):
                continue
            raw_u = row.get("link")
            if not isinstance(raw_u, str):
                continue
            u = raw_u.strip()
            if not u.startswith(("http://", "https://")):
                continue
            pub = row.get("date")
            items.append(SearchItem(
                title=str(row.get("title") or u), url=u,
                snippet=str(row.get("snippet") or "")[:800], source=self.name,
                published_at=pub if isinstance(pub, str) else None,
            ))
        ans_box = data.get("answerBox") if isinstance(data.get("answerBox"), dict) else {}
        ans = ans_box.get("answer") or ans_box.get("snippet") or None
        ans_str = ans.strip() if isinstance(ans, str) and ans.strip() else None
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, answer=ans_str,
                              estimated_cost=0.001 if (items or ans_str) else 0.0)


class BochaProvider(SearchProvider):
    """博查 AI Search API（中文/国内生态友好，返回结构化摘要与日期）。"""
    name = "bocha"
    capabilities = {"search_web", "zh", "news", "cheap"}
    cost_level = "low"
    billing = "quota"
    latency_class = "fast"
    estimated_unit_cost = 0.001

    def __init__(self):
        self._key = get_key("BOCHA_API_KEY")

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        body: dict = {
            "query": _query_with_sites(request, 400),
            "summary": True,
            "count": max(1, min(request.max_results, 10)),
        }
        if request.freshness_days:
            d = request.freshness_days
            body["freshness"] = ("oneDay" if d <= 1 else "oneWeek" if d <= 7
                                 else "oneMonth" if d <= 31 else "oneYear")
        req = urllib.request.Request(
            "https://api.bochaai.com/v1/web-search",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout(8)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if not emb and isinstance(data, dict):
            code = data.get("code")
            if isinstance(code, int) and code not in (0, 200):
                msg = data.get("msg") or data.get("message") or f"code {code}"
                emb = f"HTTP {code} {msg}"[:240]
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        payload = data.get("data") if isinstance(data.get("data"), dict) else data
        pages = ((payload.get("webPages") or {}).get("value") or []) if isinstance(payload, dict) else []
        items: list[SearchItem] = []
        for row in pages[:request.max_results]:
            if not isinstance(row, dict):
                continue
            raw_u = row.get("url")
            if not isinstance(raw_u, str):
                continue
            u = raw_u.strip()
            if not u.startswith(("http://", "https://")):
                continue
            snip = str(row.get("summary") or row.get("snippet") or "").strip()
            pub = row.get("datePublished") or row.get("dateLastCrawled")
            items.append(SearchItem(
                title=str(row.get("name") or row.get("title") or u), url=u,
                snippet=snip[:800], source=self.name,
                published_at=pub if isinstance(pub, str) else None,
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.001 if items else 0.0)


class SearXNGProvider(SearchProvider):
    """自托管 SearXNG 实例（通过 SEARCHBRAIN_SEARXNG_URL 启用，免费无额度上限）。"""
    name = "searxng"
    capabilities = {"search_web", "zh", "global", "free", "cheap"}
    cost_level = "low"
    billing = "free"
    latency_class = "fast"

    def __init__(self, base_url: str | None = None):
        self._base = (base_url or get_key("SEARCHBRAIN_SEARXNG_URL") or "").rstrip("/")

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._base:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no searxng url"})
        params: dict[str, str] = {"q": _query_with_sites(request, 400), "format": "json"}
        if request.freshness_days:
            d = request.freshness_days
            params["time_range"] = "day" if d <= 1 else "week" if d <= 7 else "month" if d <= 31 else "year"
        url = f"{self._base}/search?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout(8)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        items: list[SearchItem] = []
        for row in (data.get("results") or [])[:request.max_results]:
            if not isinstance(row, dict):
                continue
            raw_u = row.get("url")
            if not isinstance(raw_u, str):
                continue
            u = raw_u.strip()
            if not u.startswith(("http://", "https://")):
                continue
            pub = row.get("publishedDate")
            items.append(SearchItem(
                title=str(row.get("title") or u), url=u,
                snippet=str(row.get("content") or "")[:800], source=self.name,
                published_at=pub if isinstance(pub, str) else None,
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.0)


class XAIProvider(SearchProvider):
    """xAI Grok Responses API（x_search 专项社媒/X 实时舆情源）。"""
    name = "xai"
    capabilities = {"search_web", "search_social", "answer_with_citations", "global"}
    cost_level = "high"
    cost_level_deep = "medium"
    billing = "per_search"
    latency_class = "medium"
    estimated_unit_cost = 0.005

    def __init__(self):
        self._key = get_key("XAI_API_KEY")
        self._model = os.environ.get("XAI_SEARCH_MODEL", "grok-4-1-fast").strip() or "grok-4-1-fast"

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        body = {
            "model": self._model,
            "input": [{"role": "user", "content": request.query}],
            "tools": [{"type": "x_search"}],
        }
        req = urllib.request.Request(
            "https://api.x.ai/v1/responses",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout(15)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        texts: list[str] = []
        items: list[SearchItem] = []
        seen: set[str] = set()
        for out in data.get("output") or []:
            if not isinstance(out, dict) or out.get("type") != "message":
                continue
            for c in out.get("content") or []:
                if not isinstance(c, dict):
                    continue
                if isinstance(c.get("text"), str) and c["text"].strip():
                    texts.append(c["text"].strip())
                for ann in c.get("annotations") or []:
                    if isinstance(ann, dict) and ann.get("type") == "url_citation":
                        raw_u = ann.get("url")
                        if not isinstance(raw_u, str):
                            continue
                        u = raw_u.strip()
                        if u.startswith(("http://", "https://")) and u not in seen:
                            seen.add(u)
                            items.append(SearchItem(
                                title=str(ann.get("title") or u), url=u, source=self.name))
        answer = "\n".join(texts).strip() or None
        if not answer and not items:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "xai returned empty response"})
        return ProviderResult(provider=self.name, query=request.query,
                              items=items[:request.max_results], answer=answer,
                              estimated_cost=0.005)
