"""DeepSeek Search Provider（官方 /v1/tools/search 结构化 SERP）。

与 providers/deepseek.py（/responses + web_search，模型决定搜不搜、
只回答案文本、无 URL）不同：这是原始 JSON 搜索接口，由 DeepSeek
自研搜索引擎提供支持，确定性返回 title/url/snippet/summary/content
+ rerank_score/authority/date，适合直接进证据层。

实测（2026-10-19，直调）：中文/英文官方文档题 360~520ms；
site:/lang:/after:/before: 均生效；score>=1.5 为优质结果。

计费：每 1,000 次成功请求 ¥5（≈$0.0007/次）；HTTP 200 但 results
为空不计费，失败不计费。count 只控条数不影响单价，上限 50。
限速：Search 与 Fetch 各 QPS=5（账号粒度），429 按 breaker 冷却，
本 Provider 非幂等（retry_safe=False），不自动重发。
"""
from __future__ import annotations

import datetime as _dt
import json
import urllib.error
import urllib.request

from ..config import get_key
from ..models import ProviderResult, SearchItem, SearchRequest
from ..timing import timeout
from .base import SearchProvider
from .keyless_specialists import _embedded_error

_SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
_FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"

# 单次最多取 10 条：summary 单条 600~800 字（实测可达 4000 字），
# 取太多会把单次搜索的 token 放大 10 倍；API 上限 50。
_MAX_COUNT = 10
# ¥5/千次成功请求 ≈ $0.0007/次（美元估算口径与其它 Provider 对齐）
_COST_PER_SUCCESS = 0.0007
# rerank_score 0~3 分，>=1.5 为优质结果（官方口径）；归一化到 0~1 进 relevance。
_RERANK_MAX = 3.0
_ANSWER_MIN_RERANK = 1.5


def build_query(request: SearchRequest) -> str:
    """把 SearchRequest 映射为 Search API 的 query 语法。

    domains → site:（多站点按文档用 OR 连接）；
    exclude_domains → -site:；freshness_days → after:YYYY-MM-DD。
    """
    parts = [request.query]
    if request.domains:
        parts.append(" ".join(
            f"{'OR ' if i else ''}site:{d}"
            for i, d in enumerate(request.domains)))
    for d in request.exclude_domains:
        parts.append(f"-site:{d}")
    if request.freshness_days:
        day = (_dt.datetime.now(_dt.timezone.utc)
               - _dt.timedelta(days=request.freshness_days))
        parts.append(f"after:{day.strftime('%Y-%m-%d')}")
    return " ".join(parts)


class DeepSeekSearchProvider(SearchProvider):
    name = "deepseek_search"
    capabilities = {"search_web", "research", "zh", "global", "cheap",
                    "answer_with_citations"}
    # answer_with_citations：2026-10-24 实测确认——/v1/tools/search 每条结果
    # 自带 summary，且取 rerank 最高那条作为 answer 返回，同时给出全部 URL，
    # 完全满足"答案 + 可引用来源"。不挂这个 tag 时，"体验/口碑"类查询
    # （cap=answer_with_citations）只能落到 12s 的模型型源上。
    cost_level = "low"
    billing = "per_search"      # ¥5/千次成功请求
    latency_class = "fast"      # 实测 360~660ms
    evidence_mode = "urls"
    estimated_unit_cost = _COST_PER_SUCCESS

    def __init__(self):
        self._key = get_key("DEEPSEEK_API_KEY")

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        body = {
            "query": build_query(request)[:512],
            "count": max(1, min(request.max_results or 10, _MAX_COUNT)),
            "need_content": False,  # summary 已够模型阅读；正文走 fetch 闭环按需取
        }
        req = urllib.request.Request(
            _SEARCH_URL, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout(8)) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode()[:200]
            except Exception:
                detail = ""
            return ProviderResult(
                provider=self.name, query=request.query,
                raw_metadata={"error": f"HTTP {exc.code} {detail}".strip()})
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        results = data.get("results") or []
        if not results:
            # 正常结束但无匹配：按计费口径不收费，cost=0，且不算失败
            return ProviderResult(provider=self.name, query=request.query,
                                  estimated_cost=0.0)
        items: list[SearchItem] = []
        summaries: dict[str, str] = {}
        best_answer: str | None = None
        for r_ in results:
            url = r_.get("url") or ""
            if not url:
                continue
            rerank = float(r_.get("rerank_score") or 0.0)
            items.append(SearchItem(
                title=r_.get("title") or url,
                url=url,
                snippet=r_.get("snippet") or "",
                source=self.name,
                published_at=r_.get("date"),
                score=min(1.0, max(0.0, rerank / _RERANK_MAX)),
            ))
            summary = r_.get("summary") or ""
            if summary:
                summaries[url] = summary
            if (best_answer is None and summary
                    and rerank >= _ANSWER_MIN_RERANK):
                best_answer = summary
        return ProviderResult(
            provider=self.name, query=request.query,
            items=items[:request.max_results],
            answer=best_answer,
            estimated_cost=_COST_PER_SUCCESS,
            raw_metadata={"summaries": summaries,
                          "total": len(results)})


def fetch_markdown(url: str, max_chars: int = 4000) -> tuple[str, str]:
    """经 DeepSeek Fetch API 抓单页，返回 (title, markdown正文)。

    失败返回 ("", "")。供 fetch_local 远端链路调用；与 search 共用 Key，
    同样 ¥5/千次成功请求、成功才计费、QPS=5 独立额度。
    """
    key = get_key("DEEPSEEK_API_KEY")
    if not key or not url.startswith(("http://", "https://")):
        return "", ""
    req = urllib.request.Request(
        _FETCH_URL, data=json.dumps({"url": url}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout(10)) as r:
            data = json.loads(r.read().decode())
    except Exception:
        return "", ""
    content = (data.get("content") or "").strip()
    if len(content) < 100:
        return "", ""
    return data.get("title") or "", content[:max_chars]
