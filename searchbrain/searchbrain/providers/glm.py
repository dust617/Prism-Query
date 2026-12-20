"""智谱 GLM Web Search Provider（独立 Raw Search，中文强）。

实测：0.6-1.6s，返回结构化结果，支持 search_std/search_pro 引擎。
成本：search_std ¥0.01、search_pro ¥0.03/次（约 $0.004-0.005）。
"""
from __future__ import annotations

import json
import os
import urllib.request

from ..config import get_key
from ..models import ProviderResult, SearchItem, SearchRequest
from ..timing import timeout
from .base import SearchProvider
from .keyless_specialists import _embedded_error

_URL = "https://open.bigmodel.cn/api/paas/v4/web_search"
_HEADERS = {"Content-Type": "application/json"}


def _search_timeout() -> float:
    """单次搜索等待上限（秒），SEARCHBRAIN_GLM_TIMEOUT_S 可覆盖。

    2026-10-24：原来硬编码 30s，但实测 0.6~1.7s——一次卡住就等于白等 30s
    再换源（和 doubao 同一个坑）。取 10s：≥5 倍正常耗时，卡住的尽快交兜底。
    """
    try:
        v = float(os.environ.get("SEARCHBRAIN_GLM_TIMEOUT_S", "10"))
    except ValueError:
        return 10.0
    return v if 3.0 <= v <= 120.0 else 10.0


class GLMProvider(SearchProvider):
    name = "glm"
    capabilities = {"search_web", "research", "zh", "cheap"}
    cost_level = "low"
    billing = "per_search"      # search_std ¥0.01/次
    latency_class = "fast"      # 实测 0.8~1.7s（下限档）
    estimated_unit_cost = 0.0015
    # GLM 每次搜索都可能扣费；默认走较低成本的标准引擎。
    # 需要专业引擎时由环境变量或构造参数显式升级，避免自动路由隐式提高单次价格。
    _engine = "search_std"

    def __init__(self, engine: str | None = None):
        configured = os.environ.get("SEARCHBRAIN_GLM_ENGINE", "").strip()
        self._engine = engine or configured or self._engine
        self._key = get_key("ZHIPU_API_KEY")

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        body = {
            "search_query": request.query,
            "search_engine": self._engine,
            "search_model": "glm-4.7",
        }
        req = urllib.request.Request(
            _URL, data=json.dumps(body).encode(),
            headers={**_HEADERS, "Authorization": f"Bearer {self._key}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout(_search_timeout())) as r:
                data = json.loads(r.read().decode())
        except Exception as exc:  # 网络/限流等，向上带上下文
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        items = []
        for r_ in data.get("search_result", [])[: request.max_results]:
            items.append(SearchItem(
                title=r_.get("title", ""),
                url=r_.get("link", ""),
                snippet=r_.get("content", ""),
                source=self.name,
                published_at=r_.get("publish_date"),
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items,
                              raw_metadata={"search_intent": data.get("search_intent", [])},
                              estimated_cost=0.0015 if items else 0.0)
