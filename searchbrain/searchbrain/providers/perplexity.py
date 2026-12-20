"""Perplexity Provider（经 OpenRouter，问答式搜索，国外强，带引用）。

实测：sonar 3s / sonar-pro 4.4s / sonar-pro-search 16s，补智谱国外盲区。
成本：走 OpenRouter 按 token 现金结算；2026-10-24 实测一次 sonar 查询
      usage.cost ≈ $0.005（原先按 $1/1M 估算成 $0.0004，低估了 10 倍）。
"""
from __future__ import annotations

import json
import os
import urllib.request

from ..config import get_key
from ..models import ProviderResult, SearchItem, SearchRequest
from ..timing import timeout
from .base import SearchProvider, _safe_float
from .keyless_specialists import _embedded_error

_URL = "https://openrouter.ai/api/v1/chat/completions"
_DEFAULT_MODEL = "perplexity/sonar"  # 轻量均衡


def _search_timeout() -> float:
    """单次等待上限（秒），SEARCHBRAIN_PERPLEXITY_TIMEOUT_S 可覆盖。

    实测 sonar 3s、sonar-pro 4.4s，原来硬编码 60s —— 卡一次等于白等一分钟。
    """
    try:
        v = float(os.environ.get("SEARCHBRAIN_PERPLEXITY_TIMEOUT_S", "20"))
    except ValueError:
        return 20.0
    return v if 5.0 <= v <= 120.0 else 20.0


class PerplexityProvider(SearchProvider):
    name = "perplexity"
    capabilities = {"search_web", "research", "answer_with_citations", "global", "cheap"}
    # 2026-10-24 用户口径：走 OpenRouter 这条渠道（香港中转）是按 token 现金结算，
    # 是"真花钱"的那一类；额度型源（anysearch/tavily/firecrawl/ddg/方舟免费 token）
    # 都在已付款额度内，边际成本≈0。因此这里不写 low，记 high：
    # 成本分降为 0，同分时也让额度型排在前面，只在别的源都用尽时才出场。
    cost_level = "high"
    # 但"贵"不等于"禁用"：深度档（S3/S4 = 多源研究/重要问题）按原成本档参与，
    # 该出声就出声；只有随手查（S1/S2）才让额度源先上。
    cost_level_deep = "low"
    billing = "per_search"      # 按 token，现金
    latency_class = "medium"    # 实测 4.2s
    # 2026-10-24：OpenRouter 把 Sonar 的引用归一化到 message.annotations
    # （type=url_citation，带 url/title，实测一次 13~34 条），可以正常进证据层
    # 做引用与多源交叉验证。原先当成 answer_only（-4 分、永远末位），是适配层
    # 没解析，不是能力缺失。
    evidence_mode = "urls"
    estimated_unit_cost = 0.005

    def __init__(self, model: str | None = None):
        self._model = model or _DEFAULT_MODEL
        self._key = get_key("OPENROUTER_API_KEY")

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        body = {
            "model": self._model,
            "messages": [{"role": "user", "content": request.query}],
            "max_tokens": 800,
        }
        req = urllib.request.Request(
            _URL, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout(_search_timeout())) as r:
                data = json.loads(r.read().decode())
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "missing choices in OpenRouter response"})
        message = choices[0].get("message") or {}
        raw_content = message.get("content", "")
        if isinstance(raw_content, str):
            content = raw_content
        elif isinstance(raw_content, list):
            content = "\n".join(
                c.get("text", "") for c in raw_content
                if isinstance(c, dict) and isinstance(c.get("text"), str)
            ).strip()
        else:
            content = ""
        # 引用：annotations 里是 url_citation（OpenRouter 归一化后的形态），
        # 有 URL 就能进证据层；顺带去重（同域名多段锚点常见）。
        items: list[SearchItem] = []
        seen: set[str] = set()
        for ann in message.get("annotations") or []:
            if not isinstance(ann, dict):
                continue
            uc = ann.get("url_citation") or {}
            url = uc.get("url") or ""
            if not url or url in seen:
                continue
            seen.add(url)
            items.append(SearchItem(title=uc.get("title") or url, url=url,
                                    snippet="", source=self.name))
            if len(items) >= (request.max_results or 10):
                break
        usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
        cost = _safe_float(usage.get("cost"), 0.0)
        if cost <= 0:
            tokens = _safe_float(usage.get("total_tokens"), 0.0) or ((len(content) // 4) + 600)
            cost = tokens / 1_000_000 * 1.0
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, answer=content,
                              raw_metadata=usage, estimated_cost=cost)
