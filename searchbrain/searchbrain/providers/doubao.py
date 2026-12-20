"""豆包 Provider（火山方舟联网内容插件，模型自动搜，中文/全球都可用）。

实测：doubao-seed-2-1-pro-260628 + responses + web_search tool 真实触发搜索，
返回带引用的完整回答。免费 2 万次/月（联网内容插件）。
注意：模型自动判断是否搜索（B 类），耗时较长（约 30-70s），适合深度/补充。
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

_URL = "https://ark.cn-beijing.volces.com/api/v3/responses"


def _estimate_rate() -> float:
    """混合 token 费率（美元/1M token），仅用于成本量级估算，可用环境变量覆盖。"""
    try:
        v = float(os.environ.get("ARK_COST_PER_MTOK_USD", "1.0"))
        return v if v > 0 else 1.0
    except ValueError:
        return 1.0


def _search_timeout() -> float:
    """单次联网搜索等待上限（秒），环境变量 ARK_SEARCH_TIMEOUT_S 可覆盖。

    2026-10-24：硬编码 30s 的问题在于"一次卡住就吞掉整个 S3/S4 预算"——
    审计实测 doubao 偶发 30.1s read timeout（同一模型 1.8s 时也可能），
    一次失败等于 +30s 墙钟后还要换个 Provider 再搜一遍。
    关思考后正常耗时 8~14s，取 12s 作为默认：正常流量照过得，卡住的传到兜底。
    """
    try:
        v = float(os.environ.get("ARK_SEARCH_TIMEOUT_S", "12"))
    except ValueError:
        return 12.0
    return v if 3.0 <= v <= 120.0 else 12.0


class VolcProvider(SearchProvider):
    """火山方舟通用 Provider（responses + web_search 联网插件）。

    支持任意已开通的模型/推理接入点：
    - 豆包系列（Doubao-Seed-2.1-pro 等，每日免费 token 或按量）
    - 第三方模型（DeepSeek-V4-Flash 等，方舟上同样支持联网）
    均为模型绑定搜索（B 类），模型判断是否搜索，适合深度/补充。
    """

    def __init__(self, name: str, model_env: str,
                 capabilities: set[str] | None = None,
                 cost_level: str = "medium"):
        self.name = name
        self.capabilities = capabilities or {
            "search_web", "research", "answer_with_citations", "zh", "global"}
        self.cost_level = cost_level
        # 方舟模型 token 有每日免费量 → 额度型（额度内零边际成本）。
        self.billing = "quota"
        # 模型型联网搜索实测 9~16s，属慢源：浅层档位降权，只作深度补充。
        self.latency_class = "slow"
        self._key = get_key("ARK_API_KEY")
        self._model = get_key(model_env) or ""

    def search(self, request: SearchRequest) -> ProviderResult:
        if not self._key:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": "no key"})
        body = {
            "model": self._model,
            "input": request.query,
            "tools": [{"type": "web_search"}],
        }
        # 方舟推荐位模型（doubao-seed-2-1-*、deepseek-v4-1-*）都带"深度思考"能力，
        # 默认调用即开启思考：实测额外产生 200~380 reasoning tokens，多耗 4~12 秒，
        # 且可能一轮并发发多个关键词搜索（每个关键词各计一次联网插件费用）。
        # 搜索总结不需要长推理，默认收敛到 minimal；确需深度推理时设
        # ARK_SEARCH_REASONING=default（或具体档位）恢复默认。
        effort = os.environ.get("ARK_SEARCH_REASONING", "minimal").strip() or "minimal"
        if effort.lower() not in ("off", "none", "0", "false"):
            body["reasoning"] = {"effort": effort}
        req = urllib.request.Request(
            _URL, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"}, method="POST")
        try:
            # 模型型联网搜索的长超时会阻塞路由并诱发上层重复调用。
            # 2026-10-19 复测：关掉深度思考（reasoning.effort=minimal）后
            # doubao-seed-2-1-pro/260915 约 13.8s、deepseek-v4-1-flash 约 9s
            # （未关思考时分别是 24~75s / 9.3s）。
            # 2026-10-24：30s 改成可配（默认 12s，见 _search_timeout），
            # 超时即交下一 Provider 兜底，不再让一次调用吃掉整个搜索预算。
            with urllib.request.urlopen(req, timeout=timeout(_search_timeout())) as r:
                data = json.loads(r.read().decode())
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        searched = False
        text_parts: list[str] = []
        items = []
        seen: set[str] = set()
        for o in data.get("output", []):
            if o.get("type") == "web_search_call":
                searched = True
            elif o.get("type") == "message":
                msg_texts: list[str] = []
                for c in o.get("content") or []:
                    if not isinstance(c, dict):
                        continue
                    t = c.get("text")
                    if isinstance(t, str) and t.strip():
                        msg_texts.append(t)
                    for a in c.get("annotations") or []:
                        if isinstance(a, dict) and a.get("type") == "url_citation" \
                                and isinstance(a.get("url"), str):
                            u = a["url"]
                            if u not in seen:
                                seen.add(u)
                                items.append(SearchItem(
                                    title=str(a.get("title") or u), url=u,
                                    source=self.name))
                if msg_texts:
                    text_parts = msg_texts  # 保留最后一条 message 的文本块
        text = "\n".join(text_parts).strip()
        usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
        tokens = _safe_float(usage.get("total_tokens"), 0.0)
        rate = _estimate_rate()
        if not text and not items:
            cost = 0.0
        else:
            cost = round(tokens / 1_000_000 * rate, 6) if tokens > 0 else 0.005
        return ProviderResult(provider=self.name, query=request.query,
                              items=items[:request.max_results],
                              answer=text or None,
                              raw_metadata={"searched": searched,
                                            "tokens": tokens},
                              estimated_cost=cost)
