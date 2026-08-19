"""豆包 Provider（火山方舟联网内容插件，模型自动搜，中文/全球都可用）。

实测：doubao-seed-2-1-pro-260628 + responses + web_search tool 真实触发搜索，
返回带引用的完整回答。免费 2 万次/月（联网内容插件）。
注意：模型自动判断是否搜索（B 类），耗时较长（约 30-70s），适合深度/补充。
"""
from __future__ import annotations

import json
import urllib.request

from ..config import get_key
from ..models import ProviderResult, SearchItem, SearchRequest
from .base import SearchProvider

_URL = "https://ark.cn-beijing.volces.com/api/v3/responses"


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
        req = urllib.request.Request(
            _URL, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode())
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)})
        # 提取 web_search_call（是否触发搜索）、最终回答、引用条目和 token 消耗。
        # 引用条目来自 message content 的 annotations（url_citation，同 OpenAI 格式）：
        # 火山方舟联网插件返回真实引用，提取后能进入证据层（不再只是 answer-only）。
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
        usage = data.get("usage", {})
        tokens = usage.get("total_tokens", 0)
        return ProviderResult(provider=self.name, query=request.query,
                              items=items[:request.max_results],
                              answer=text or None,
                              raw_metadata={"searched": searched,
                                            "tokens": tokens},
                              estimated_cost=0.005)