"""Provider 统一注册：有 key 的注册收费源；免 key 源始终注册；OpenAI 凭据可解析才注册。"""
from __future__ import annotations

from ..config import get_key, openai_auth_usable, resolve_openai_auth
from .base import register
from .glm import GLMProvider
from .exa import ExaProvider
from .perplexity import PerplexityProvider
from .firecrawl import FirecrawlProvider
from .deepseek import DeepSeekProvider
from .deepseek_search import DeepSeekSearchProvider
from .tavily import TavilyProvider
from .anysearch import AnySearchProvider
from .doubao import VolcProvider
from .ddg import DuckDuckGoProvider
from .gnews import GoogleNewsProvider
from .keyless_specialists import (GitHubSearchProvider, HackerNewsProvider,
                                  OpenAlexProvider, WikipediaProvider)
from .keyless_web import KeenableProvider, ParallelProvider
from .openai import OpenAIProvider
from .optional_web import (BochaProvider, BraveSearchProvider, SearXNGProvider,
                           SerperProvider, XAIProvider)


def load_providers() -> None:
    """按可用 key / 可解析凭据注册 Provider。重复调用安全（覆盖同 name）。"""
    if get_key("ZHIPU_API_KEY"):
        register(GLMProvider())
    # 已配 Key 时保留原 exa 路径，另外提供免 Key 的托管 MCP。
    exa = ExaProvider()
    register(exa)
    if exa.billing == "per_search":
        register(ExaProvider(public_only=True))
    if get_key("OPENROUTER_API_KEY"):
        register(PerplexityProvider())
    if get_key("FIRECRAWL_API_KEY"):
        register(FirecrawlProvider())
    if get_key("DEEPSEEK_API_KEY"):
        register(DeepSeekProvider())
        # 官方结构化搜索（/v1/tools/search，SERP 进证据层；同 Key，成功才计费）
        register(DeepSeekSearchProvider())
    if get_key("TAVILY_API_KEY"):
        register(TavilyProvider())
    if get_key("ANYSEARCH_API_KEY"):
        register(AnySearchProvider())
    if get_key("ARK_API_KEY"):
        # 豆包（Doubao-Seed-2.1-pro，每日免费 token 或按量）
        register(VolcProvider(
            name="doubao", model_env="DOUBAO_MODEL",
            capabilities={"search_web", "research", "answer_with_citations",
                          "zh", "global"}, cost_level="medium"))
        # DeepSeek-V4-Flash（方舟托管，同样支持联网，每日免费 token）
        if get_key("DEEPSEEK_VOLC_MODEL"):
            register(VolcProvider(
                name="deepseek_volc", model_env="DEEPSEEK_VOLC_MODEL",
                capabilities={"search_web", "research", "answer_with_citations",
                              "zh", "global", "cheap", "free"}, cost_level="low"))
    if get_key("BRAVE_API_KEY"):
        register(BraveSearchProvider())
    if get_key("SERPER_API_KEY"):
        register(SerperProvider())
    if get_key("BOCHA_API_KEY"):
        register(BochaProvider())
    if get_key("SEARCHBRAIN_SEARXNG_URL"):
        register(SearXNGProvider())
    if get_key("XAI_API_KEY"):
        register(XAIProvider())
    register(KeenableProvider())
    register(ParallelProvider())
    register(HackerNewsProvider())
    register(GitHubSearchProvider())
    register(OpenAlexProvider())
    register(WikipediaProvider())
    # DuckDuckGo：keyless 免费英文兜底（始终可用）
    register(DuckDuckGoProvider())
    # Google News RSS：keyless 多语本地新闻源（pt-BR / es-419 / zh-CN / en-US）。
    # 补"中文关键词搜不到葡语本地报道"的盲区，2026-10-24 加。
    register(GoogleNewsProvider())
    # OpenAI：本机已登录 OpenAI 会话或 API Key；隔离畸形凭据异常，避免影响其他源注册。
    try:
        if openai_auth_usable():
            register(OpenAIProvider())
    except Exception:
        pass
