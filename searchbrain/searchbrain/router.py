"""Provider Router：这次应该让谁搜？Best-fit first，Cost-aware。

流程：choose_capability() → choose_provider_for_capability()
"""
from __future__ import annotations

import os
import re

from .evidence import detect_locale_lang
from .models import SearchLevel, SearchRequest
from .policy import classify_intent
from .providers.base import available, is_open
from .trigger import is_time_sensitive

# Source Policy 的问题类型 → 需要的搜索能力
_INTENT_CAP = {
    "official": "search_web",
    "experience": "answer_with_citations",
    "social": "search_social",
    "news": "search_web",
    "technical": "search_code",
    "general": "search_web",
}

_COST_BONUS = {"low": 2, "medium": 1, "high": 0}
_LATENCY_PENALTY = {"fast": 1, "medium": 0, "slow": -6}
_LATENCY_PENALTY_DEEP = {"fast": 1, "medium": 0, "slow": -2}
_DEEP_NODES = {"S3", "S4"}

_BILLING_BONUS_FIRST = {"free": 3, "quota": 3, "per_search": 0}
_BILLING_BONUS_FOLLOWUP = {"free": 5, "quota": 5, "per_search": -4}

_LATENCY_PRIORITY = os.environ.get(
    "SEARCHBRAIN_LATENCY_PRIORITY", "1").strip().lower() not in (
        "0", "false", "off", "no")
_SPEED_BONUS = {"fast": 3, "medium": 1, "slow": -5}
_BILLING_BONUS_FOLLOWUP_SPEED = {"free": 1, "quota": 1, "per_search": -1}
_BILLING_RANK = {"free": 2, "quota": 1, "per_search": 0}

_PUBLIC_WEB = {"keenable", "parallel", "exa_mcp", "exa", "searxng"}
# 垂直源及其对应专属域（限定域名匹配自身域时依然允许放行）
_SPECIALIST_DOMAINS: dict[str, tuple[str, ...]] = {
    "gnews": ("news.google.com",),
    "hn": ("news.ycombinator.com",),
    "github": ("github.com",),
    "openalex": ("openalex.org", "arxiv.org", "doi.org"),
    "wikipedia": ("wikipedia.org",),
    "xai": ("x.com", "twitter.com"),
}
_NATIVE_FILTER_WEB = {"keenable", "deepseek_search", "brave", "serper", "bocha", "searxng"}
_GITHUB_SIGNAL = re.compile(
    r"github|开源|仓库|\brepos?(?:itory|itories)?\b|\bstars?\b|star数|\bissues?\b|"
    r"\bsdk\b|\blibrary\b|项目仓库", re.I)
_ACADEMIC_SIGNAL = re.compile(
    r"论文|学术|期刊|综述|\b(?:paper|papers|arxiv|doi|citation|citations|academic|scholar|survey|preprint)\b",
    re.I)
_X_SIGNAL = re.compile(
    r"(?<![A-Za-z0-9])x\s*上|(?<![A-Za-z0-9])twitter(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])tweets?(?![A-Za-z0-9])|推文|"
    r"(?<![A-Za-z0-9])x\.com(?![A-Za-z0-9])|(?<![A-Za-z0-9])grok(?![A-Za-z0-9])",
    re.I,
)

_INTENT_PROVIDER_BONUS = {
    "official": {
        "parallel": 8,
        "deepseek_search": 4,
        "exa": 10,
        "firecrawl": 7,
        "anysearch": 6,
        "brave": 5,
        "serper": 5,
        "bocha": 4,
        "tavily": 1,
    },
    "experience": {
        "tavily": 3,
        "anysearch": 2,
        "hn": 2,
        "bocha": 2,
        "deepseek_volc": -1,
        "doubao": -1,
    },
    "social": {"xai": 5, "hn": 3, "serper": 2, "brave": 2},
    "technical": {"exa": 7, "github": 7, "parallel": 5, "deepseek_search": 6,
                  "firecrawl": 5, "anysearch": 3, "hn": 2, "brave": 3},
    "news": {"gnews": 4, "serper": 4, "bocha": 4, "brave": 3,
             "deepseek_search": 3, "exa": 3, "anysearch": 2},
}


def _domains_match(requested: list[str], allowed: tuple[str, ...]) -> bool:
    for d in requested:
        host = d.casefold().strip(". ")
        if any(host == a or host.endswith("." + a) for a in allowed):
            return True
    return False


def choose_capability(query: str) -> str:
    """根据问题类型决定需要什么搜索能力。"""
    intent = classify_intent(query)
    return _INTENT_CAP.get(intent, "search_web")


def score_candidate(provider, *, intent: str, cap: str, is_zh: bool,
                    has_proper_en: bool, level: SearchLevel,
                    used: set[str], request: SearchRequest,
                    is_pt: bool = False, is_es: bool = False) -> float:
    """给单个候选 Provider 打分（choose 与 bench_scores 共用同一套口径）。"""
    p = provider
    s = 0.0
    if is_zh:
        if "zh" in p.capabilities:
            s += 4
        if has_proper_en and "zh" in p.capabilities and \
                "global" in p.capabilities:
            s += 3
    else:
        if "global" in p.capabilities:
            s += 2
        if is_pt and "pt" in p.capabilities:
            s += 3
        if is_es and "es" in p.capabilities:
            s += 3
    cost_level = (getattr(p, "cost_level_deep", None)
                  if level.value in _DEEP_NODES else None) or p.cost_level
    s += _COST_BONUS.get(cost_level, 1)
    if cap in ("answer_with_citations", "search_social") and \
            cap in p.capabilities:
        s += 2
    if "free" in p.capabilities:
        s += 2
    lc = getattr(p, "latency_class", "medium")
    if _LATENCY_PRIORITY:
        s += _SPEED_BONUS.get(lc, 0)
    elif level.value in _DEEP_NODES:
        s += _LATENCY_PENALTY_DEEP.get(lc, 0)
    else:
        s += _LATENCY_PENALTY.get(lc, 0)
    bill = getattr(p, "billing", "quota")
    if used:
        table = (_BILLING_BONUS_FOLLOWUP_SPEED if _LATENCY_PRIORITY
                 else _BILLING_BONUS_FOLLOWUP)
    else:
        table = _BILLING_BONUS_FIRST
    s += table.get(bill, 0)
    if request.require_citations and \
            getattr(p, "evidence_mode", "urls") == "answer_only":
        s -= 4
    name = "exa" if p.name == "exa_mcp" else p.name
    s += _INTENT_PROVIDER_BONUS.get(intent, {}).get(name, 0)
    if p.name == "openalex" and _ACADEMIC_SIGNAL.search(request.query):
        s += 4
    return s


def rank_candidates(query: str, used: set[str], level: SearchLevel,
                    request: SearchRequest,
                    remaining_cost: float | None = None) -> list[tuple[str, int, float]]:
    """按优先级、适配分、成本排序；诊断和正式路由共用候选及并列规则。"""
    intent = classify_intent(query)
    cap = _INTENT_CAP.get(intent, "search_web")
    lang = detect_locale_lang(query)
    is_zh = lang == "zh"
    is_pt = lang == "pt"
    is_es = lang == "es"
    has_proper_en = bool(re.search(
        r"(?<![A-Za-z0-9])[A-Z][a-zA-Z0-9]{2,}(?![A-Za-z0-9])", query))

    is_github = intent == "technical" and bool(_GITHUB_SIGNAL.search(query))
    is_academic = bool(_ACADEMIC_SIGNAL.search(query))
    is_hn_fit = (intent in ("social", "experience", "technical")
                 and (not is_zh or has_proper_en))
    # xAI 仅用于明确含 X/Twitter 信号的查询，不泛化到 Reddit 等通用社媒
    is_x_fit = bool(_X_SIGNAL.search(query))
    time_sensitive = is_time_sensitive(query)

    def _eligible(p) -> bool:
        if p.name in used or is_open(p.name):
            return False
        # 显式成本上限：已知固定单次估价高于剩余成本预算时跳过，优先选便宜/免费源
        if remaining_cost is not None:
            unit = getattr(p, "estimated_unit_cost", 0.0) or 0.0
            if unit > 0 and unit > remaining_cost + 1e-9:
                return False
        if request.provider_hint == p.name:
            return True
        if request.domains and p.name in _SPECIALIST_DOMAINS:
            return _domains_match(request.domains, _SPECIALIST_DOMAINS[p.name])
        if p.name == "gnews":
            return intent == "news" or is_pt or is_es
        if p.name == "github":
            return is_github
        if p.name == "openalex":
            return is_academic
        if p.name == "hn":
            return is_hn_fit
        if p.name == "xai":
            return is_x_fit and not request.freshness_days
        if p.name == "wikipedia":
            return not request.freshness_days and not time_sensitive
        return True

    avail = [p for p in available() if _eligible(p)]
    ranked = []
    deep = level.value in _DEEP_NODES
    has_filters = bool(request.domains or request.exclude_domains or request.freshness_days)
    for p in avail:
        if cap not in p.capabilities and "search_web" not in p.capabilities:
            continue
        bill = getattr(p, "billing", "quota")
        if request.freshness_days and p.name in {"exa", "exa_mcp", "ddg", "wikipedia", "xai"}:
            continue  # 这些入口没有可核对的发布日期。
        is_free_specialist = bill == "free" and (
            p.name == "gnews"
            or (p.name == "github" and (is_github or (request.domains and _domains_match(request.domains, _SPECIALIST_DOMAINS["github"]))))
            or (p.name == "openalex" and is_academic)
            or (p.name == "hn" and (intent == "social" or (intent == "experience" and not is_zh)))
        )
        if request.provider_hint == p.name:
            tier = 5
        elif has_filters and p.name in _NATIVE_FILTER_WEB:
            # 过滤题优先原生支持过滤的源；浅档优先免费原生源（keenable 同分优先），深档按真实匹配分竞争。
            tier = 4
        elif p.name == "ddg" or getattr(p, "latency_class", "") == "slow":
            tier = 0
        elif p.name == "wikipedia":
            tier = 1
        elif bill == "free" and (p.name in _PUBLIC_WEB or is_free_specialist):
            tier = 3
        elif deep and cap in p.capabilities:
            tier = 3
        elif cap in p.capabilities:
            tier = 2
        else:
            tier = 1
        s = score_candidate(p, intent=intent, cap=cap, is_zh=is_zh,
                            has_proper_en=has_proper_en, level=level,
                            used=used, request=request,
                            is_pt=is_pt, is_es=is_es)
        cost_level = (getattr(p, "cost_level_deep", None) if deep else None) \
            or p.cost_level
        # 浅档过滤题：免费原生源优先于收费原生源，同分时 Keenable 优先于自托管 SearXNG（可确定、不依赖注册顺序）。
        shallow_filter_pref = (
            (2 if p.name == "keenable" else 1 if bill == "free" else 0)
            if (has_filters and not deep and tier == 4) else 0
        )
        key = (tier, shallow_filter_pref, s,
               _COST_BONUS.get(cost_level, 1), _BILLING_RANK.get(bill, 1))
        ranked.append((key, p.name))
    ranked.sort(key=lambda row: row[0], reverse=True)
    return [(name, key[0], key[2]) for key, name in ranked]


def choose(query: str, used: set[str], level: SearchLevel,
           request: SearchRequest,
           remaining_cost: float | None = None) -> str | None:
    ranked = rank_candidates(query, used, level, request, remaining_cost=remaining_cost)
    return ranked[0][0] if ranked else None
