"""证据处理层（Evidence Plane）。

负责把各 Provider 的原始结果归一化为统一 Evidence，并评估：
    Normalize → Dedupe → Assess(是否足够) → DetectGap(还缺什么)
决策层和执行层之外，这一层是 SearchBrain 真正区别于"多 API 聚合器"的部分。
"""
from __future__ import annotations

import datetime as _dt
import email.utils as _email_utils
import re as _re
from dataclasses import replace
from urllib.parse import urlsplit

from .models import Evidence, InfoGap, ProviderResult, SearchItem, SearchLevel, SearchRequest
from .policy import _NEWS

_OFFICIAL_HOSTS = (
    "openai.com", "anthropic.com", "claude.com", "bigmodel.cn", "aliyun.com", "azure.com",
    "aws.amazon.com", "developers.google.com", "cloud.google.com", "ai.google.dev",
    "blog.google", "support.google.com", "research.google", "microsoft.com",
    "firecrawl.dev", "exa.ai", "tavily.com", "python.org", "astral.sh", "tauri.app",
    "electronjs.org", "opencode.ai", "rust-lang.org", "kubernetes.io", "nodejs.org",
    "mozilla.org", "w3.org", "voidtools.com", "keenable.ai", "parallel.ai", "deepseek.com",
    "artificialanalysis.ai",
)


def _web_host(url: str) -> str:
    if not isinstance(url, str):
        return ""
    u = url.strip()
    if not u or any(ch.isspace() for ch in u):
        return ""
    try:
        parsed = urlsplit(u)
        _ = parsed.port
        host = (parsed.hostname or "").casefold().rstrip(".")
        if parsed.scheme not in ("http", "https") or not host or any(ch.isspace() for ch in host):
            return ""
        return host
    except ValueError:
        return ""


def _under(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _parse_date(raw: object) -> _dt.date | None:
    """兼容 ISO-8601（YYYY-MM-DD...）与 RSS RFC-2822（Sun, 20 Dec 2026 ...）。"""
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return _dt.date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        dt = _email_utils.parsedate_to_datetime(text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(_dt.timezone.utc)
        return dt.date()
    except (TypeError, ValueError, OverflowError):
        return None


def filter_items(items: list[SearchItem], request: SearchRequest) -> list[SearchItem]:
    """统一校验上游结果。限时搜索只保留能核对发布日期的页面。"""
    include = tuple(d.casefold().strip(". ") for d in request.domains)
    exclude = tuple(d.casefold().strip(". ") for d in request.exclude_domains)
    today = _dt.datetime.now(_dt.timezone.utc).date()
    out = []
    for item in items:
        host = _web_host(item.url)
        if not host or (include and not _under(host, include)) or _under(host, exclude):
            continue
        if request.freshness_days:
            date = _parse_date(item.published_at)
            if date is None:
                continue
            # 允许 1 天时区偏差（如 UTC+8 当天新闻相对 UTC 可能相差 +1 天）。
            if not -1 <= (today - date).days <= request.freshness_days:
                continue
        out.append(item)
    return out


def _source_type(url: str) -> str:
    # Google News 的跳转链接：域名是 news.google.com，会被下面的 google.com
    # 规则误判成 official_docs（2026-10-24 实测 gnews 条目全被标成官方文档，
    # 权威度虚高）。必须先判成 news。
    host = _web_host(url)
    if _under(host, ("news.google.com",)):
        return "news"
    if _under(host, _OFFICIAL_HOSTS) or host.endswith((".gov", ".gov.cn", ".gov.br", ".gov.uk", ".edu", ".mil")):
        return "official_docs"
    if _under(host, ("x.com", "twitter.com", "weibo.com", "threads.net", "reddit.com", "t.me", "facebook.com")):
        return "social"
    if _under(host, ("github.com", "stackoverflow.com", "zhihu.com", "v2ex.com",
                     "discord.com", "news.ycombinator.com")) or host.startswith("forum."):
        return "community"
    if _under(host, ("gitlab.com", "arxiv.org", "readthedocs.io", "openalex.org",
                     "doi.org", "wikipedia.org", "endoflife.date")) or host.startswith(("docs.", "developers.", "developer.")):
        return "technical"
    if _NEWS.search(host):
        return "news"
    return "web"


def normalize(result: ProviderResult) -> list[Evidence]:
    """把 ProviderResult 的 items 转成统一 Evidence（以 provider/url 标来源类型）。"""
    now = _dt.datetime.now().isoformat(timespec="seconds")
    evs = []
    for it in result.items:
        if not _web_host(it.url):
            continue
        evs.append(Evidence(
            url=it.url, title=it.title, snippet=it.snippet,
            source_type=_source_type(it.url), provider=result.provider,
            published_at=it.published_at, retrieved_at=now,
            relevance=it.score if it.score > 0 else 0.0,
            authority=0.0,  # 由 Policy 在评估时按问题类型赋值
        ))
    return evs


def _fair_slice(items: list[Evidence], limit: int) -> list[Evidence]:
    """同一来源里按搜索批次轮转，避免前一个子查询占满名额。"""
    if limit <= 0 or not items:
        return []
    groups: list[list[Evidence]] = []
    pos: dict[int, int] = {}
    for e in items:
        key = int(getattr(e, "batch", 0) or 0)
        slot = pos.get(key)
        if slot is None:
            pos[key] = len(groups)
            groups.append([e])
        else:
            groups[slot].append(e)
    if len(groups) <= 1:
        return items[:limit]
    out: list[Evidence] = []
    cursors = [0] * len(groups)
    while len(out) < limit:
        moved = False
        for i, group in enumerate(groups):
            cur = cursors[i]
            if cur < len(group):
                out.append(group[cur])
                cursors[i] = cur + 1
                moved = True
                if len(out) >= limit:
                    break
        if not moved:
            break
    return out


def dedupe(evidences: list[Evidence], max_items: int = 8,
           preserve_batches: int = 0) -> list[Evidence]:
    """按 url 去重；同 URL 下正常命中整体替换旧壳页；优先保留非壳页及计划槽位。"""
    unique: dict[str, Evidence] = {}
    order: list[str] = []
    for e in evidences:
        prev = unique.get(e.url)
        if prev is None:
            unique[e.url] = e
            order.append(e.url)
            continue
        new_thin = bool(_THIN_PAGE.search(f"{e.title} {e.snippet}"))
        old_thin = bool(_THIN_PAGE.search(f"{prev.title} {prev.snippet}"))
        if old_thin and not new_thin:
            # 正常命中整体替换旧壳页（含 title/provider/batch），避免失败源冒领备用源证据
            unique[e.url] = e
        elif not old_thin and new_thin:
            continue
        elif len(e.snippet) > len(prev.snippet):
            unique[e.url] = replace(prev, snippet=e.snippet)

    def _canon_src(provider: str) -> str:
        return "exa" if provider == "exa_mcp" else provider

    def _slice_pool(pool_urls: list[str], limit: int,
                    picked_sources: set[str] | None = None) -> list[Evidence]:
        if limit <= 0 or not pool_urls:
            return []
        by_src: dict[str, list[Evidence]] = {}
        for url in pool_urls:
            e = unique[url]
            by_src.setdefault(e.provider, []).append(e)
        if len(by_src) == 1:
            return _fair_slice(next(iter(by_src.values())), limit)
        # 保底槽位之后，优先把剩余名额分给尚未入选的独立来源（归一化 exa/exa_mcp），
        # 再照原出现顺序轮转已有来源，避免首源多条结果挤掉补搜的新来源。
        ordered_items = list(by_src.items())
        if picked_sources:
            ordered_items.sort(key=lambda kv: (not kv[0], _canon_src(kv[0]) in picked_sources))
        taken = [(src, _fair_slice(items, limit)) for src, items in ordered_items]
        out: list[Evidence] = []
        cursors = [0] * len(taken)
        while len(out) < limit:
            moved = False
            for i, (_src, items) in enumerate(taken):
                cur = cursors[i]
                if cur < len(items):
                    out.append(items[cur])
                    cursors[i] = cur + 1
                    moved = True
                    if len(out) >= limit:
                        break
            if not moved:
                break
        return out

    good_urls = [u for u in order if not _THIN_PAGE.search(f"{unique[u].title} {unique[u].snippet}")]
    thin_urls = [u for u in order if _THIN_PAGE.search(f"{unique[u].title} {unique[u].snippet}")]

    picked: list[Evidence] = []
    used_urls: set[str] = set()
    # 多对象计划时，先为每个已命中的计划槽位（1..preserve_batches）保底留 1 条有效证据，
    # 避免后续补搜原题（高 batch）在 max_results 紧张时挤掉计划内对象。
    if preserve_batches > 1 and max_items > 0:
        for slot in range(1, preserve_batches + 1):
            if len(picked) >= max_items:
                break
            hit_u = next((u for u in good_urls if u not in used_urls and unique[u].batch == slot), None)
            if hit_u is not None:
                picked.append(unique[hit_u])
                used_urls.add(hit_u)
    picked_sources = {_canon_src(e.provider) for e in picked if e.provider}
    rem_good = [u for u in good_urls if u not in used_urls]
    if len(picked) < max_items and rem_good:
        picked.extend(_slice_pool(rem_good, max_items - len(picked), picked_sources))
    if len(picked) < max_items and thin_urls:
        picked_sources = {_canon_src(e.provider) for e in picked if e.provider}
        picked.extend(_slice_pool(thin_urls, max_items - len(picked), picked_sources))
    return picked


# 证据层 source_type 标签 → Source Policy 偏好表键：
# 归一化层用更语义化的 official_docs 作为对外标签，策略层偏好表用 official。
_SRC_TO_POLICY = {"official_docs": "official"}


def apply_source_policy(query: str, evidences: list[Evidence]) -> list[Evidence]:
    """用 Source Policy 给证据的来源类型赋权威度（相对问题类型 + 子查询偏好）。

    权威度是"相对问题类型"的：查官方参数时 official 来源权威最高，
    查体验口碑时 community 来源最高——不是域名固定权重。
    若证据带 source_pref（来自子查询/gap 的来源偏好），该偏好的来源类型
    权威度被提升到 >=0.95，让"该信什么来源"真正影响排序结果。
    """
    from .policy import classify_intent, _PREF
    intent = classify_intent(query)
    pref = _PREF.get(intent, _PREF["general"])
    for e in evidences:
        policy_key = _SRC_TO_POLICY.get(e.source_type, e.source_type)
        base = pref.get(policy_key, 0.3)
        if e.source_pref:
            pref_key = _SRC_TO_POLICY.get(e.source_pref, e.source_pref)
            auth = max(base, 0.95) if policy_key == pref_key else base
        else:
            auth = base
        e.authority = auth
    return evidences


# ---- 词面相关性（供排序兜底） ----

# 中英文常见停用词：不参与相关性计算（避免"的/了/最新"等干扰）
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "for",
    "with", "in", "on", "of", "to", "it", "this", "that", "how", "what",
    "why", "when", "where", "which", "who", "do", "does", "did", "can",
    "could", "will", "would", "should", "vs", "versus", "compare",
    "最新", "现在", "当前", "怎么", "如何", "什么", "哪个", "哪些",
    "是否", "的", "了", "和", "与", "或", "吗", "呢", "啊",
}


def _terms(text: str) -> set[str]:
    """把文本切成检索词：英文单词（>=2 字符）+ 中文二元组；单字中文也保留。"""
    terms: set[str] = set()
    for w in _re.findall(r"[a-z0-9]{2,}", text.lower()):
        if w not in _STOP:
            terms.add(w)
    for run in _re.findall(r"[\u4e00-\u9fff]+", text):
        if run in _STOP:
            continue
        if len(run) == 1:
            terms.add(run)
            continue
        for i in range(len(run) - 1):
            bigram = run[i:i + 2]
            if bigram not in _STOP:
                terms.add(bigram)
    return terms


def lexical_relevance(query: str, evidence: Evidence) -> float:
    """query 与 title+snippet 的词面重合度（0-1）。

    多数 Provider 不返回 score，relevance 长期为 0；这里用词面重合
    给一个可解释的相关性估计，供结果排序使用。整句命中再加一档，
    避免只靠二元组把打乱顺序的页面和原句排成一样高。
    """
    q_terms = _terms(query)
    if not q_terms:
        return 0.0
    text = f"{evidence.title} {evidence.snippet}"
    text_terms = _terms(text)
    hit = sum(1 for t in q_terms if t in text_terms or (len(t) == 1 and t in text))
    score = hit / len(q_terms)
    for run in _re.findall(r"[\u4e00-\u9fff]{4,}", query):
        if run in text:
            score += 0.2
            break
    words = [w for w in _re.findall(r"[a-z0-9]{2,}", query.lower()) if w not in _STOP]
    if len(words) >= 2 and " ".join(words) in text.lower():
        score += 0.2
    return min(1.0, score)


def blended_relevance(query: str, evidence: Evidence) -> float:
    """词面分和 Provider 分取较高者。

    Provider 分常常只有 0.1~0.3，若直接拿来替代词面分，标题原句命中
    会被一条弱语义分压到后面。大于 1 的分（BM25 一类）先压进 0~1。
    """
    lexical = lexical_relevance(query, evidence)
    raw = evidence.relevance or 0.0
    if raw <= 0:
        provider = 0.0
    elif raw <= 1:
        provider = raw
    else:
        provider = raw / (raw + 1.0)
    return max(lexical, provider)


# 抓下来是壳页、验证页，或问中文/英文时排上来的外语镜像。
_THIN_PAGE = _re.compile(
    r"fallback|enable javascript|just a moment|access denied|please enable|交互式内容",
    _re.I)
_URL_OR_DOMAIN = _re.compile(
    r"https?://\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|ai|dev|gov|edu|cn|br|mx|uk|de|fr|jp)\b",
    _re.I,
)
_OTHER_LOCALE = _re.compile(
    r"https?://[^/\s]+/(?P<loc>ja|jp|fr|ro|de|ko|pt-br|pt|es-419|es|ru|pl|it|nl|vi|th|id)(?:/|[?#]|$)",
    _re.I)
_QUERY_PT_CHARS = _re.compile(r"[ãõçÃÕÇ]")
_QUERY_ES_CHARS = _re.compile(r"[ñ¿¡Ñ]")
_QUERY_PT_WORDS = _re.compile(
    r"\b(?:não|uma|com|mais|onde|quando|assinatura|preço|você|também|já|"
    r"novela|microdrama|brasil|notícias|brasileir[oa])\b", _re.I)
_QUERY_ES_WORDS = _re.compile(
    r"\b(?:con|más|dónde|cuándo|precio|usted|también|ya|"
    r"mercado mexicano|mexican[oa]|español)\b", _re.I)
_STALE_LISTING = _re.compile(r"previous-releases|old-releases", _re.I)
_WANTS_CURRENT = _re.compile(r"当前|最新|现在|稳定版|lts|current|latest", _re.I)
_FORUM_DUMP = _re.compile(r"发表于|【摘要】|楼主")


def detect_locale_lang(query: str) -> str:
    """统一语种识别（zh / pt / es / en）：先剔除 URL 与 .com 域名，避免路径中文或 .com 误判。"""
    cleaned = _URL_OR_DOMAIN.sub(" ", query or "")
    if _re.search(r"[\u4e00-\u9fff]", cleaned):
        return "zh"
    if _QUERY_PT_CHARS.search(cleaned) or _QUERY_PT_WORDS.search(cleaned):
        return "pt"
    if _QUERY_ES_CHARS.search(cleaned) or _QUERY_ES_WORDS.search(cleaned):
        return "es"
    return "en"


def presentation_factor(query: str, evidence: Evidence) -> float:
    """把壳页和语种对不上的镜像从排序里压下去，不改原始证据。"""
    factor = 1.0
    blob = f"{evidence.title} {evidence.snippet}"
    if _THIN_PAGE.search(blob):
        factor *= 0.35
    loc_match = _OTHER_LOCALE.search(evidence.url or "")
    if loc_match and (_re.search(r"[\u4e00-\u9fff]", query) or _re.search(r"[A-Za-z]", query)):
        loc = loc_match.group("loc").lower()
        q_lang = detect_locale_lang(query)
        # 葡语/西语查询自己的本地路径不降权；中英文查询才压低外语镜像。
        if not ((q_lang == "pt" and loc in ("pt", "pt-br"))
                or (q_lang == "es" and loc in ("es", "es-419"))):
            factor *= 0.55
    url = evidence.url or ""
    if _WANTS_CURRENT.search(query) and _STALE_LISTING.search(url):
        factor *= 0.45
    if _WANTS_CURRENT.search(query) and _FORUM_DUMP.search(blob):
        factor *= 0.4
    return factor


def evidence_sources(evidences: list[Evidence]) -> set[str]:
    """只统计去重后实际留下的网页；同一家 API 和 MCP 算一次。"""
    return {"exa" if e.provider == "exa_mcp" else e.provider for e in evidences
            if e.provider and not _THIN_PAGE.search(f"{e.title} {e.snippet}")}


def assess(query: str, evidences: list[Evidence],
           results: list[ProviderResult], level: SearchLevel) -> bool:
    """评估现有证据是否足够（覆盖 + 多搜索源 + 是否有答案）。

    返回 True 表示足够，可以停止。
    "多源"指不同 Provider（搜索源）交叉验证，而非仅 URL 来源类型。
    """
    n = sum(not _THIN_PAGE.search(f"{e.title} {e.snippet}") for e in evidences)
    n_prov = len(evidence_sources(evidences))
    if evidences and not n:
        return False
    has_ans = any(r.answer for r in results)
    if level == SearchLevel.S1:
        return n >= 1 or has_ans
    if level == SearchLevel.S2:
        return n >= 2 or has_ans
    if level == SearchLevel.S3:
        return n >= 2 and n_prov >= 2
    if level == SearchLevel.S4:
        # 直接答案可以在收尾阶段合成，无需仅为取 answer 继续请求其他引擎。
        return n >= 3 and n_prov >= 2
    return True


def detect_gap(query: str, evidences: list[Evidence],
               results: list[ProviderResult], level: SearchLevel,
               budget) -> InfoGap | None:
    """检测信息缺口。补搜必须对应明确缺口；没有缺口就停止。"""
    n = sum(not _THIN_PAGE.search(f"{e.title} {e.snippet}") for e in evidences)
    n_prov = len(evidence_sources(evidences))
    if n == 0 and (evidences or not any(r.answer for r in results)):
        return InfoGap("无任何结果，需要换源重试", importance=0.9)
    if level == SearchLevel.S2 and n < 2 and not any(r.answer for r in results):
        return InfoGap("可用网页不足两条", importance=0.6)
    # 多源档位但搜索源单一 → 需要交叉验证
    if level in (SearchLevel.S3, SearchLevel.S4) and n_prov < 2:
        return InfoGap("搜索源单一，需多源交叉验证",
                       preferred_source_type="web", importance=0.8)
    # 覆盖不足
    if level in (SearchLevel.S3, SearchLevel.S4) and n < 3:
        return InfoGap("结果数量不足", importance=0.6)
    return None  # 没有明确缺口 → 停止
