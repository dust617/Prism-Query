"""Provider Router：这次应该让谁搜？Best-fit first，Cost-aware。

核心思想（用户评审修正）：
    不要把 Cheap-first 理解成"永远最便宜的先搜"。
    应该是：
        先找"最适合解决这个问题"的 Provider（能力/语言/来源匹配）
            ↓
        如果有多个效果差不多
            ↓
        优先便宜那个

流程：choose_capability() → choose_provider_for_capability()
      （先决定需要什么能力，再决定谁最擅长这个能力）
"""
from __future__ import annotations

import os
import re

from .models import SearchLevel, SearchRequest
from .policy import classify_intent
from .providers.base import available, is_open
# Source Policy 的问题类型 → 需要的搜索能力
_INTENT_CAP = {
    "official": "search_web",               # 官方/价格 → 通用网页搜索
    "experience": "answer_with_citations",  # 体验/口碑 → 问答+引用（社区更易命中）
    "social": "search_social",              # 舆情 → 社媒搜索
    "news": "search_web",
    "technical": "search_code",             # 技术/项目 → 代码/项目搜索
    "general": "search_web",
}

# 中文检测：中文问题优先有中文能力的源
_ZH = re.compile(r"[\u4e00-\u9fff]")
# 葡语/西语检测（2026-10-24）：查巴西/拉美市场时，中文关键词只会命中国内转述，
# 一手信息要靠 pt-BR / es-419 的本地语源。判据与 providers/gnews.py 的
# _locale() 保持一致：葡语 ã/õ/ç + 高频虚词；西语 ñ/¿/¡ + 高频虚词。
_PT_CHARS = re.compile(r"[ãõçÃÕÇ]")
_ES_CHARS = re.compile(r"[ñ¿¡Ñ]")
_PT_WORDS = re.compile(
    r"\b(não|uma|com|mais|onde|quando|assinatura|preço|você|também|"
    r"novela|microdrama|brasil|notícias|brasileir[oa])\b", re.I)
_ES_WORDS = re.compile(
    r"\b(con|más|dónde|cuándo|precio|usted|también|"
    r"mexican[oa]|español)\b", re.I)

# 成本档加分（同等能力下便宜优先）
_COST_BONUS = {"low": 2, "medium": 1, "high": 0}

# 延迟档惩罚（按实测中位延迟分级，2026-10-19 全渠道审计）。
# 关键约束：模型型联网搜索（豆包实测 13.8s、火山 DeepSeek 9s）在浅层档位
# 会直接吃掉整个预算/触发超时，只能在 S3/S4 深度档作为补充参与。
_LATENCY_PENALTY = {"fast": 1, "medium": 0, "slow": -6}
# S3/S4 深度档放宽慢源降权（深度研究可以等），但仍保留一档惩罚：
# 13.8s 的豆包不该排在 1~2s 的额度源前面。
_LATENCY_PENALTY_DEEP = {"fast": 1, "medium": 0, "slow": -2}
# S3/S4 深度档节点。
_DEEP_NODES = {"S3", "S4"}

# 计费形态偏好：额度型（月度/每日额度、免 key 免费）额度不用也会过期/浪费，
# 按次型每次都是真实现金支出。因此：
#   首轮挑选：额度型 +3，让"用不完的额度"先被消耗；质量分仍然主导。
#   多源补搜（已经搜过一轮）：额度型 +5、按次型 -4，把补搜名额让给额度型，
#   避免每轮又点一遍按次计费源。
_BILLING_BONUS_FIRST = {"free": 3, "quota": 3, "per_search": 0}
_BILLING_BONUS_FOLLOWUP = {"free": 5, "quota": 5, "per_search": -4}

# ── 速度优先口径（2026-10-24）────────────────────────────────────────────
# 旧口径（上面两组）在"多源补搜"里把额度型抬 +5、按次型压 -4，结果是
# 12s 的免费模型源稳定压过 0.4~3s 的付费 raw-search 源——用户体感就是
# "搜索慢"，而单次真实差价只有 ¥0.005~0.01（按次源里最贵的一档也就这个量级）。
# 打开 SEARCHBRAIN_LATENCY_PRIORITY（默认开，=0 回到旧口径）后：
#   1) 延迟分改成与档位无关的固定值：fast +3 / medium +1 / slow -5
#      （旧口径 S3/S4 只罚慢源 -2，慢源在深度档几乎不受约束）
#   2) 补搜阶段的计费差异压平：free +1 / quota +2 / per_search 0
#   3) 首轮仍保留额度型 +3（额度不用白不用，且首轮慢源已被 -5 压住）
# 净效果：快源先上，慢源只在没有快源能覆盖同一能力时补位。
_LATENCY_PRIORITY = os.environ.get(
    "SEARCHBRAIN_LATENCY_PRIORITY", "1").strip().lower() not in (
        "0", "false", "off", "no")
_SPEED_BONUS = {"fast": 3, "medium": 1, "slow": -5}
# 补搜阶段的计费差异：额度型/免费型都是"用掉已付的钱"，按次型是真金白银。
# 用户口径（2026-10-24）：额度型不贵，按次计费要花现金。但差价只有 ¥0.001~0.01，
# 所以只给 -1 的小罚：3s(免费) 和 3.2s(¥0.01) 之间选免费；12s(免费) 和 3s(¥0.01)
# 之间买速度——这正由上面的 slow -5 决定。
_BILLING_BONUS_FOLLOWUP_SPEED = {"free": 1, "quota": 1, "per_search": -1}
# 计费形态的兜底排序（同分同成本档时用）：额度/免费 > 按次现金。
_BILLING_RANK = {"free": 2, "quota": 1, "per_search": 0}

# 免账户搜索里，日常优先低延迟的 Keenable，官方/技术题优先 Exa 和 Parallel。
# 三者都能返回带 URL 的片段，可以为技术、体验题收集证据，不冒充问答模型。
_PUBLIC_WEB = {"keenable", "parallel", "exa_mcp", "exa"}
_INTENT_PROVIDER_BONUS = {
    "official": {
        "parallel": 8,
        "deepseek_search": 4,
        "exa": 10,
        "firecrawl": 7,
        "anysearch": 6,
        "tavily": 1,
        # 2026-10-24 去掉 deepseek_volc 的 +2：官方题首源已是 deepseek_search(+12)，
        # 这 2 分只会让 12s 的模型源抢走"第二源"，把速度换成了没人要的分。
    },
    # 体验/口碑题：实测 tavily 给的是带 URL 的中文社区实测贴（3s、额度内），
    # 而模型型源 12s+ 且当天不稳定（2026-10-24 审计连续 read timeout）。
    # ARK 两家降到第三顺位：不是禁用，是让额度内的 raw-search 先上。
    "experience": {
        "tavily": 3,
        "anysearch": 2,
        "deepseek_volc": -1,
        "doubao": -1,
    },
    "technical": {"exa": 7, "parallel": 5, "deepseek_search": 6, "firecrawl": 5,
                  "anysearch": 3},
    "news": {"gnews": 4, "deepseek_search": 3, "exa": 3, "anysearch": 2},
}


def choose_capability(query: str) -> str:
    """根据问题类型决定需要什么搜索能力。"""
    intent = classify_intent(query)
    return _INTENT_CAP.get(intent, "search_web")


def score_candidate(provider, *, intent: str, cap: str, is_zh: bool,
                    has_proper_en: bool, level: SearchLevel,
                    used: set[str], request: SearchRequest,
                    is_pt: bool = False, is_es: bool = False) -> float:
    """给单个候选 Provider 打分（choose 与 bench_scores 共用同一套口径）。

    拆成独立函数是为了让"为什么选它"可复现：调权重前先用
    bench_scores.py 把每个源的分项摊开看，避免盲调。
    """
    p = provider
    s = 0.0
    # 语言匹配（最优先）：中文→zh 源；非中文→global 源（zh 源不并列）。
    # 注意：不要给"缺语言能力"硬扣分——firecrawl/anysearch/tavily 这类标 global
    # 的源实测照样能出中文结果（tag 表示引擎侧重，不是能力边界），一扣就把
    # 中文题全推回 12s 的模型型源，速度立刻崩（2026-10-24 试过，已回退）。
    if is_zh:
        if "zh" in p.capabilities:
            s += 4
        # 含英文产品名时，双语能力（zh+global）源明显更合适
        if has_proper_en and "zh" in p.capabilities and \
                "global" in p.capabilities:
            s += 3
    else:
        if "global" in p.capabilities:
            s += 2
        # 葡语/西语题：本地语源优先（2026-10-24）。中文关键词查巴西市场只能
        # 拿到国内转述，一手动态（Globo/Globoplay 做竖屏微剧之类）只在 pt-BR
        # 报道里。+3 而非 +4：让 gnews 与 deepseek_search 打平，靠计费/成本
        # 兜底排序决出，不硬压通用 SERP。
        if is_pt and "pt" in p.capabilities:
            s += 3
        if is_es and "es" in p.capabilities:
            s += 3
    # 成本（同等能力下便宜优先）。现金渠道允许在深度档"按本事排"，见
    # cost_level_deep：贵不等于不能用，只在随手查（S1/S2）时先让额度源上。
    cost_level = (getattr(p, "cost_level_deep", None)
                  if level.value in _DEEP_NODES else None) or p.cost_level
    s += _COST_BONUS.get(cost_level, 1)
    # 专项能力命中（该能力越专越好）
    if cap in ("answer_with_citations", "search_social") and \
            cap in p.capabilities:
        s += 2
    # 免费源优先加分（如方舟 DeepSeek-V4-Flash 免费 token）：
    #    同效果下优先让免费/便宜源先摸一遍，花冤枉钱前先试免费，
    #    发现价值缺口再升级。语言匹配(+4)仍优先，不会被免费反压。
    if "free" in p.capabilities:
        s += 2
    # 延迟档：速度优先口径下用与档位无关的固定分（快源先上）；
    # 旧口径保留"浅层重罚、深度放宽"的两套分。
    lc = getattr(p, "latency_class", "medium")
    if _LATENCY_PRIORITY:
        s += _SPEED_BONUS.get(lc, 0)
    elif level.value in _DEEP_NODES:
        s += _LATENCY_PENALTY_DEEP.get(lc, 0)
    else:
        s += _LATENCY_PENALTY.get(lc, 0)
    # 计费形态：首轮让额度型先消耗（用不完也是浪费）；多源补搜阶段
    # 速度优先口径下压平差异，旧口径把名额从按次计费源让给额度型。
    bill = getattr(p, "billing", "quota")
    if used:
        table = (_BILLING_BONUS_FOLLOWUP_SPEED if _LATENCY_PRIORITY
                 else _BILLING_BONUS_FOLLOWUP)
    else:
        table = _BILLING_BONUS_FIRST
    s += table.get(bill, 0)
    # 证据形态：需要引用时，只给答案、拿不到 URL 的源降权
    # （无法进证据层，也做不了多源交叉验证）。
    if request.require_citations and \
            getattr(p, "evidence_mode", "urls") == "answer_only":
        s -= 4
    # 场景质量：官方价格/政策与技术资料优先实测命中官方域更稳定的源。
    name = "exa" if p.name == "exa_mcp" else p.name
    s += _INTENT_PROVIDER_BONUS.get(intent, {}).get(name, 0)
    return s


def rank_candidates(query: str, used: set[str], level: SearchLevel,
                    request: SearchRequest) -> list[tuple[str, int, float]]:
    """按优先级、适配分、成本排序；诊断和正式路由共用候选及并列规则。"""
    intent = classify_intent(query)
    cap = _INTENT_CAP.get(intent, "search_web")
    is_zh = bool(_ZH.search(query))
    # 混语言 query（英文产品名 + 中文话题，如 "Exa 优缺点"）：
    # 需要能同时处理中英文的源（zh+global 双语），纯中文关键词源效果差。
    # 用显式 ASCII 边界（Unicode \b 会把中文当词字符，"是TCP" 识别不出）
    has_proper_en = bool(re.search(
        r"(?<![A-Za-z0-9])[A-Z][a-zA-Z0-9]{2,}(?![A-Za-z0-9])", query))
    # 葡语/西语：本地语源优先（判据与 providers/gnews.py 的 _locale 一致）
    is_pt = bool(_PT_CHARS.search(query) or _PT_WORDS.search(query))
    is_es = (not is_pt) and bool(
        _ES_CHARS.search(query) or _ES_WORDS.search(query))

    # 0) 过滤熔断中的 Provider（避免反复戳被限流/失效的源）
    # RSS 不是通用网页检索。低成本/快不该把通用题或官方查证带到新闻转载；
    # 保留新闻以及葡语/西语本地资料的既有路由。
    avail = [p for p in available() if p.name not in used and not is_open(p.name)
             and (p.name != "gnews" or intent == "news" or is_pt or is_es
                   or request.provider_hint == p.name)]
    ranked = []
    deep = level.value in _DEEP_NODES
    for p in avail:
        if cap not in p.capabilities and "search_web" not in p.capabilities:
            continue
        bill = getattr(p, "billing", "quota")
        if request.freshness_days and bill == "free" and p.name in {"exa", "exa_mcp", "ddg"}:
            continue  # 这些入口没有可核对的发布日期。
        if request.provider_hint == p.name:
            tier = 5
        elif p.name == "keenable" and (request.domains or request.exclude_domains or request.freshness_days):
            tier = 4  # 原生域名和时间过滤。
        elif p.name == "ddg" or getattr(p, "latency_class", "") == "slow":
            tier = 0
        elif bill == "free" and (p.name in _PUBLIC_WEB or p.name == "gnews"):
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
        key = (tier, s, _COST_BONUS.get(cost_level, 1), _BILLING_RANK.get(bill, 1))
        ranked.append((key, p.name))
    ranked.sort(key=lambda row: row[0], reverse=True)
    return [(name, key[0], key[1]) for key, name in ranked]


def choose(query: str, used: set[str], level: SearchLevel,
           request: SearchRequest) -> str | None:
    ranked = rank_candidates(query, used, level, request)
    return ranked[0][0] if ranked else None
