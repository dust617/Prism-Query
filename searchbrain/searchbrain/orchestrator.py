"""SearchBrain 主控制器：Trigger → Initial Depth → Capability Router → 搜索 → 证据评估 → 动态升级。

对外只暴露一个 search()。内部把"决策层 / 执行层 / 证据层"串起来：
    Decision Plane:  trigger / depth / policy / budget
    Execution Plane: providers（执行搜索）
    Evidence Plane:  normalize / dedupe / assess / gap
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import replace

from .config import Defaults, normalize_search_bias
from .depth import Budget, compute_depth_score, decide_level
from .evaluator import adjust_confidence, compute_confidence
from .evidence import (apply_source_policy, assess, blended_relevance, dedupe,
                       detect_gap, evidence_sources, filter_items, normalize, presentation_factor)
from .gap_model import detect_gap_with_model
from .models import (Evidence, InfoGap, ProviderResult, SearchLevel,
                     SearchMode, SearchRequest, SearchResponse, SearchTrace,
                     SubQuery)
from .providers.base import available, get, is_failure, search_with_retry
from .providers.register import load_providers
from .planner import plan
from .policy import classify_intent
from .router import choose, choose_capability
from . import timing
from .trigger import compute_need_score
from .trigger_model import arbitrate as _trigger_arbitrate
from .official_release import lookup_official_release
from . import usage as _usage
from . import cache as _cache
from . import jev
from . import llm as _llm

# 整轮墙钟上限（秒）：2026-10-24 加。之前只有"单源超时"和"预算/查询数"约束，
# 深档遇到多轮补搜+读页会堆到 40s+（实测一次 40.6s），用户侧无法预期。
# 按档位给默认值，SEARCHBRAIN_TOTAL_TIMEOUT_S 可整体覆盖。
_TOTAL_TIMEOUT_S = {"S1": 12.0, "S2": 22.0, "S3": 40.0, "S4": 50.0}

# 答案合成：Provider 只给证据不给答案时（实测 10 次里 7 次 answer=null），
# 用最便宜可用模型把证据压成一段答案；失败/超预算就保持原样。
_SYNTH_SYSTEM = ("你是严谨的检索助手。只能根据给定资料作答，不得编造；"
                 "资料不足就直说还缺什么。")
_SYNTH_MAX_ITEMS = 6
_SYNTH_SNIPPET_CHARS = 260
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _lang_mismatch(query: str, answer: str) -> bool:
    """答案语种和问题对不上？（2026-10-24：实测中文题拿到葡语摘要）

    Provider 的 answer 往往是"我这条结果页面上的长摘要"，页面是什么语言就
    什么语言：查 Pix 上线时间，deepseek_search 抓到葡萄牙语文章，answer 直接
    就是葡语正文。这种答案对中文用户等于没给。
    """
    if not answer:
        return False
    ratio = len(_CJK.findall(answer)) / max(1, len(answer))
    if _CJK.search(query):
        return ratio < 0.05   # 中文题：答案几乎没有中文 → 错语种
    return ratio > 0.30       # 非中文题：答案三成以上是中文 → 错语种

_loaded = False


def _ensure_providers() -> None:
    global _loaded
    if not _loaded:
        load_providers()
        _loaded = True


def _text_overlap(a: str, b: str) -> float:
    """字符二元组重叠率（0-1），用于粗略判断两个答案是否高度重复。"""
    ba = {a[i:i + 2] for i in range(len(a) - 1)}
    bb = {b[i:i + 2] for i in range(len(b) - 1)}
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / min(len(ba), len(bb))


def _pick_answer(results: list[ProviderResult]) -> str | None:
    """优先取问答型 Provider 的总结；多个答案合并去重。

    拆分场景下每个子查询（对象）各有一个 Provider 的 answer，只取第一个会
    漏掉其余对象（实测只覆盖 Tavily）；这里合并所有非重复答案，覆盖全对象。
    """
    answers = [r.answer.strip() for r in results
               if r.answer and r.answer.strip()
               and not re.search(r"发表于|【摘要】|楼主", r.answer)]
    if not answers:
        return None
    if len(answers) == 1:
        return answers[0]
    merged = [answers[0]]
    for a in answers[1:]:
        if any(_text_overlap(a, m) > 0.85 for m in merged):
            continue  # 与已合并内容几乎相同 → 跳过（阈值宁高勿低，避免丢对象答案）
        merged.append(a)
    return "\n\n---\n\n".join(merged)


def _fetch_missing_pages(evidences: list[Evidence], results: list[ProviderResult],
                        max_fetch: int = 2) -> tuple[list[Evidence], bool]:
    """读页闭环：snippet 不足时抓关键页面补正文（经济先用免费管线）。

    本地直抓(SSRF 防护)优先、Firecrawl 其次、Jina Reader 兜底，全部免 key 可用；
    不再依赖 Firecrawl key 才能触发。返回 (新增 evidence, 是否抓过)。
    """
    from .providers.fetch_local import fetch_web
    # 候选：snippet 短且有 URL 的证据（按 relevance 排序）
    cands = sorted(
        [e for e in evidences if e.url and len(e.snippet) < 200],
        key=lambda e: e.relevance, reverse=True)[:max_fetch]
    if not cands:
        return [], False
    added = []
    for e in cands:
        body, source = fetch_web(e.url)
        if body and len(body) > 100:
            added.append(Evidence(
                url=e.url, title=e.title, snippet=body,
                source_type=e.source_type, provider=source or "local",
                relevance=e.relevance, authority=e.authority,
                batch=e.batch))
    return added, bool(added)


def _total_timeout(level: SearchLevel) -> float:
    """整轮墙钟上限（秒）。SEARCHBRAIN_TOTAL_TIMEOUT_S 可整体覆盖。"""
    raw = os.environ.get("SEARCHBRAIN_TOTAL_TIMEOUT_S", "").strip()
    if raw:
        try:
            return max(5.0, float(raw))
        except ValueError:
            pass
    return _TOTAL_TIMEOUT_S.get(level.value, 40.0)


def _answer_language(query: str) -> str:
    """答案该用哪种语言写（2026-10-24：模型默认会跟着中文系统提示吐中文，
    葡语问题也回中文，必须显式点名）。"""
    if _CJK.search(query):
        return "中文"
    if re.search(r"[ãõçÃÕÇ]|\b(não|uma|com|mais|onde|quando|assinatura|"
                 r"preço|você|novela|microdrama|mercado)\b", query, re.I):
        return "巴西葡萄牙语（pt-BR）"
    if re.search(r"[ñ¿¡Ñ]|\b(con|más|dónde|cuándo|precio|usted|"
                 r"microdrama|mercado)\b", query, re.I):
        return "西班牙语（es-419）"
    return "English"


def _synth_prompt(query: str, evidences: list[Evidence]) -> str:
    """把证据压成给模型的提示：编号 + 标题 + 摘要 + 来源。"""
    lines = []
    for i, e in enumerate(evidences[:_SYNTH_MAX_ITEMS], 1):
        snippet = " ".join((e.snippet or "").split())[:_SYNTH_SNIPPET_CHARS]
        lines.append(f"[{i}] {e.title}\n    摘要：{snippet}\n    来源：{e.url}")
    lang = _answer_language(query)
    return (f"用户问题：{query}\n\n检索到的资料：\n" + "\n".join(lines) +
            f"\n\n请**用{lang}**写一段 150~400 字的答案：先给结论，"
            "再给关键数据与事实，引用处用 [1][2] 标注对应资料编号。"
            "不要写'根据资料显示'这类套话，不要出现资料里没有的数字，"
            "资料互相矛盾时明确指出矛盾。")


def _synthesize_answer(query: str, evidences: list[Evidence],
                       deadline: float) -> str | None:
    """证据 → 答案（Provider 没给 answer 时兜底）。失败一律返回 None。"""
    if not evidences:
        return None
    if os.environ.get("SEARCHBRAIN_SYNTH", "1").strip().lower() in (
            "0", "false", "off", "no"):
        return None
    remain = deadline - time.monotonic()
    if remain < 3.0:
        return None
    budget = min(8.0, remain)
    try:
        text = _llm.call(_synth_prompt(query, evidences), system=_SYNTH_SYSTEM,
                         max_tokens=700, temperature=0.2,
                          budget_s=budget, timeout=min(4.0, budget))
    except Exception:
        return None
    text = (text or "").strip()
    return text if len(text) >= 40 else None


def _rank_evidence(query: str, evidences: list[Evidence]) -> list[Evidence]:
    """证据排序：相关性 60% + 来源权威度 40%。

    词面重合和 Provider 分取较高者，避免 0.1 的语义分把标题原句命中压下去。
    权威度由 Source Policy 赋值。
    """
    prefer_official = classify_intent(query) == "official"

    def _key(e: Evidence):
        base = 0.6 * blended_relevance(query, e) + 0.4 * e.authority
        if prefer_official and e.source_type == "official_docs" and base >= 0.6:
            base += 0.15
        return base * presentation_factor(query, e)
    return sorted(evidences, key=_key, reverse=True)


# 证据重排刻度（Jev score 题）：从完全无关到高度相关。
_RERANK_CRITERIA = ["完全无关", "略相关", "相关", "高度相关"]
_RERANK_MAX_ITEMS = 8
_RERANK_TIMEOUT_S = 8.0


def _jev_rerank(query: str, evidences: list[Evidence],
                level: SearchLevel) -> list[Evidence] | None:
    """用 Jev 给证据打语义相关分并重排（仅深度档，一次请求评多条）。

    词面重合 + 域名权威度的启发式读不懂语义：一条标题不含关键词但正面回答了
    问题的结果会被排到后面。Jev 只对"这条结果和问题多相关"给一个校准分数。

    约束：
    - 只在 S3/S4 深度档启用（浅层档 0.4s 出结果，不该为排个序多花一次往返）；
    - 证据少于 3 条不排（本来就没有顺序问题）；
    - 任何失败返回 None，调用方沿用原排序。
    """
    if level not in (SearchLevel.S3, SearchLevel.S4):
        return None
    if len(evidences) < 3:
        return None
    if os.environ.get("SEARCHBRAIN_JEV_RERANK", "1").strip().lower() in (
            "0", "false", "off", "no"):
        return None
    if not jev.available():
        return None

    top = evidences[:_RERANK_MAX_ITEMS]
    spec: dict[str, tuple[str, list[str]]] = {}
    for idx, ev in enumerate(top):
        snippet = (ev.snippet or "")[:200]
        spec[f"e{idx}"] = (
            "这条网页结果对回答用户问题有多相关？\n"
            f"标题：{(ev.title or '')[:80]}\n摘要：{snippet}",
            _RERANK_CRITERIA,
        )
    try:
        scores = jev.score_many(f"用户问题：{query}", spec,
                                timeout=timing.timeout(_RERANK_TIMEOUT_S))
    except Exception:
        return None
    if not scores:
        return None

    # 融合：词面/权威度启发式占 0.4，Jev 语义分占 0.6。
    def _blended(ev: Evidence, idx: int) -> float:
        base = (0.6 * blended_relevance(query, ev) + 0.4 * ev.authority) * presentation_factor(query, ev)
        jev_score = scores.get(f"e{idx}")
        if jev_score is None:
            return base
        return 0.4 * base + 0.6 * jev_score

    ranked = sorted(enumerate(top), key=lambda p: _blended(p[1], p[0]),
                    reverse=True)
    ordered = [ev for _i, ev in ranked] + evidences[_RERANK_MAX_ITEMS:]
    return ordered


def search(request: SearchRequest | str,
           mode: SearchMode = SearchMode.AUTO,
           max_cost: float | None = None,
           max_queries: int | None = None) -> SearchResponse:
    """统一搜索入口。可传 SearchRequest 或直接传 query 字符串。"""
    started = time.monotonic()
    if isinstance(request, str):
        request = SearchRequest(query=request, mode=mode,
                                max_cost=max_cost, max_queries=max_queries)

    trace = SearchTrace()
    query_limit = request.max_queries if max_queries is None else max_queries
    cost_limit = request.max_cost if max_cost is None else max_cost
    if ((query_limit is not None and query_limit <= 0)
            or (cost_limit is not None and cost_limit <= 0)):
        trace.stop_reason = "budget_exhausted"
        return SearchResponse(query=request.query, trace=trace)
    trace.depth_score = compute_depth_score(request.query)

    # 1) Decision Plane —— Trigger：该不该搜
    need_score, dims, penalty = compute_need_score(request.query)
    # 搜索倾向系数：只放大“是否触发”，不放大“初始深度”。“多出来的倾向”
    # 先落到免费/便宜源上，值不值得往下挖仍由 InfoGap 的 importance /
    # expected_value 决定（避免“为搜而搜、为偏而深”）。
    bias = normalize_search_bias(request.search_bias, Defaults.SEARCH_BIAS)
    need_eff = min(1.0, need_score * bias)
    trace.need_score = need_eff
    trace.search_bias = bias
    if need_eff < Defaults.NEED_THRESHOLD and request.mode != SearchMode.AUTO:
        trace.trigger_model = "explicit_mode"
    elif need_eff < Defaults.NEED_THRESHOLD:
        # Trigger 灰区模型仲裁：规则分低但无明确负向（penalty=0）→ 用小模型
        # 判一次"该不该搜"。判"要搜"按 need>=0.4 定深（AUTO 下即 S1，便宜
        # 先探一次）；模型不可用/判"不搜" → 维持不搜，行为与旧版一致。
        if Defaults.TRIGGER_MODEL_ENABLED and not penalty:
            verdict = _trigger_arbitrate(request.query)
            if verdict is True:
                trace.trigger_model = "arbitrated_search"
                need_score = max(need_score, 0.4)
                need_eff = min(1.0, need_score * bias)
                trace.need_score = need_eff
            elif verdict is False:
                trace.trigger_model = "model_no"
            else:
                trace.trigger_model = "unavailable"
        if need_eff < Defaults.NEED_THRESHOLD:
            trace.level = SearchLevel.S0.value
            trace.searched = False
            trace.stop_reason = "below_need_threshold"
            return SearchResponse(query=request.query, results=[], trace=trace,
                                  confidence=0.0)

    # 2) Decision Plane —— Initial Depth：搜多深（初始预算，可动态升级）
    #    用“原始” need_score 定深：bias 提触发但不加深，深挖交给缺口升级。
    _ensure_providers()
    level = decide_level(need_score, trace.depth_score, request.mode)
    trace.level = level.value
    budget = Budget(level, cost_limit, query_limit)
    deadline = started + _total_timeout(level)
    with timing.until(deadline):
        return _execute(request, trace, budget, started, deadline)


def _execute(request: SearchRequest, trace: SearchTrace, budget: Budget,
             started: float, deadline: float) -> SearchResponse:
    level = budget.level

    # 3) Execution + Evidence Plane 迭代
    results: list[ProviderResult] = []
    evidences: list[Evidence] = []
    used_by_query: dict[str, set[str]] = {}
    misses: dict[str, int] = {}
    used_in_plan: set[str] = set()
    last_gap: InfoGap | None = None
    provider_failed = False
    model_gap_checked = False
    # Query Planner：复杂问题拆子查询，逐个搜索（保证每个对象都被覆盖）
    pending = (plan(request.query, level) if budget.max_queries > 1
               else [SubQuery(text=request.query)])
    if len(pending) > budget.max_queries:
        # 没有足够预算覆盖全部对象时，保留完整问题。
        pending = [SubQuery(text=request.query)]
    pending_idx = 0
    trace.planned_subqueries = len(pending)
    exact = (request.exact or "").strip()
    needle = exact.casefold()
    filtered = bool(request.domains or request.exclude_domains or request.freshness_days)
    deep = level in (SearchLevel.S3, SearchLevel.S4)
    current_pref: str = ""  # 当前搜索子查询/缺口的来源偏好（影响证据权威度）

    while True:
        # 整轮时间到：不管预算还剩多少都收尾（避免多轮补搜堆成 40s+）
        if time.monotonic() > deadline:
            trace.stop_reason = "time_budget"
            break
        # 预算不足时：有明确缺口且预算可升级 → 动态升级；否则停止
        if not budget.can_continue:
            if (last_gap or provider_failed or pending_idx < len(pending)) and budget.can_escalate():
                budget.escalate()
            else:
                trace.stop_reason = "budget_exhausted"
                break

        # 取下一个待搜 query：优先 Research Loop 建议，其次计划里的子查询，
        # 最后回退原 query（与原行为一致）
        from_plan = False
        if last_gap and last_gap.suggested_query:
            loop_query = last_gap.suggested_query
            current_pref = last_gap.preferred_source_type or ""
        elif pending_idx < len(pending):
            sq = pending[pending_idx]
            loop_query = sq.text
            current_pref = sq.source_type
            from_plan = True
        else:
            loop_query = request.query
            current_pref = ""
        # 留出收尾时间。
        if deadline - time.monotonic() < 1.0:
            trace.stop_reason = "time_budget"
            break
        if needle and needle not in loop_query.casefold():
            loop_query = f"{loop_query} {exact}"
        # Reuse a good engine for a different subject, but never repeat it for
        # the same query. max_queries still bounds the whole request.
        query_key = loop_query.strip().casefold()
        used = used_by_query.setdefault(query_key, set())
        cap = choose_capability(loop_query)
        excluded = used | used_in_plan if not from_plan and len(pending) > 1 else used
        pname = choose(loop_query, excluded, level, request)
        if pname is None:
            if from_plan and pending_idx + 1 < len(pending):
                pending_idx += 1
                continue
            trace.stop_reason = "no_more_providers"
            break
        used.add(pname)
        if from_plan:
            used_in_plan.add(pname)
        provider = get(pname)
        if provider is None:
            continue

        # 过滤条件改变上游查询，不能与普通搜索共享缓存；隔离 Exa 两种入口。
        cache_name = ("exa_mcp" if pname == "exa" and getattr(provider, "billing", "") == "free"
                      else pname)
        result = None if filtered else _cache.get(
            cache_name, loop_query, request.mode.value, request.max_results)
        if result is not None:
            trace.cache_hits += 1
            result = replace(result, provider=pname)
        else:
            trace.attempted_providers.append(pname)
            with timing.until(time.monotonic() + (12 if deep else 6)):
                result = search_with_retry(provider, replace(request, query=loop_query))
            if not filtered and not is_failure(result):
                _cache.put(cache_name, loop_query, request.mode.value,
                           request.max_results, replace(result, provider=cache_name))
        # 超时/失败也可能已消耗上游额度；计入路由预算，可在绝对上限内换源。
        budget.consume(1, result.estimated_cost)
        trace.estimated_cost += result.estimated_cost
        provider_failed = is_failure(result)
        if provider_failed:
            trace.failed_providers.append(pname)
            if from_plan and budget.max_queries - budget.used_queries < len(pending) - pending_idx:
                pending_idx += 1  # 给后续对象保留一次机会。
            continue
        if pname in {"exa", "exa_mcp"} and result.items:
            used.update(("exa", "exa_mcp"))  # 同次查证不重复调用同一家。
            if from_plan:
                used_in_plan.update(("exa", "exa_mcp"))
        if filtered:
            result = replace(result, items=filter_items(result.items, request), answer=None)
        if needle:
            result = replace(result, items=[it for it in result.items
                             if any(needle in value.casefold()
                                    for value in (it.title, it.snippet, it.url) if value)],
                             answer=None)
        new_evs = normalize(result)
        if not new_evs and request.require_citations:
            result = replace(result, answer=None)
        if not new_evs and not result.answer:
            misses[query_key] = misses.get(query_key, 0) + 1
        batch_id = trace.rounds + 1
        for e in new_evs:
            e.batch = batch_id
        if from_plan:
            if new_evs or result.answer:
                trace.covered_subqueries += 1
            # 不能把无命中的对象当成已搜完。预算紧时仍给其余对象留一次机会。
            if (new_evs or result.answer or misses.get(query_key, 0) >= 3
                    or budget.max_queries - budget.used_queries < len(pending) - pending_idx):
                pending_idx += 1
        results.append(result)
        trace.providers_used.append(pname)
        trace.capabilities_used.append(cap)
        trace.queries += 1
        trace.rounds += 1

        # 决策平面 Source Policy：证据层归一化 + 权威度赋值
        # （子查询/gap 定了来源偏好时，给本轮新证据打标，排序时该来源优先）
        if current_pref and current_pref != "web":
            for e in new_evs:
                e.source_pref = current_pref
        # Rank within each result set before the global cap, so a late official
        # hit does not vanish behind early mirrors or third-party summaries.
        new_evs = _rank_evidence(loop_query, apply_source_policy(request.query, new_evs))
        evidences = dedupe(evidences + new_evs, request.max_results)
        evidences = apply_source_policy(request.query, evidences)

        # 计划内的子查询还没搜完 → 继续（保证每个对象都被覆盖，不提前判足够）
        if pending_idx < len(pending):
            continue
        if misses.get(query_key, 0) >= 3:
            trace.stop_reason = "no_matching_evidence"
            break
        if deep and request.max_results < 2 and evidences:
            trace.stop_reason = "result_limit"
            break
        # 足够？→ 停止
        enough = assess(request.query, evidences, results, level) and bool(
            evidences or not request.require_citations)
        check_gap = (deep and not needle and Defaults.GAP_MODEL_ENABLED and not model_gap_checked
                     and budget.can_escalate() and time.monotonic() < deadline - 3.0)
        if enough and not (level == SearchLevel.S4 and check_gap):
            trace.stop_reason = "sufficient_information"
            break
        if not budget.can_escalate():
            trace.stop_reason = "budget_exhausted"
            break
        # 不够 → 先规则找机械缺口
        last_gap = detect_gap(request.query, evidences, results, level, budget)
        if not evidences and request.require_citations:
            last_gap = InfoGap("缺少可引用的网页", importance=0.9)
        # 读同一页无法增加来源数量。先用其他引擎交叉检索，不提前抓页或请求模型。
        if last_gap and (not evidences or (deep and len(evidence_sources(evidences)) < 2)):
            trace.last_gap = last_gap.to_dict()
            continue
        # 读页闭环：S3/S4 且已有 URL 但 snippet 不足 → 抓 1-2 页补正文
        if last_gap is not None and deep and not needle \
                and budget.can_continue \
                and time.monotonic() < deadline - 2.0:
            with timing.until(time.monotonic() + 4):
                fetched, fetched_any = _fetch_missing_pages(evidences, results)
            if fetched_any:
                evidences = dedupe(evidences + fetched, request.max_results)
                evidences = apply_source_policy(request.query, evidences)
                if assess(request.query, evidences, results, level):
                    trace.stop_reason = "sufficient_information"
                    break
        # 深度档 + 模型启用 → 用模型判语义缺口（规则机械判断之外，决定"值不值得继续"）
        if check_gap and time.monotonic() < deadline - 3.0:
            model_gap_checked = True
            model_gap = detect_gap_with_model(request.query, evidences, results)
            if model_gap is not None:
                last_gap = model_gap  # 模型缺口覆盖规则缺口（更了解语义还缺什么）
        # 补搜价值判断：importance 达标 且 expected_value 达标（价值 > 成本）
        if last_gap is None or last_gap.importance < 0.5 \
                or last_gap.expected_value < 0.5:
            trace.stop_reason = "sufficient_information" if enough else "no_clear_gap"
            break
        # 有缺口 → 记录并继续循环（预算不足时顶部决定 escalate）
        trace.last_gap = last_gap.to_dict()

    evidences = _rank_evidence(request.query, evidences)
    # 深度档可选用 Jev 做语义重排（失败/未启用时保持上面的排序）
    reranked = (_jev_rerank(request.query, evidences, level)
                if time.monotonic() < deadline - 2 else None)
    if reranked is not None:
        evidences = reranked
    trace.searched = bool(trace.attempted_providers or results)
    if not trace.stop_reason:
        trace.stop_reason = "budget_exhausted"
    if needle and trace.queries and not evidences:
        trace.stop_reason = "exact_not_found_in_preview"
    confidence = compute_confidence(request.query, evidences, results,
                                    level, trace.searched)

    n_prov = len(evidence_sources(evidences))
    # 版本题先读官网清单。搜索摘要会把旧补丁和预发布混在一起。
    official = None
    if not needle and not filtered and time.monotonic() < deadline - 2.0:
        try:
            official = lookup_official_release(request.query)
        except Exception:
            official = None
    if official:
        fact_answer, fact = official
        evidences = [fact] + [e for e in evidences if e.url != fact.url]
        evidences = evidences[:request.max_results]
        answer, answer_source = fact_answer, "official_release"
    else:
        answer, answer_source = None, ""
    # 答案：优先用 Provider 自带的（问答型源/官方搜索自带长摘要）；
    # 没有就本地合成——实测一半以上的搜索只有证据没有答案，用户得自己读。
    if not official:
        answer = _pick_answer(results)
        answer_source = "provider" if answer else ""
    mismatch = bool(answer) and _lang_mismatch(request.query, answer)
    # 该不该合成：没答案 → 要；答案是错语种 → 也要（换成本地语言重写）。
    # 自动浅搜和经济档优先直接交回网页片段，避免免费搜索后每次都调用模型。
    explicit_synth = os.environ.get("SEARCHBRAIN_SYNTH", "").lower() in ("1", "true", "on", "yes")
    want_synth = not needle and (not answer or mismatch) and len(evidences) >= 3 \
        and time.monotonic() < deadline - 3.0
    if want_synth and (deep or request.mode == SearchMode.BALANCED or explicit_synth):
        synth = _synthesize_answer(request.query, evidences, deadline)
        if synth:
            answer, answer_source = synth, "synthesized"
    trace.answer_source = answer_source
    confidence = adjust_confidence(confidence, answer, evidences)
    if official:
        confidence = max(confidence, 0.9)
    trace.latency_ms = round((time.monotonic() - started) * 1000)
    resp = SearchResponse(query=request.query,
                          answer=answer,
                          results=evidences,
                          trace=trace,
                          confidence=confidence,
                          cross_validated=n_prov >= 2)
    # 用量日志（token 明细从各 Provider 的 raw_metadata 汇总，不阻塞主流程）
    try:
        sb_tokens = {}
        for r in results:
            tk = r.raw_metadata.get("tokens") if isinstance(r.raw_metadata, dict) else None
            if tk:
                sb_tokens[r.provider] = sb_tokens.get(r.provider, 0) + tk
        _usage.record(resp, sb_tokens)
    except Exception:
        pass
    return resp
