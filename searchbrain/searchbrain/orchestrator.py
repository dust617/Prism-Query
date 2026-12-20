"""SearchBrain 主控制器：Trigger → Initial Depth → Capability Router → 搜索 → 证据评估 → 动态升级。

对外只暴露一个 search()。内部把"决策层 / 执行层 / 证据层"串起来：
    Decision Plane:  trigger / depth / policy / budget
    Execution Plane: providers（执行搜索）
    Evidence Plane:  normalize / dedupe / assess / gap
"""
from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import replace

from .config import Defaults, env_bool, normalize_search_bias
from .depth import Budget, compute_depth_score, decide_level
from .evaluator import adjust_confidence, compute_confidence
from .evidence import (_THIN_PAGE, apply_source_policy, assess, blended_relevance,
                       dedupe, detect_gap, detect_locale_lang, evidence_sources,
                       filter_items, normalize, presentation_factor)
from .gap_model import detect_gap_with_model
from .models import (Evidence, InfoGap, ProviderResult, SearchLevel,
                     SearchMode, SearchRequest, SearchResponse, SearchTrace,
                     SubQuery)
from .providers.base import (CallGuard, available, cancel_scope, get, is_failure,
                             record_timeout_failure, sanitize_result, search_with_retry)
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

_TOTAL_TIMEOUT_S = {"S1": 12.0, "S2": 22.0, "S3": 40.0, "S4": 50.0}
_PROVIDER_TIMEOUT_SHALLOW = {"fast": 8.0, "medium": 10.0, "slow": 12.0}
_PROVIDER_TIMEOUT_DEEP = {"fast": 10.0, "medium": 14.0, "slow": 24.0}
# 限制全进程在途搜索线程总数，防止超期未退出 I/O 无限堆积后台线程
_INFLIGHT_SEM = threading.BoundedSemaphore(16)

_SYNTH_SYSTEM = ("你是严谨的检索助手。只能根据给定资料作答，不得编造；"
                 "资料不足就直说还缺什么。")
_SYNTH_MAX_ITEMS = 6
_SYNTH_SNIPPET_CHARS = 500
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _provider_timeout_cap(provider, deep: bool) -> float:
    lc = getattr(provider, "latency_class", "medium")
    table = _PROVIDER_TIMEOUT_DEEP if deep else _PROVIDER_TIMEOUT_SHALLOW
    return table.get(lc, 12.0 if deep else 10.0)


def _lang_mismatch(query: str, answer: str) -> bool:
    """答案语种和问题对不上？"""
    if not isinstance(answer, str) or not answer:
        return False
    ratio = len(_CJK.findall(answer)) / max(1, len(answer))
    if _CJK.search(query):
        return ratio < 0.05
    return ratio > 0.30


_loaded = False
_LOADED_LOCK = threading.Lock()


def _ensure_providers() -> None:
    global _loaded
    if _loaded:
        return
    with _LOADED_LOCK:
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
    """优先取问答型 Provider 的总结；多个答案合并去重。"""
    answers = [r.answer.strip() for r in results
               if isinstance(r.answer, str) and r.answer.strip()
               and not re.search(r"发表于|【摘要】|楼主", r.answer)]
    if not answers:
        return None
    if len(answers) == 1:
        return answers[0]
    merged = [answers[0]]
    for a in answers[1:]:
        if any(_text_overlap(a, m) > 0.85 for m in merged):
            continue
        merged.append(a)
    return "\n\n---\n\n".join(merged)


def _fetch_missing_pages(evidences: list[Evidence], results: list[ProviderResult],
                        max_fetch: int = 2, min_len: int = 200) -> tuple[list[Evidence], bool]:
    """读页闭环：snippet 不足时抓关键页面补正文；逐页隔离失败并拒绝壳页覆盖。"""
    from .providers.fetch_local import fetch_web

    def _too_short(e: Evidence) -> bool:
        limit = max(min_len, 350) if e.source_type in ("official_docs", "technical") else min_len
        return bool(e.url) and len(e.snippet) < limit

    cands = sorted(
        [e for e in evidences if _too_short(e)],
        key=lambda e: (e.source_type == "official_docs", e.relevance), reverse=True)[:max_fetch]
    if not cands:
        return [], False
    added = []
    for e in cands:
        try:
            body, source = fetch_web(e.url)
        except Exception:
            continue
        if not isinstance(body, str) or len(body.strip()) <= 100:
            continue
        if _THIN_PAGE.search(body[:400]):
            continue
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
    """答案该用哪种语言写（复用统一语种检测，避免 .com 域名误判葡语）。"""
    lang = detect_locale_lang(query)
    if lang == "zh":
        return "中文"
    if lang == "pt":
        return "巴西葡萄牙语（pt-BR）"
    if lang == "es":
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
    """证据 → 答案（Provider 没给 answer 时兜底）。竞速只接纳长度达标的有效文本。"""
    if not evidences:
        return None
    if not env_bool("SEARCHBRAIN_SYNTH", True):
        return None
    remain = deadline - time.monotonic()
    if remain < 3.0:
        return None
    budget = min(8.0, remain)
    try:
        text = _llm.call(
            _synth_prompt(query, evidences), system=_SYNTH_SYSTEM,
            max_tokens=700, temperature=0.2,
            budget_s=budget, timeout=min(6.0, budget), race=True,
            validator=lambda t: len(t.strip()) >= 40,
        )
        cleaned = text.strip() if isinstance(text, str) else ""
    except Exception:
        return None
    return cleaned if len(cleaned) >= 40 else None


def _rank_evidence(query: str, evidences: list[Evidence]) -> list[Evidence]:
    """证据排序：相关性 60% + 来源权威度 40%。"""
    prefer_official = classify_intent(query) == "official"

    def _key(e: Evidence):
        base = 0.6 * blended_relevance(query, e) + 0.4 * e.authority
        if prefer_official and e.source_type == "official_docs" and base >= 0.6:
            base += 0.15
        return base * presentation_factor(query, e)
    return sorted(evidences, key=_key, reverse=True)


_RERANK_CRITERIA = ["完全无关", "略相关", "相关", "高度相关"]
_RERANK_MAX_ITEMS = 8
_RERANK_TIMEOUT_S = 8.0


def _jev_rerank(query: str, evidences: list[Evidence],
                level: SearchLevel) -> list[Evidence] | None:
    """用 Jev 给证据打语义相关分并重排（仅深度档，一次请求评多条）。"""
    if level not in (SearchLevel.S3, SearchLevel.S4):
        return None
    if len(evidences) < 3:
        return None
    if not env_bool("SEARCHBRAIN_JEV_RERANK", True):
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


def _call_with_hard_deadline(provider, req_copy: SearchRequest,
                             call_deadline: float, pname: str) -> ProviderResult:
    """以硬截止运行单次 Provider 搜索；超期立即记入熔断器、置取消标记并放行主线程（不阻塞进程退出）。"""
    left = call_deadline - time.monotonic()
    if left <= 0:
        return ProviderResult(provider=pname, query=req_copy.query,
                              raw_metadata={"error": "time budget exhausted"})
    if not _INFLIGHT_SEM.acquire(timeout=min(0.2, left)):
        return ProviderResult(provider=pname, query=req_copy.query,
                              raw_metadata={"error": "too many inflight searches"})

    done = threading.Event()
    guard = CallGuard()
    box: list[ProviderResult] = []

    def _worker():
        try:
            with timing.until(call_deadline), cancel_scope(guard):
                box.append(search_with_retry(provider, req_copy))
        except Exception as exc:
            box.append(ProviderResult(
                provider=pname, query=req_copy.query,
                raw_metadata={"error": str(exc)[:200] or type(exc).__name__}))
        finally:
            _INFLIGHT_SEM.release()
            done.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    wait_s = max(0.05, call_deadline - time.monotonic())
    if done.wait(timeout=wait_s) and box:
        return box[0]
    record_timeout_failure(pname, guard)
    return ProviderResult(provider=pname, query=req_copy.query,
                          raw_metadata={"error": "provider hard timeout"})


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
    bias = normalize_search_bias(request.search_bias, Defaults.SEARCH_BIAS)
    need_eff = min(1.0, need_score * bias)
    trace.need_score = need_eff
    trace.search_bias = bias
    if need_eff < Defaults.NEED_THRESHOLD and request.mode != SearchMode.AUTO:
        trace.trigger_model = "explicit_mode"
    elif need_eff < Defaults.NEED_THRESHOLD:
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
    _ensure_providers()
    level = decide_level(need_score, trace.depth_score, request.mode)
    trace.level = level.value
    budget = Budget(level, cost_limit, query_limit)
    deadline = min(started + _total_timeout(level), timing.deadline())
    with timing.until(deadline):
        return _execute(request, trace, budget, started, deadline, cost_limit)


def _execute(request: SearchRequest, trace: SearchTrace, budget: Budget,
             started: float, deadline: float,
             explicit_cost_limit: float | None = None) -> SearchResponse:
    level = budget.level

    results: list[ProviderResult] = []
    evidences: list[Evidence] = []
    used_by_query: dict[str, set[str]] = {}
    misses: dict[str, int] = {}
    used_in_plan: set[str] = set()
    last_gap: InfoGap | None = None
    provider_failed = False
    model_gap_checked = False
    raw_pending = (plan(request.query, level) if budget.max_queries > 1
                   else [SubQuery(text=request.query)])
    if len(raw_pending) > budget.max_queries:
        raw_pending = [SubQuery(text=request.query)]
    # 给每个计划子查询分配稳定槽位 ID（1..planned_total），用于核对最终留存覆盖数。
    planned_total = len(raw_pending)
    pending: list[tuple[int, SubQuery]] = [(i + 1, sq) for i, sq in enumerate(raw_pending)]
    pending_idx = 0
    trace.planned_subqueries = planned_total
    answer_only_covered_slots: set[int] = set()
    unschedulable_subqueries = 0
    exact = (request.exact or "").strip()
    needle = exact.casefold()
    filtered = bool(request.domains or request.exclude_domains or request.freshness_days)
    deep = level in (SearchLevel.S3, SearchLevel.S4)
    current_pref: str = ""

    def _choose_within_budget(lq: str, excluded: set[str]) -> str | None:
        if explicit_cost_limit is None:
            return choose(lq, excluded, level, request)
        rem_cost = max(0.0, explicit_cost_limit - budget.used_cost)
        try:
            return choose(lq, excluded, level, request, rem_cost)
        except TypeError:
            # 兼容仅接 4 参数的测试 mock
            return choose(lq, excluded, level, request)

    def _retained_plan_coverage() -> int:
        if planned_total <= 0:
            return 0
        kept = {
            e.batch for e in evidences
            if 1 <= e.batch <= planned_total
            and not _THIN_PAGE.search(f"{e.title} {e.snippet}")
        }
        if not request.require_citations:
            kept |= answer_only_covered_slots
        return len(kept)

    def _locked_plan_slots(evs: list[Evidence]) -> int:
        """实际被有效（非壳页）网页占用的计划槽位数（与 dedupe preserve_batches 保底段一一对应）。"""
        if planned_total <= 1:
            return 0
        return len({
            e.batch for e in evs
            if 1 <= e.batch <= planned_total
            and not _THIN_PAGE.search(f"{e.title} {e.snippet}")
        })

    def _effective_results(evs: list[Evidence]) -> list[ProviderResult]:
        """要求引用时，仅保留在最终留存有效（非壳页）证据中实际产出引用的调用结果。"""
        if not request.require_citations:
            return results
        kept_calls = {
            e.origin_call for e in evs
            if e.origin_call >= 0 and e.url
            and not _THIN_PAGE.search(f"{e.title} {e.snippet}")
        }
        return [r for idx, r in enumerate(results) if idx in kept_calls]

    def _ingest(result: ProviderResult, pname: str, cap: str, loop_query: str,
                query_key: str, pref: str, plan_slot: int | None) -> bool:
        nonlocal evidences
        result = sanitize_result(result, fallback_name=pname, fallback_query=loop_query)
        if pname in {"exa", "exa_mcp"} and result.items:
            used_by_query.setdefault(query_key, set()).update(("exa", "exa_mcp"))
            if plan_slot is not None:
                used_in_plan.update(("exa", "exa_mcp"))
        if filtered:
            result = replace(result, items=filter_items(result.items, request), answer=None)
        if needle:
            result = replace(result, items=[it for it in result.items
                             if any(needle in value.casefold()
                                    for value in (it.title, it.snippet, it.url) if value)],
                             answer=None)
        new_evs = normalize(result)
        usable_evs = [e for e in new_evs if not _THIN_PAGE.search(f"{e.title} {e.snippet}")]
        # 要求引用时，无有效（非壳页）网页支撑的 answer 不得放行，防止仅壳页+answer 误计覆盖
        if not usable_evs and request.require_citations:
            result = replace(result, answer=None)
        matched = bool(usable_evs or result.answer)
        if not matched:
            misses[query_key] = misses.get(query_key, 0) + 1
        call_idx = len(results)
        batch_id = plan_slot if plan_slot is not None else (planned_total + trace.rounds + 1)
        for e in new_evs:
            e.batch = batch_id
            e.origin_call = call_idx
        if plan_slot is not None and not usable_evs and result.answer and not request.require_citations:
            answer_only_covered_slots.add(plan_slot)
        results.append(result)
        trace.providers_used.append(pname)
        trace.capabilities_used.append(cap)
        trace.queries += 1
        trace.rounds += 1
        if pref and pref != "web":
            for e in new_evs:
                e.source_pref = pref
        new_evs = _rank_evidence(loop_query, apply_source_policy(request.query, new_evs))
        evidences = dedupe(evidences + new_evs, request.max_results,
                           preserve_batches=planned_total if planned_total > 1 else 0)
        evidences = apply_source_policy(request.query, evidences)
        trace.covered_subqueries = _retained_plan_coverage()
        return matched

    def _evaluate_after_plan(query_key: str) -> bool:
        """统一轮后停机/补搜评估（首波并发与串行主循环共用）。返回 True 表示应当结束搜索。"""
        nonlocal last_gap, model_gap_checked, evidences
        trace.covered_subqueries = _retained_plan_coverage()
        eff_results = _effective_results(evidences)
        good_count = sum(not _THIN_PAGE.search(f"{e.title} {e.snippet}") for e in evidences)
        if needle and misses.get(query_key, 0) >= 3:
            trace.stop_reason = "no_matching_evidence"
            return True
        if (planned_total > 1 and request.max_results < planned_total
                and good_count >= request.max_results):
            trace.stop_reason = "result_limit"
            return True
        if unschedulable_subqueries > 0:
            trace.stop_reason = "no_more_providers"
            return True
        plan_covered = (planned_total <= 1
                        or trace.covered_subqueries >= planned_total)
        enough = (plan_covered
                  and assess(request.query, evidences, eff_results, level)
                  and bool(evidences or not request.require_citations))
        check_gap = (deep and not needle and Defaults.GAP_MODEL_ENABLED and not model_gap_checked
                     and budget.can_escalate() and time.monotonic() < deadline - 3.0)
        if enough and not (level == SearchLevel.S4 and check_gap):
            trace.stop_reason = "sufficient_information"
            return True
        n_prov = len(evidence_sources(evidences))
        # 输出条数上限已封死后续补搜：计划槽占满 max_results 时任何 batch > planned_total 均无法留存；
        # 单题档位条数上限低于最低要求时同理，立即停在 result_limit，避免无效补搜耗尽预算。
        slots_locked = (planned_total > 1 and request.max_results > 0
                        and _locked_plan_slots(evidences) >= request.max_results)
        single_capped = (
            good_count >= request.max_results and (
                (deep and request.max_results < 2)
                or (level == SearchLevel.S4 and request.max_results < 3 and n_prov >= 2)
                or (level == SearchLevel.S2 and request.max_results < 2 and request.require_citations)
            )
        )
        if slots_locked or single_capped:
            trace.stop_reason = "sufficient_information" if enough else "result_limit"
            return True
        if not budget.can_escalate():
            trace.stop_reason = "budget_exhausted"
            return True
        last_gap = detect_gap(request.query, evidences, eff_results, level, budget)
        if not evidences and request.require_citations:
            last_gap = InfoGap("缺少可引用的网页", importance=0.9)
        if last_gap and (not evidences or (deep and n_prov < 2)):
            trace.last_gap = last_gap.to_dict()
            return False
        if last_gap is not None and deep and not needle \
                and budget.can_continue \
                and time.monotonic() < deadline - 2.0:
            with timing.until(min(deadline, time.monotonic() + 4)):
                fetched, fetched_any = _fetch_missing_pages(evidences, eff_results)
            if fetched_any:
                evidences = dedupe(evidences + fetched, request.max_results,
                                   preserve_batches=planned_total if planned_total > 1 else 0)
                evidences = apply_source_policy(request.query, evidences)
                trace.covered_subqueries = _retained_plan_coverage()
                eff_results = _effective_results(evidences)
                if (planned_total <= 1 or trace.covered_subqueries >= planned_total) \
                        and assess(request.query, evidences, eff_results, level):
                    trace.stop_reason = "sufficient_information"
                    return True
        if check_gap and time.monotonic() < deadline - 3.0:
            model_gap_checked = True
            model_gap = detect_gap_with_model(request.query, evidences, eff_results)
            if model_gap is not None:
                last_gap = model_gap
        if last_gap is None or last_gap.importance < 0.5 \
                or last_gap.expected_value < 0.5:
            trace.stop_reason = "sufficient_information" if enough else "no_clear_gap"
            return True
        trace.last_gap = last_gap.to_dict()
        return False

    # 首波并发：仅在无显式成本硬顶、预算充裕且有足够剩余时间时启用。
    skip_loop = False
    wave_cap = (min(len(pending), 3, budget.initial_queries, request.max_results)
                if request.require_citations else min(len(pending), 3, budget.initial_queries))
    if (explicit_cost_limit is None
            and wave_cap >= 2 and budget.max_queries > len(pending)
            and budget.initial_queries >= 2
            and deadline - time.monotonic() > 2.5
            and env_bool("SEARCHBRAIN_PARALLEL_PLAN", True)):
        wave_size = wave_cap
        wave = pending[:wave_size]
        jobs = []
        retry_pending: list[tuple[int, SubQuery]] = []
        wave_picked: set[str] = set()
        for slot, sq in wave:
            lq = sq.text
            if needle and needle not in lq.casefold():
                lq = f"{lq} {exact}"
            qk = lq.strip().casefold()
            used = used_by_query.setdefault(qk, set())
            cap = choose_capability(lq)
            pname = (_choose_within_budget(lq, used | wave_picked)
                     or _choose_within_budget(lq, used))
            if pname is None:
                unschedulable_subqueries += 1
                continue
            prov = get(pname)
            if prov is None:
                retry_pending.append((slot, sq))
                continue
            used.add(pname)
            used_in_plan.add(pname)
            wave_picked.add(pname)
            cache_name = ("exa_mcp" if pname == "exa" and getattr(prov, "billing", "") == "free"
                          else pname)
            cached = None if filtered else _cache.get(
                cache_name, lq, request.mode.value, request.max_results)
            jobs.append((slot, sq, lq, qk, cap, pname, prov, cache_name, cached))

        uncached = [j for j in jobs if j[8] is None]
        results_by_idx: dict[int, ProviderResult] = {}
        if uncached:
            remain_now = deadline - time.monotonic()
            wave_budget_s = max(0.5, remain_now - 1.5) if remain_now > 2.0 else max(0.2, remain_now - 0.3)
            max_cap = max(_provider_timeout_cap(j[6], deep) for j in uncached)
            wave_deadline = min(deadline - 0.5, time.monotonic() + min(max_cap, wave_budget_s))

            # 使用受全局信号量约束的守护线程（避免 ThreadPoolExecutor 在进程退出 atexit 时阻塞等待慢线程）
            wave_lock = threading.Lock()
            wave_cond = threading.Condition(wave_lock)
            pending_idxs: dict[int, tuple[str, str, CallGuard]] = {}

            def _spawn_wave_worker(idx: int, prov, req_copy: SearchRequest, cap_s: float,
                                   pname: str, guard: CallGuard):
                if not _INFLIGHT_SEM.acquire(timeout=0.2):
                    res_local = ProviderResult(provider=pname, query=req_copy.query,
                                               raw_metadata={"error": "too many inflight searches"})
                else:
                    try:
                        worker_dl = min(wave_deadline, time.monotonic() + cap_s)
                        with timing.until(worker_dl), cancel_scope(guard):
                            res_local = search_with_retry(prov, req_copy)
                    except Exception as exc:
                        res_local = ProviderResult(
                            provider=pname, query=req_copy.query,
                            raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
                    finally:
                        _INFLIGHT_SEM.release()
                with wave_cond:
                    if idx in pending_idxs:
                        results_by_idx[idx] = res_local
                        pending_idxs.pop(idx, None)
                        wave_cond.notify_all()

            for idx, job in enumerate(jobs):
                if job[8] is None:
                    _, _, lq, _, _, pname, prov, _, _ = job
                    cap_s = _provider_timeout_cap(prov, deep)
                    guard = CallGuard()
                    pending_idxs[idx] = (pname, lq, guard)
                    threading.Thread(
                        target=_spawn_wave_worker,
                        args=(idx, prov, replace(request, query=lq), cap_s, pname, guard),
                        daemon=True,
                    ).start()

            with wave_cond:
                while pending_idxs:
                    left = wave_deadline - time.monotonic()
                    if left <= 0:
                        break
                    wave_cond.wait(timeout=left)
                timed_out = list(pending_idxs.items())
                pending_idxs.clear()
            for idx, (pname, lq, guard) in timed_out:
                record_timeout_failure(pname, guard)
                results_by_idx[idx] = ProviderResult(
                    provider=pname, query=lq,
                    raw_metadata={"error": "wave timeout"})

        last_qk = ""
        for idx, (slot, sq, lq, qk, cap, pname, prov, cache_name, cached) in enumerate(jobs):
            last_qk = qk
            if cached is not None:
                trace.cache_hits += 1
                res = sanitize_result(replace(cached, provider=pname), fallback_name=pname, fallback_query=lq)
            else:
                trace.attempted_providers.append(pname)
                res = sanitize_result(
                    results_by_idx.get(idx, ProviderResult(provider=pname, query=lq, raw_metadata={"error": "wave missing"})),
                    fallback_name=pname, fallback_query=lq,
                )
                if not filtered and not is_failure(res):
                    _cache.put(cache_name, lq, request.mode.value,
                               request.max_results, replace(res, provider=cache_name))
            budget.consume(1, res.estimated_cost)
            trace.estimated_cost += res.estimated_cost
            if is_failure(res):
                provider_failed = True
                trace.failed_providers.append(pname)
                retry_pending.append((slot, sq))
                continue
            matched = _ingest(res, pname, cap, lq, qk, sq.source_type, plan_slot=slot)
            if not matched and (not needle or misses.get(qk, 0) < 3):
                retry_pending.append((slot, sq))

        pending = retry_pending + pending[wave_size:]
        pending_idx = 0
        if not pending or (request.require_citations and planned_total > 1
                           and request.max_results < planned_total
                           and _locked_plan_slots(evidences) >= request.max_results):
            skip_loop = _evaluate_after_plan(last_qk)

    while not skip_loop:
        if time.monotonic() > deadline:
            trace.stop_reason = "time_budget"
            break
        if not budget.can_continue:
            if (last_gap or provider_failed or pending_idx < len(pending)) and budget.can_escalate():
                budget.escalate()
            else:
                trace.stop_reason = "budget_exhausted"
                break

        plan_slot: int | None = None
        if last_gap and last_gap.suggested_query:
            loop_query = last_gap.suggested_query
            current_pref = last_gap.preferred_source_type or ""
        elif pending_idx < len(pending):
            plan_slot, sq = pending[pending_idx]
            loop_query = sq.text
            current_pref = sq.source_type
        else:
            loop_query = request.query
            current_pref = ""
        from_plan = plan_slot is not None
        if deadline - time.monotonic() < 0.25:
            trace.stop_reason = "time_budget"
            break
        if needle and needle not in loop_query.casefold():
            loop_query = f"{loop_query} {exact}"
        query_key = loop_query.strip().casefold()
        used = used_by_query.setdefault(query_key, set())
        cap = choose_capability(loop_query)
        excluded = used | used_in_plan if not from_plan and planned_total > 1 else used
        pname = _choose_within_budget(loop_query, excluded)
        if pname is None:
            if explicit_cost_limit is not None and budget.used_cost < explicit_cost_limit:
                # 仅因剩余成本不够支付高价源而无候选：标 budget_exhausted
                if choose(loop_query, excluded, level, request) is not None:
                    trace.stop_reason = "budget_exhausted"
                    break
            if from_plan:
                unschedulable_subqueries += 1
                if pending_idx + 1 < len(pending):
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
        # 二次成本护栏（兼容测试 mock choose）：已知固定单价超余量时拒绝执行
        if explicit_cost_limit is not None:
            unit_cost = getattr(provider, "estimated_unit_cost", 0.0) or 0.0
            if unit_cost > 0 and budget.used_cost + unit_cost > explicit_cost_limit + 1e-9:
                continue

        cache_name = ("exa_mcp" if pname == "exa" and getattr(provider, "billing", "") == "free"
                      else pname)
        result = None if filtered else _cache.get(
            cache_name, loop_query, request.mode.value, request.max_results)
        if result is not None:
            trace.cache_hits += 1
            result = sanitize_result(replace(result, provider=pname), fallback_name=pname, fallback_query=loop_query)
        else:
            trace.attempted_providers.append(pname)
            cap_s = _provider_timeout_cap(provider, deep)
            call_dl = min(deadline, time.monotonic() + cap_s)
            result = _call_with_hard_deadline(provider, replace(request, query=loop_query), call_dl, pname)
            result = sanitize_result(result, fallback_name=pname, fallback_query=loop_query)
            if not filtered and not is_failure(result):
                _cache.put(cache_name, loop_query, request.mode.value,
                           request.max_results, replace(result, provider=cache_name))
        budget.consume(1, result.estimated_cost)
        trace.estimated_cost += result.estimated_cost
        provider_failed = is_failure(result)
        if provider_failed:
            trace.failed_providers.append(pname)
            if from_plan and budget.max_queries - budget.used_queries < len(pending) - pending_idx:
                pending_idx += 1
            continue
        matched = _ingest(result, pname, cap, loop_query, query_key, current_pref, plan_slot=plan_slot)
        if from_plan:
            if (matched or (needle and misses.get(query_key, 0) >= 3)
                    or budget.max_queries - budget.used_queries < len(pending) - pending_idx):
                pending_idx += 1

        if pending_idx < len(pending):
            if not (request.require_citations and planned_total > 1
                    and request.max_results < planned_total
                    and _locked_plan_slots(evidences) >= request.max_results):
                continue
        if _evaluate_after_plan(query_key):
            break

    evidences = _rank_evidence(request.query, evidences)
    reranked = (_jev_rerank(request.query, evidences, level)
                if time.monotonic() < deadline - 2 else None)
    if reranked is not None:
        evidences = reranked
    trace.searched = bool(trace.attempted_providers or results)
    if not trace.stop_reason:
        trace.stop_reason = "budget_exhausted"
    if needle and trace.queries and not evidences:
        trace.stop_reason = "exact_not_found_in_preview"

    official = None
    if not needle and not filtered and time.monotonic() < deadline - 2.0:
        try:
            official = lookup_official_release(request.query)
        except Exception:
            official = None
    if official:
        fact_answer, fact = official
        if planned_total == 1 and fact.batch == 0:
            fact = replace(fact, batch=1)
        evidences = [fact] + [e for e in evidences if e.url != fact.url]
        evidences = evidences[:request.max_results]
        is_direct_official = fact.provider == "official"
        answer = fact_answer
        answer_source = "official_release" if is_direct_official else "release_index"
    else:
        answer, answer_source = None, ""
    if not official:
        answer = _pick_answer(_effective_results(evidences))
        answer_source = "provider" if answer else ""
    mismatch = bool(answer) and _lang_mismatch(request.query, answer)
    explicit_synth = env_bool("SEARCHBRAIN_SYNTH", False)
    synth_allowed = env_bool("SEARCHBRAIN_SYNTH", True)
    want_synth = (synth_allowed and not needle and (not answer or mismatch)
                  and len(evidences) >= 3 and time.monotonic() < deadline - 3.0)
    if want_synth and (deep or request.mode == SearchMode.BALANCED or explicit_synth):
        if (not official and _llm.has_available_candidate()
                and classify_intent(request.query) == "official"
                and time.monotonic() < deadline - 4.0
                and any(e.source_type == "official_docs" and len(e.snippet) < 400
                        for e in evidences[:3])):
            try:
                with timing.until(min(deadline, time.monotonic() + 4)):
                    fetched, fetched_any = _fetch_missing_pages(
                        evidences[:3], _effective_results(evidences), max_fetch=1, min_len=400)
                if fetched_any:
                    evidences = dedupe(evidences + fetched, request.max_results,
                                       preserve_batches=planned_total if planned_total > 1 else 0)
                    evidences = _rank_evidence(request.query, apply_source_policy(request.query, evidences))
            except Exception:
                pass
        synth = _synthesize_answer(request.query, evidences, deadline)
        if synth:
            answer, answer_source = synth, "synthesized"
        elif answer_source == "provider":
            answer = _pick_answer(_effective_results(evidences))
            answer_source = "provider" if answer else ""

    trace.answer_source = answer_source
    trace.covered_subqueries = _retained_plan_coverage()
    n_prov = len(evidence_sources(evidences))
    eff_results = _effective_results(evidences)
    confidence = compute_confidence(request.query, evidences, eff_results,
                                    level, trace.searched)
    confidence = adjust_confidence(confidence, answer, evidences)
    if official:
        fact_ev = official[1]
        floor = 0.9 if fact_ev.provider == "official" else 0.78
        confidence = max(confidence, floor)
    trace.latency_ms = round((time.monotonic() - started) * 1000)
    resp = SearchResponse(query=request.query,
                          answer=answer,
                          results=evidences,
                          trace=trace,
                          confidence=confidence,
                          cross_validated=n_prov >= 2)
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
