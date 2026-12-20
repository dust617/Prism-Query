"""Evaluator：评估搜索结果的质量（confidence）。

confidence 综合：证据数量、来源类型多样性、是否有直接答案、来源权威度。
供 Agent 判断"这个答案有多可信"，也是后续 Router 调优的依据。
"""
from __future__ import annotations

import re

from .evidence import _THIN_PAGE, blended_relevance, lexical_relevance
from .models import Evidence, ProviderResult, SearchLevel
from .policy import domain_credibility

_UNCERTAIN_ANSWER = re.compile(
    r"无法确定|无法给出|未能给出|未能提供|资料不足|信息不足|未包含具体|摘要未包含|"
    r"被截断|明显矛盾|互相矛盾|暂未找到|无法核实|"
    r"cannot determine|cannot confirm|insufficient|not enough information|truncated|conflicting",
    re.I,
)
_FORUM_ANSWER = re.compile(r"发表于|【摘要】|楼主")


def compute_confidence(query: str, evidences: list[Evidence],
                       results: list[ProviderResult],
                       level: SearchLevel, searched: bool) -> float:
    if not searched or (not evidences and not any(r.answer for r in results)):
        return 0.0
    conf = 0.25  # 基础分（确实搜了）
    n = len(evidences)
    n_st = len({e.source_type for e in evidences if e.source_type != "web"})
    answers = [r.answer for r in results if isinstance(r.answer, str) and r.answer.strip()]
    has_ans = bool(answers)
    ans_rel = max(
        (lexical_relevance(query, Evidence(url="", title="", snippet=a[:500])) for a in answers),
        default=0.0,
    )
    # 证据数量：最多 +0.20
    conf += min(0.20, n * 0.04)
    # 来源类型多样性（非 web 的明确类型越多越可信）：最多 +0.18
    conf += min(0.18, n_st * 0.06)
    # 有直接答案且与问题相关：+0.12
    if has_ans and (ans_rel >= 0.15 or not evidences):
        conf += 0.12
    # 证据相关性与来源权威度：相关性低的结果不该顶出高置信度
    if evidences:
        top = evidences[:5]
        avg_rel = sum(blended_relevance(query, e) for e in top) / len(top)
        conf += min(0.15, avg_rel * 0.15)
        avg_auth = sum(e.authority for e in evidences) / len(evidences)
        conf += min(0.10, avg_auth * 0.10 * 1.6)
        creds = [domain_credibility(e.url) for e in evidences if e.url]
        creds = [c for c in creds if c is not None]
        if creds:
            conf += min(0.05, sum(creds) / len(creds) * 0.05)
        # 全部证据几乎与 query 无关时，仅靠单义/多义词擦边（如 rust 除锈）不得解除上限，
        # 需答案与查询高度重合（>=0.50）才放行。
        if avg_rel < 0.15 and ans_rel < 0.50:
            conf = min(conf, 0.45)
    return round(min(1.0, conf), 2)


def adjust_confidence(confidence: float, answer: str | None,
                      evidences: list[Evidence]) -> float:
    """壳页占多数，或答案自己承认不够/矛盾时，不许把置信度顶到接近 1。"""
    conf = confidence
    if evidences:
        thin = sum(1 for e in evidences if _THIN_PAGE.search(f"{e.title} {e.snippet}"))
        if thin / len(evidences) >= 0.5:
            conf = min(conf, 0.55)
    if answer and _UNCERTAIN_ANSWER.search(answer):
        conf = min(conf, 0.45)
    if answer and _FORUM_ANSWER.search(answer):
        conf = min(conf, 0.55)
    return round(conf, 2)
