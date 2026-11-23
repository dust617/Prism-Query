"""Evaluator：评估搜索结果的质量（confidence）。

confidence 综合：证据数量、来源类型多样性、是否有直接答案、来源权威度。
供 Agent 判断"这个答案有多可信"，也是后续 Router 调优的依据。
"""
from __future__ import annotations

import re

from .evidence import _THIN_PAGE
from .models import Evidence, ProviderResult, SearchLevel
from .policy import domain_credibility

_UNCERTAIN_ANSWER = re.compile(r"无法确定|资料不足|明显矛盾|互相矛盾")
_FORUM_ANSWER = re.compile(r"发表于|【摘要】|楼主")


def compute_confidence(query: str, evidences: list[Evidence],
                       results: list[ProviderResult],
                       level: SearchLevel, searched: bool) -> float:
    if not searched or (not evidences and not any(r.answer for r in results)):
        return 0.0
    conf = 0.30  # 基础分（确实搜了）
    n = len(evidences)
    n_st = len({e.source_type for e in evidences if e.source_type != "web"})
    has_ans = any(r.answer for r in results)
    # 证据数量：最多 +0.25
    conf += min(0.25, n * 0.05)
    # 来源类型多样性（非 web 的明确类型越多越可信）：最多 +0.20
    conf += min(0.20, n_st * 0.07)
    # 有直接答案：+0.15（问答型 Provider 的总结）
    if has_ans:
        conf += 0.15
    # 来源权威度（Source Policy 已按问题类型赋值）：最多 +0.10
    if evidences:
        avg_auth = sum(e.authority for e in evidences) / len(evidences)
        conf += min(0.10, avg_auth * 0.10 * 2)
        # Domain 级可信度：高信誉来源（官方站/技术社区/主流媒体）多 → 略增
        creds = [domain_credibility(e.url) for e in evidences if e.url]
        creds = [c for c in creds if c is not None]
        if creds:
            conf += min(0.05, sum(creds) / len(creds) * 0.05)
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
