"""Query Planner：把复杂问题拆成多个子查询。

为什么需要：
    现在"比较 Tavily、Exa、Firecrawl 的优缺点"会被当成一个整体 query 扔给
    单个 Provider，可能只覆盖到其中一两个对象；拆成每对象一个子查询，能确保
    每个对象都被搜到，evidence 更全、交叉验证更可靠。

设计原则（延续项目哲学）：
    - 规则优先（零成本零延迟）、模型兜底（最便宜可用模型）、可解释
    - 只拆"明确的多对象/复杂调研"，拆不出就退回原 query（绝不为拆而拆）
    - 每个子查询带 source_type 偏好，供 Router / Source Policy 使用

拆分层级：
    1. 规则版（免费）：“比较/对比 A、B、C 的 X” → [A X, B X, C X]
    2. 模型版（便宜模型自动路由）：复杂调研/分析类问题语义拆分
    3. 兜底：原 query 单元素
"""
from __future__ import annotations

import json
import re

from . import llm
from .models import SearchLevel, SubQuery

# 对象分隔符（顿号/逗号/斜杠/以及/和/与/及/英文 and/or/vs）
# 先用占位符保护完整复合专有名词（英文斜杠缩写严格限定左右非字母数字边界，防止 OpenAI/Oracle 误匹 I/O）。
_COMPOUND_PROTECT = re.compile(
    r"(?<![A-Za-z0-9])(?:C/C\+\+|I/O|UI/UX|CI/CD)(?![A-Za-z0-9])|"
    r"和平精英|共和国|和平|饱和|温和|和谐|参与|给予|授予|与时俱进|普及|涉及|波及|及时",
    re.I,
)
_SPLIT = re.compile(r"[,，、/]|以及|和|与|及|\s+(?:and|or|vs)\s+", re.I)
# 话题噪声（只去虚词/疑问词，保留 优缺点/价格/功能 等有意义名词）
_TOPIC_NOISE = re.compile(
    r"比较|对比|哪个|哪家|谁|更适合|谁更好|该选|推荐|的|有|有什么|"
    r"怎么样|如何|吗|呢|[?？]",
    re.I,
)
_OFFICIAL_HINT = re.compile(
    r"[,，;；]?\s*(?:(?:优先|只看|请找|查找|引用)\s*(?:官方文档|官网)|(?:prefer|use)\s+official\s+(?:docs|documentation))",
    re.I,
)


# 复杂信号：规则拆不出、但值得用模型语义拆分的调研/分析/比较类问题
_MODEL_WORTHY = re.compile(
    r"分析|调研|研究|比较|对比|格局|趋势|机会|推荐|评估|盘点|"
    r"哪个|区别|优缺点|市场|行业|竞争|选型|报告|vs",
    re.I,
)
# 模型拆分的系统提示词（输出结构化子查询 + 来源偏好）
_SPLIT_SYSTEM = (
    "你是搜索任务的查询规划器。把用户问题拆成 2-4 个更聚焦、可独立搜索的子查询，"
    "每个子查询标注一个偏好的来源类型（official/community/social/news/technical/web）。"
    "只输出 JSON，不要输出任何其他文字。"
)


def _split_compare(query: str) -> tuple[list[str], str]:
    """尝试拆分比较型 query，返回 (对象列表, 话题)。失败返回 ([], '')。"""
    q = query
    # 去掉比较前缀（比较/对比/compare/versus）
    m = re.match(r"^(?:比较|对比|compare|versus)\s*[:：]?\s*(.+)", q, re.I)
    body = m.group(1) if m else q
    # 话题边界词：的/哪个/哪家/谁/优缺点/区别/差异/价格/功能/推荐/怎么样
    b = re.search(r"(?:的|哪个|哪家|谁|优缺点|区别|差异|价格|功能|推荐|怎么样)", body)
    seg = body[:b.start()] if b else body
    topic_raw = body[b.start():] if b else ""
    # 话题：去掉噪声后剩余（如 优缺点/价格/桌面应用）
    topic = _TOPIC_NOISE.sub(" ", topic_raw)
    topic = re.sub(r"\s+", " ", topic).strip()
    # 对象段按分隔符切（先遮罩完整复合词，切完还原）
    saved: list[str] = []

    def _mask(match: re.Match) -> str:
        idx = len(saved)
        saved.append(match.group(0))
        return f"\x00M{idx}\x00"

    masked_seg = _COMPOUND_PROTECT.sub(_mask, seg)
    parts = []
    for p in _SPLIT.split(masked_seg):
        p = p.strip()
        if not p:
            continue
        for idx, orig in enumerate(saved):
            p = p.replace(f"\x00M{idx}\x00", orig)
        parts.append(p)
    if len(parts) < 2:
        return [], ""
    # 对象须为简单词/短语，避免把句子碎片当对象
    for p in parts:
        if len(p) > 30 or re.search(r"[，。！？；：、]", p):
            return [], ""
    return parts, topic


def _rule_plan(query: str) -> list[str]:
    """规则拆分。拆不出返回空（由调用方回退原 query）。"""
    subjects, topic = _split_compare(query)
    if not subjects:
        return []
    if _OFFICIAL_HINT.search(topic):
        topic = _OFFICIAL_HINT.sub(" ", topic).strip(" ,，;；")
        subs = [f"{s} official documentation {topic}".strip() for s in subjects]
    else:
        subs = [f"{s} {topic}".strip() for s in subjects]
    # 拆分后与原 query 相同则无意义
    if len(subs) < 2 or subs == [query]:
        return []
    return subs


def _model_plan(query: str) -> list[SubQuery] | None:
    """用最便宜可用模型做语义拆分；失败返回 None（由调用方回退）。"""
    prompt = (
        f"用户问题: {query}\n\n"
        f"请输出 JSON（字段说明）: "
        f'{{"sub_queries": [{{"query": "子查询", '
        f'"source_type": "official/community/social/news/technical/web"}}]}}\n'
        f"要求: 子查询互相独立、能独立搜索；source_type 表示该子查询最该信"
        f"哪类来源；如果问题本身已是单个简单问题，返回空数组。"
    )
    # race=True：三家并发；串行会被卡住的方舟入口吃掉全部预算（见 llm.call）。
    text = llm.call(prompt, system=_SPLIT_SYSTEM, max_tokens=400,
                    temperature=0.2, budget_s=6, timeout=6, race=True)
    if not text:
        return None
    return _parse_subqueries(text, query)


def _parse_subqueries(text: str, original: str) -> list[SubQuery] | None:
    """从模型输出提取子查询 JSON；不足 2 个或无效应返回 None。"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out: list[SubQuery] = []
    rows = data.get("sub_queries")
    if not isinstance(rows, list):
        return None
    seen = {original.strip().casefold()}
    for s in rows:
        if not isinstance(s, dict):
            continue
        q = s.get("query")
        if not isinstance(q, str) or not q.strip() or q.strip().casefold() in seen:
            continue
        q = q.strip()
        seen.add(q.casefold())
        st = str(s.get("source_type", "web")).strip().lower()
        if st not in ("official", "community", "social", "news", "technical",
                      "web"):
            st = "web"
        out.append(SubQuery(text=q, source_type=st))
        if len(out) == 4:
            break
    return out if len(out) >= 2 else None


def plan(query: str, level: SearchLevel) -> list[SubQuery]:
    """把 query 拆成子查询列表。

    - S1/S2 简单问题不拆（成本敏感，单次搜索足够）
    - S3/S4：规则版（免费）优先，复杂问题用最便宜模型兜底，拆不出回原 query
    """
    # 只在较深档位考虑拆分；简单事实问题不值得拆
    if level not in (SearchLevel.S3, SearchLevel.S4):
        return [SubQuery(text=query)]
    # 1) 规则版：多对象比较/选择（免费、快、可解释）
    subs = _rule_plan(query)
    if subs:
        pref = "official" if _OFFICIAL_HINT.search(query) else "web"
        return [SubQuery(text=s, source_type=pref) for s in subs]
    # 2) 模型版：复杂问题语义拆分（最便宜可用模型，失败回退原 query）
    if _MODEL_WORTHY.search(query):
        model_subs = _model_plan(query)
        if model_subs:
            return model_subs
    # 3) 兜底：不拆
    return [SubQuery(text=query)]
