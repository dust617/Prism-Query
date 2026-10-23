"""临时：把路由打分摊开看（直接复用 router.score_candidate，不复制公式）。

用法：python bench_scores.py
输出每个代表性查询在 S2/S4 的候选排名，以及"第二源"（首源已用掉）时偏好谁。
"""
from __future__ import annotations

import re
import sys

sys.path.insert(0, r"D:\Prism-Query\searchbrain")

from searchbrain import router as R
from searchbrain.models import SearchLevel, SearchMode, SearchRequest
from searchbrain.policy import classify_intent
from searchbrain.providers.base import available, is_open
from searchbrain.providers.register import load_providers

load_providers()
print("速度优先口径:", R._LATENCY_PRIORITY,
      "| 已注册:", ", ".join(sorted(p.name for p in available())))


def rank(query: str, level: SearchLevel, used: set[str]):
    intent = classify_intent(query)
    cap = R._INTENT_CAP.get(intent, "search_web")
    is_zh = bool(R._ZH.search(query))
    has_en = bool(re.search(r"(?<![A-Za-z0-9])[A-Z][a-zA-Z0-9]{2,}(?![A-Za-z0-9])", query))
    req = SearchRequest(query=query, mode=SearchMode.AUTO)
    is_pt = bool(R._PT_CHARS.search(query) or R._PT_WORDS.search(query))
    is_es = (not is_pt) and bool(R._ES_CHARS.search(query)
                                 or R._ES_WORDS.search(query))
    avail = [p for p in available() if not is_open(p.name)]
    cands = [p for p in avail if cap in p.capabilities and p.name not in used]
    if not cands:
        cands = [p for p in avail if "search_web" in p.capabilities and p.name not in used]
    rows = []
    for p in cands:
        s = R.score_candidate(p, intent=intent, cap=cap, is_zh=is_zh,
                              has_proper_en=has_en, level=level, used=used,
                              request=req, is_pt=is_pt, is_es=is_es)
        rows.append((s, p.name, getattr(p, "latency_class", "?")))
    rows.sort(reverse=True)
    return intent, cap, rows


CASES = [
    ("zh 通用", "2026 黑五 VPS 推荐 便宜 中国优化"),
    ("zh 官方/价格", "DeepSeek API 定价 2026 每 token 多少钱"),
    ("zh 经验/口碑", "Obsidian 同步插件 实际 使用 体验 卡顿 吗"),
    ("zh 新闻", "2026年10月 香港银行 开户 新政 收紧"),
    ("en 技术", "Exa search API pricing 2026"),
]

for label, q in CASES:
    for level in (SearchLevel.S2, SearchLevel.S4):
        intent, cap, rows = rank(q, level, set())
        picked = R.choose(q, set(), level, SearchRequest(query=q, mode=SearchMode.AUTO))
        assert not rows or rows[0][1] == picked, f"不一致 {rows[0][1]} vs {picked}"
        print(f"\n【{label}】{level.value} intent={intent} cap={cap} → {picked}")
        for s, name, lc in rows[:5]:
            print(f"   {s:>5.1f}  {name:<15} {lc}")
        if rows:
            used = {rows[0][1]}
            intent2, cap2, rows2 = rank(q, level, used)
            p2 = R.choose(q, used, level, SearchRequest(query=q, mode=SearchMode.AUTO))
            top = rows2[0] if rows2 else ("-", "-", "-")
            print(f"   ↳ 第二源 → {p2}  ({top[0] if rows2 else '-'} 分, {top[2] if rows2 else '-'})")
