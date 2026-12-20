"""离线查看候选顺序和适配分（直接复用实际路由，不调用上游）。

用法：python bench_scores.py
输出每个代表性查询在 S2/S4 的候选排名，以及"第二源"（首源已用掉）时偏好谁。
"""
from __future__ import annotations

from searchbrain import router as R
from searchbrain.models import SearchLevel, SearchRequest
from searchbrain.policy import classify_intent
from searchbrain.providers.base import available
from searchbrain.providers.register import load_providers

load_providers()
print("速度优先口径:", R._LATENCY_PRIORITY,
      "| 已注册:", ", ".join(sorted(p.name for p in available())))


CASES = [
    ("zh 通用", "2026 黑五 VPS 推荐 便宜 中国优化"),
    ("zh 官方/价格", "DeepSeek API 定价 2026 每 token 多少钱"),
    ("zh 经验/口碑", "Obsidian 同步插件 实际 使用 体验 卡顿 吗"),
    ("zh 新闻", "香港银行 开户 新政 新闻"),
    ("en 官方", "Exa search API pricing 2026"),
    ("en 技术", "GitHub microsoft playwright repository"),
    ("pt 本地", "notícias do Brasil"),
]

for label, q in CASES:
    for level in (SearchLevel.S2, SearchLevel.S4):
        req = SearchRequest(q)
        rows = R.rank_candidates(q, set(), level, req)
        print(f"\n【{label}】{level.value} {classify_intent(q)} → {R.choose(q, set(), level, req)}")
        for name, tier, score in rows[:5]:
            print(f"   {name:<15} 优先级 {tier} 适配分 {score:.1f}")
        if rows:
            print(f"   ↳ 第二源 → {R.choose(q, {rows[0][0]}, level, req)}")
