"""Trigger 与 Depth/Budget 单元测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain.depth import Budget, decide_level, compute_depth_score
from searchbrain.models import SearchLevel, SearchMode
from searchbrain.trigger import compute_need_score, is_time_sensitive


class TriggerTests(unittest.TestCase):
    def test_stable_knowledge_scores_low(self) -> None:
        need, _, _ = compute_need_score("解释什么是TCP")
        self.assertLess(need, 0.35)

    def test_fresh_price_scores_high(self) -> None:
        need, _, _ = compute_need_score("OpenAI 最新模型价格")
        self.assertGreaterEqual(need, 0.5)

    def test_time_sensitive_detection(self) -> None:
        self.assertTrue(is_time_sensitive("现在价格多少"))
        self.assertTrue(is_time_sensitive("2026年最新版本"))
        self.assertFalse(is_time_sensitive("解释什么是TCP"))
        self.assertFalse(is_time_sensitive("证明勾股定理"))

    # ---- v2：真实 agent 查询回归（2026-09 实测 7/15 漏判后补） ----

    def test_release_question_scores_high(self) -> None:
        """出了没有/新特性/changelog 等发布类问句必须触发。"""
        for q in ("Windows 12 出了没有", "react 19 新特性有哪些",
                  "playwright 1.49 changelog 内容", "Python 3.14 有什么新东西"):
            need, _, _ = compute_need_score(q)
            self.assertGreaterEqual(need, 0.35, q)

    def test_experience_question_scores_high(self) -> None:
        """体验/踩坑/稳定性类问句必须触发。"""
        for q in ("GLM-5.3-flash 实际体验怎么样", "tailwind v4 迁移有坑吗",
                  "dsh 现在能稳定跑 claude 吗"):
            need, _, _ = compute_need_score(q)
            self.assertGreaterEqual(need, 0.35, q)

    def test_stable_comparison_stays_low(self) -> None:
        """稳定知识的概念比较不触发（灰区交给小模型仲裁）。"""
        for q in ("TCP 和 UDP 有什么区别", "比较两种数据库的一致性模型"):
            need, _, _ = compute_need_score(q)
            self.assertLess(need, 0.35, q)

    def test_math_and_writing_penalty(self) -> None:
        """计算/创作/本地代码类保持强负向。"""
        for q in ("计算 23 乘以 17", "写一首关于春天的诗",
                  "写一个 Python 爬虫示例"):
            need, _, _ = compute_need_score(q)
            self.assertLess(need, 0.35, q)

    def test_version_number_is_specific(self) -> None:
        """版本号实体计入 specific 维度；纯整数运算题不误计。"""
        need, dims, _ = compute_need_score("python 1.49 和 3.14 的性能")
        self.assertGreaterEqual(dims["specific"], 1.0)
        need2, dims2, _ = compute_need_score("计算 23 乘以 17")
        self.assertEqual(dims2["specific"], 0.0)
        self.assertLess(need2, 0.35)


class DepthTests(unittest.TestCase):
    def test_mode_maps_to_fixed_levels(self) -> None:
        self.assertEqual(decide_level(1.0, 1.0, SearchMode.ECONOMY), SearchLevel.S1)
        self.assertEqual(decide_level(1.0, 1.0, SearchMode.BALANCED), SearchLevel.S2)
        self.assertEqual(decide_level(1.0, 1.0, SearchMode.QUALITY), SearchLevel.S3)
        self.assertEqual(decide_level(1.0, 1.0, SearchMode.DEEP), SearchLevel.S4)

    def test_depth_score_increases_for_research_terms(self) -> None:
        self.assertGreater(compute_depth_score("分析行业竞争格局"), 0.0)
        self.assertEqual(compute_depth_score("解释TCP"), 0.0)


class BudgetTests(unittest.TestCase):
    def test_initial_budget_then_escalate(self) -> None:
        b = Budget(SearchLevel.S1)
        self.assertTrue(b.can_continue)
        b.consume(1)
        self.assertFalse(b.can_continue)
        self.assertTrue(b.can_escalate())
        b.escalate()
        self.assertTrue(b.can_continue)
        self.assertTrue(b.escalated)

    def test_max_queries_caps_escalation(self) -> None:
        b = Budget(SearchLevel.S1, max_queries=2)
        b.consume(1)
        b.escalate()
        b.consume(1)
        self.assertFalse(b.can_escalate())

    def test_cost_limit_stops_continue(self) -> None:
        b = Budget(SearchLevel.S4, max_cost=0.01)
        b.consume(1, cost=0.02)
        self.assertFalse(b.can_continue)


if __name__ == "__main__":
    unittest.main()
