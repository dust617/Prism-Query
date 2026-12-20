"""临时性能剖析：deep 模式下时间花在谁身上（模型调用 / provider / 抓页 / 重排）。

用法：python bench_deep_profile.py "<问题>" [mode]
不打印任何凭据；只输出每段耗时。
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from searchbrain import llm as llm_mod  # noqa: E402
from searchbrain import orchestrator as orch  # noqa: E402
from searchbrain.models import SearchMode  # noqa: E402
from searchbrain.providers.base import available  # noqa: E402
from searchbrain.providers.register import load_providers  # noqa: E402

_marks: list[tuple[str, float, float]] = []
_t0 = time.monotonic()


def _wrap(module, fname, label):
    orig = getattr(module, fname)

    def inner(*a, **kw):
        s = time.monotonic()
        try:
            return orig(*a, **kw)
        finally:
            _marks.append((label, s - _t0, time.monotonic() - s))

    setattr(module, fname, inner)
    return orig


# 1) 小模型调用（planner / gap_model / trigger_model 都走 llm.call）
_orig_llm_call = llm_mod.call


def _timed_llm_call(prompt, system="", max_tokens=600, temperature=0.2,
                    timeout=None, budget_s=None, race=False):
    s = time.monotonic()
    try:
        return _orig_llm_call(prompt, system, max_tokens, temperature,
                              timeout=timeout, budget_s=budget_s, race=race)
    finally:
        label = (f"llm.call(t={timeout or '默认'},budget={budget_s or '-'}"
                 f"{',race' if race else ''})")
        _marks.append((label, s - _t0, time.monotonic() - s))


llm_mod.call = _timed_llm_call

# 2) 编排层关键步骤
_wrap(orch, "_rank_evidence", "rerank(_rank_evidence)")
_wrap(orch, "_jev_rerank", "jev_rerank")
_wrap(orch, "_fetch_missing_pages", "fetch_pages(读页闭环)")
# 主循环里按名字导入的函数：patch 模块属性才能生效
_wrap(orch, "search_with_retry", "provider search(单源)")
_wrap(orch, "plan", "plan(拆子查询)")
_wrap(orch, "compute_need_score", "need_score(触发判断)")
_wrap(orch, "detect_gap", "detect_gap(规则缺口)")
_wrap(orch, "detect_gap_with_model", "detect_gap_with_model(模型缺口)")
_wrap(orch, "assess", "assess(是否足够)")

# 3) 每个 provider 的 search —— 按类打补丁，注册表重建也覆盖
load_providers()
_seen_classes: set[int] = set()
for p in available():
    cls = type(p)
    if id(cls) in _seen_classes:
        continue
    _seen_classes.add(id(cls))
    orig_cls_search = cls.search

    def make_cls(orig, cname):
        def inner(self, req):
            s = time.monotonic()
            try:
                return orig(self, req)
            finally:
                _marks.append((f"provider:{self.name}", s - _t0,
                               time.monotonic() - s))
        return inner

    cls.search = make_cls(orig_cls_search, cls.__name__)

query = sys.argv[1] if len(sys.argv) > 1 else "测试"
mode = SearchMode(sys.argv[2] if len(sys.argv) > 2 else "deep")

start = time.monotonic()
resp = orch.search(query, mode=mode)
total = time.monotonic() - start

print(f"\n总耗时 {total*1000:.0f}ms  档位={resp.trace.level} "
      f"provider={','.join(resp.trace.providers_used)} "
      f"queries={resp.trace.queries} stop={resp.trace.stop_reason}")
print(f"\n{'阶段':<32}{'起始s':>8}{'耗时ms':>10}")
busy = 0.0
for label, at, dur in _marks:
    print(f"{label:<32}{at:>8.2f}{dur*1000:>10.0f}")
    busy += dur
print(f"\n可归因合计 {busy*1000:.0f}ms / 总 {total*1000:.0f}ms "
      f"（未归因 {max(0,(total-busy))*1000:.0f}ms）")
