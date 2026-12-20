"""临时：验收整轮超时（SEARCHBRAIN_TOTAL_TIMEOUT_S）与 S1 兜底合成。

用法：
    python bench_timeout.py                 # 默认超时，看正常耗时
    $env:SEARCHBRAIN_TOTAL_TIMEOUT_S=8; python bench_timeout.py   # 压到 8s
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from searchbrain.models import SearchMode  # noqa: E402
from searchbrain.orchestrator import search  # noqa: E402

print("TOTAL_TIMEOUT_S =", os.environ.get("SEARCHBRAIN_TOTAL_TIMEOUT_S", "默认"))

for label, q, mode in [
    ("S1 无答案兜底（葡语）", "microdrama novela vertical Brasil plataformas 2026 dados", SearchMode.AUTO),
    ("S4 深档", "2026 巴西 短剧 出海 平台 收入 用户 付费 数据", SearchMode.DEEP),
]:
    t0 = time.monotonic()
    resp = search(q, mode=mode)
    ms = (time.monotonic() - t0) * 1000
    tr = resp.trace
    print(f"\n【{label}】{tr.level} {ms:.0f}ms stop={tr.stop_reason} "
          f"answer_source={tr.answer_source or '-'} ev={len(resp.results)} "
          f"providers={tr.providers_used}")
    print(f"  answer({len(resp.answer or '')} 字): {(resp.answer or '-')[:70]}")
