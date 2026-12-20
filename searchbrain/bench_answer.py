"""临时：端到端验收三件事——答案合成 / 拉美本地源 / 整轮超时。

用法：python bench_answer.py
输出每条：档位、用到的源、耗时、成本、stop_reason、answer_source、答案前 80 字。
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from searchbrain.models import SearchMode  # noqa: E402
from searchbrain.orchestrator import search  # noqa: E402

CASES = [
    ("葡语·本地市场", "microdrama novela vertical mercado Brasil 2026 assinatura", SearchMode.AUTO),
    ("中文·深档", "2026 巴西 微短剧 平台 付费率 月活 拉美 数据", SearchMode.DEEP),
    ("西语·墨西哥", "microdrama México mercado 2026 suscripción usuarios", SearchMode.AUTO),
    ("中文·快查", "Pix Automático 什么时候上线", SearchMode.AUTO),
]

for label, q, mode in CASES:
    t0 = time.monotonic()
    resp = search(q, mode=mode)
    ms = (time.monotonic() - t0) * 1000
    tr = resp.trace
    ans = (resp.answer or "").replace("\n", " ")
    print(f"\n【{label}】{tr.level} {ms:.0f}ms  stop={tr.stop_reason} "
          f"answer_source={tr.answer_source or '-'} cost=${tr.estimated_cost:.4f}")
    print(f"  providers={tr.providers_used}")
    print(f"  evidence={len(resp.results)} confidence={resp.confidence:.2f} "
          f"answer_len={len(ans)}")
    print(f"  answer: {ans[:80]}")
