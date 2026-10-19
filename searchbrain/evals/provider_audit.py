"""最小真实渠道审计：每个已注册 Provider 只发一次直接请求。

刻意不走 orchestrator retry，以免故障时隐式消耗多次额度；输出不包含凭据或完整回答。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain.models import SearchRequest
from searchbrain.providers.base import available, error_of
from searchbrain.providers.register import load_providers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--only", nargs="*", help="只测指定 provider")
    args = parser.parse_args()

    load_providers()
    selected = [p for p in available() if not args.only or p.name in args.only]
    rows = []
    for provider in selected:
        started = time.monotonic()
        result = provider.search(SearchRequest(query=args.query, max_results=args.max_results))
        urls = [item.url for item in result.items if item.url]
        domains = sorted({urlsplit(url).hostname or "" for url in urls})
        rows.append({
            "provider": provider.name,
            "ok": not bool(error_of(result)),
            "latency_ms": round((time.monotonic() - started) * 1000),
            "items": len(result.items),
            "has_answer": bool(result.answer and result.answer.strip()),
            "unique_domains": len(domains),
            "domains": domains[:5],
            "estimated_cost": result.estimated_cost,
            "error": error_of(result)[:160],
        })
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
