"""搜索缓存：同一 query+provider 的短期结果复用（本机私有，默认 10 分钟）。

为什么需要：
    - 相同/相近问题短时间内重复搜索（Agent 重试、多轮交互）会重复花钱；
    - 缓存命中直接返回上次结果，省 token、省耗时。

安全边界：
    - 时效/价格/舆情类问题（见 trigger.is_time_sensitive）TTL 更短（默认 60s），
      避免给明显过时信息；非时效问题用长 TTL（默认 600s）。
    - TTL 可调：SEARCHBRAIN_CACHE_TTL（长）/ SEARCHBRAIN_CACHE_TTL_FRESH（短，秒）。
    - 环境变量 SEARCHBRAIN_DISABLE_CACHE=1 可整体关闭。
    - 缓存目录默认 ~/.searchbrain/cache（可用 SEARCHBRAIN_CACHE_DIR 覆盖），
      不入仓库，内容为 ProviderResult 的 JSON 序列化（无凭据）。

命中后 estimated_cost 归零、tokens 剔除，避免用量日志重复计费。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

from .config import env_bool
from .models import ProviderResult, SearchItem
from .trigger import is_time_sensitive

_DEFAULT_DIR = str(Path.home() / ".searchbrain" / "cache")
_KEY_NAME = re.compile(r"^[0-9a-f]{40}$")
_SWEEP_EVERY = 20
_SWEEP_COUNT = 0


def _dir() -> Path:
    raw = os.environ.get("SEARCHBRAIN_CACHE_DIR", "").strip()
    return Path(raw) if raw else Path(_DEFAULT_DIR)


def _ttl() -> float:
    return float(os.environ.get("SEARCHBRAIN_CACHE_TTL", "600") or "600")


def disabled() -> bool:
    return env_bool("SEARCHBRAIN_DISABLE_CACHE", False)


def _key(provider: str, query: str, mode: str, max_results: int) -> str:
    raw = f"{provider}|{query.strip().lower()}|{mode}|{max_results}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _path(key: str) -> Path:
    return _dir() / f"{key}.json"


def _to_dict(result: ProviderResult) -> dict:
    return {
        "provider": result.provider,
        "query": result.query,
        "items": [{"title": it.title, "url": it.url, "snippet": it.snippet,
                   "source": it.source, "published_at": it.published_at,
                   "score": it.score} for it in result.items],
        "answer": result.answer,
        "latency_ms": result.latency_ms,
        "estimated_cost": result.estimated_cost,
        "raw_metadata": result.raw_metadata,
    }


def _safe_finite(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        out = float(val)
    except (OverflowError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _from_dict(d: dict) -> ProviderResult:
    if not isinstance(d, dict):
        raise ValueError("invalid cached result")
    raw_items = d.get("items", [])
    if not isinstance(raw_items, list):
        raise ValueError("invalid cached items")
    items: list[SearchItem] = []
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        url = it.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        title = it.get("title")
        snippet = it.get("snippet")
        source = it.get("source")
        pub = it.get("published_at")
        score = _safe_finite(it.get("score", 0.0))
        items.append(SearchItem(
            title=title if isinstance(title, str) else url,
            url=url.strip(),
            snippet=snippet if isinstance(snippet, str) else "",
            source=source if isinstance(source, str) else "",
            published_at=pub if isinstance(pub, str) else None,
            score=score if score is not None else 0.0,
        ))
    ans = d.get("answer")
    lat = _safe_finite(d.get("latency_ms", 0))
    cost = _safe_finite(d.get("estimated_cost", 0.0))
    return ProviderResult(
        provider=d.get("provider", "") if isinstance(d.get("provider"), str) else "",
        query=d.get("query", "") if isinstance(d.get("query"), str) else "",
        items=items,
        answer=ans if isinstance(ans, str) else None,
        latency_ms=int(lat) if lat is not None else 0,
        estimated_cost=cost if (cost is not None and cost >= 0) else 0.0,
        raw_metadata=d.get("raw_metadata", {}) if isinstance(d.get("raw_metadata"), dict) else {},
    )


def _ttl_for(query: str) -> float:
    """时效敏感问题用短 TTL（默认 60s），避免给明显过时信息；其余用长 TTL。

    之前是时效/强信号 query 完全跳过缓存，但实测触发的搜索几乎都带时效/强信号，
    导致缓存实际适用面为 0。改为：时效敏感仍可缓存，只是 TTL 短，
    60 秒内重复搜索的结果不会变化，缓存照样省钱省时。
    """
    if is_time_sensitive(query):
        return float(os.environ.get("SEARCHBRAIN_CACHE_TTL_FRESH", "60") or "60")
    return _ttl()


def get(provider: str, query: str, mode: str,
        max_results: int) -> ProviderResult | None:
    """命中则返回 ProviderResult，否则 None。关闭状态一律不读。"""
    if disabled():
        return None
    p = _path(_key(provider, query, mode, max_results))
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        ts = _safe_finite(data.get("ts"))
        ttl = _safe_finite(data.get("ttl"))
        if ts is None or ttl is None or time.time() - ts > min(ttl, _ttl_for(query)):
            return None
        result = _from_dict(data["result"])
        if result.provider != provider:
            return None
    except (ValueError, TypeError, AttributeError, KeyError, OSError, OverflowError, RecursionError):
        return None
    # 命中：本次没有新花费/新耗时，避免用量日志与 trace 重复统计
    result.estimated_cost = 0.0
    result.latency_ms = 0
    # 防御：旧缓存/异常 Provider 的 raw_metadata 可能不是 dict
    meta = dict(result.raw_metadata) if isinstance(result.raw_metadata, dict) else {}
    meta["cached"] = True
    meta.pop("tokens", None)
    result.raw_metadata = meta
    return result


def _sweep_expired(max_scan: int = 128) -> None:
    """机会式清理过期缓存文件：只删符合 40 位 sha1 缓存键且结构完整已过期的条目，未知/损坏文件一律跳过。"""
    d = _dir()
    if not d.exists() or max_scan <= 0:
        return
    now = time.time()
    scanned = 0
    for p in d.glob("*.json"):
        if scanned >= max_scan:
            break
        if not _KEY_NAME.match(p.stem):
            continue
        scanned += 1
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            ts = _safe_finite(data.get("ts"))
            ttl = _safe_finite(data.get("ttl"))
            res = data.get("result")
            if (ts is not None and ttl is not None
                    and isinstance(res, dict)
                    and isinstance(res.get("provider"), str) and res["provider"].strip()
                    and isinstance(res.get("items"), list)
                    and now - ts > ttl):
                p.unlink(missing_ok=True)
        except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
            continue


def put(provider: str, query: str, mode: str, max_results: int,
        result: ProviderResult) -> None:
    """写入缓存。关闭状态 / 空结果不写。时效敏感写短 TTL。"""
    global _SWEEP_COUNT
    if disabled():
        return
    if not result.items and not result.answer:
        return
    temp = None
    try:
        _dir().mkdir(parents=True, exist_ok=True)
        payload = {"ts": time.time(), "ttl": _ttl_for(query),
                   "result": _to_dict(result)}
        with tempfile.NamedTemporaryFile(mode="w", dir=_dir(), delete=False, encoding="utf-8") as f:
            temp = Path(f.name)
            json.dump(payload, f, ensure_ascii=False, default=str)
        temp.replace(_path(_key(provider, query, mode, max_results)))
        temp = None
        _SWEEP_COUNT += 1
        if _SWEEP_COUNT % _SWEEP_EVERY == 0:
            _sweep_expired()
    except (OSError, TypeError, ValueError):
        pass  # 缓存失败不影响主流程
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def clear() -> int:
    """清空缓存目录，返回删除的文件数。"""
    n = 0
    d = _dir()
    if d.exists():
        for p in d.glob("*.json"):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    return n


def stats() -> dict:
    """缓存概览：条目数、总大小、目录位置。"""
    d = _dir()
    if not d.exists():
        return {"entries": 0, "bytes": 0, "dir": str(d),
                "ttl": _ttl(), "disabled": disabled()}
    files = list(d.glob("*.json"))
    return {
        "entries": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "dir": str(d),
        "ttl": _ttl(),
        "disabled": disabled(),
    }
