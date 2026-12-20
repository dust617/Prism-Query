"""Provider 抽象基类与注册。

所有 Provider 实现统一的 search() 接口，返回 ProviderResult。
核心系统不感知厂商差异；新增搜索源只需实现一个类并注册。
"""
from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional
from urllib.parse import urlsplit

from ..models import ProviderResult, SearchItem, SearchRequest


class SearchProvider(ABC):
    name: str = ""
    capabilities: set[str] = set()
    cost_level: str = "medium"
    cost_level_deep: str | None = None
    latency_class: str = "medium"
    evidence_mode: str = "urls"
    billing: str = "quota"
    retry_safe: bool = False

    @abstractmethod
    def search(self, request: SearchRequest) -> ProviderResult:
        """执行一次搜索，返回统一结构。"""

    def supports(self, cap: str) -> bool:
        return cap in self.capabilities

    def _timed(self, fn, request: SearchRequest) -> ProviderResult:
        t0 = time.time()
        result = fn(request)
        result.latency_ms = int((time.time() - t0) * 1000)
        return result


# 注册表：name -> provider 实例（由 register.py 或各模块填充）
_PROVIDERS: dict[str, SearchProvider] = {}
_PROVIDERS_LOCK = threading.Lock()


def register(provider: SearchProvider) -> None:
    with _PROVIDERS_LOCK:
        _PROVIDERS[provider.name] = provider


def get(name: str) -> Optional[SearchProvider]:
    with _PROVIDERS_LOCK:
        return _PROVIDERS.get(name)


def available() -> list[SearchProvider]:
    with _PROVIDERS_LOCK:
        return list(_PROVIDERS.values())


# ---------------------------------------------------------------------------
# 失败判定 / 熔断 / 重试 / 契约消毒（并发与频繁调用下的健壮性层）
# ---------------------------------------------------------------------------
_TRANSIENT_MARKERS = (
    "429", "503", "502", "504", "500", "timeout", "timed out",
    "please retry", "too many requests", "rate limit", "connection reset",
    "connection refused", "connection aborted", "econnreset", "eof",
    "remote end", "temporarily", "temporarily unavailable",
)
_AUTH_MARKERS = ("401", "403", "unauthorized", "forbidden", "invalid key",
                 "invalid api key", "auth", "no key")

BREAK_FAILS = 3
BREAK_COOLDOWN = 90
AUTH_COOLDOWN = 600

# 熔断器：name -> {"fails": int, "until": float(epoch), "gen": int}
_BREAKER: dict[str, dict] = {}
_BREAKER_LOCK = threading.Lock()


def _safe_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    try:
        out = float(val)
    except (OverflowError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _valid_http_url(url: object) -> str | None:
    if not isinstance(url, str):
        return None
    u = url.strip()
    if not u or any(ch.isspace() for ch in u):
        return None
    try:
        parsed = urlsplit(u)
        _ = parsed.port  # 触发非法非数字端口校验
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    if any(ch.isspace() for ch in parsed.hostname):
        return None
    return u


def error_of(result: ProviderResult) -> str:
    """取 ProviderResult 的错误信息（始终归一为 str）；无错误返回空串。"""
    meta = result.raw_metadata if isinstance(result.raw_metadata, dict) else {}
    raw = meta.get("error")
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        code = raw.get("code")
        msg = raw.get("message") or raw.get("error") or str(raw)
        return f"{code} {msg}".strip() if code is not None else str(msg)
    return str(raw)


def is_failure(result: ProviderResult) -> bool:
    """是否失败结果（无 items 无 answer 且带 error）。"""
    return bool(error_of(result)) and not result.items and not result.answer


def is_transient(err: str) -> bool:
    e = err.lower()
    return any(m in e for m in _TRANSIENT_MARKERS)


def _is_auth(err: str) -> bool:
    e = err.lower()
    return any(m in e for m in _AUTH_MARKERS)


def _breaker_gen(name: str) -> int:
    """获取当前熔断代次（锁内严格单调递增，彻底消除 Windows 15.6ms 时钟分辨率竞态）。"""
    with _BREAKER_LOCK:
        d = _BREAKER.get(name)
        return int(d.get("gen", 0)) if d else 0


class CallGuard:
    """单次外层调用的取消与熔断结算守卫（所有读写均受 _BREAKER_LOCK 原子保护）。

    确保同一外层调用的正常完成与外层硬超时最多结算一次熔断账目。
    """
    __slots__ = ("cancelled", "completed", "settled_current", "event")

    def __init__(self) -> None:
        self.cancelled: bool = False
        self.completed: bool = False
        self.settled_current: bool = False
        self.event = threading.Event()


def _record_failure_locked(name: str, err: str, open_now: bool = False,
                           cooldown: float = BREAK_COOLDOWN) -> None:
    now = time.time()
    d = _BREAKER.setdefault(name, {"fails": 0, "until": 0.0, "gen": 0})
    d["fails"] += 1
    d["gen"] = int(d.get("gen", 0)) + 1
    if open_now or d["fails"] >= BREAK_FAILS:
        # 绝不缩短已有更长冷却窗口
        d["until"] = max(d.get("until", 0.0), now + cooldown)


def _record_failure(name: str, err: str, open_now: bool = False,
                    cooldown: float = BREAK_COOLDOWN,
                    guard: CallGuard | None = None,
                    final: bool = True) -> bool:
    with _BREAKER_LOCK:
        if guard is not None:
            if guard.cancelled or guard.completed or guard.settled_current:
                return False
            guard.settled_current = True
            if final:
                guard.completed = True
        _record_failure_locked(name, err, open_now=open_now, cooldown=cooldown)
        return True


def _record_success(name: str, expected_gen: int | None = None,
                    guard: CallGuard | None = None) -> bool:
    """仅当在途期间未发生新故障（代次一致）且未取消、无未到期冷却时清理故障记录。"""
    with _BREAKER_LOCK:
        if guard is not None:
            if guard.cancelled or guard.completed or guard.settled_current:
                return False
            guard.settled_current = True
            guard.completed = True
        d = _BREAKER.get(name)
        if not d:
            return True
        if expected_gen is not None and int(d.get("gen", 0)) != expected_gen:
            return True
        if d.get("until", 0.0) > time.time():
            return True
        d["fails"] = 0
        d["until"] = 0.0
        return True


def is_open(name: str) -> bool:
    """该 Provider 是否处于熔断打开状态（本轮不应再选它）。"""
    with _BREAKER_LOCK:
        d = _BREAKER.get(name)
        return bool(d) and d["until"] and time.time() < d["until"]


def sanitize_result(result: ProviderResult, fallback_name: str = "",
                    fallback_query: str = "") -> ProviderResult:
    """统一验证并清洗上游返回值，防止非字符串 URL/answer/NaN 成本等畸形字段穿透崩溃。"""
    if not isinstance(result, ProviderResult):
        return ProviderResult(provider=fallback_name, query=fallback_query,
                              raw_metadata={"error": "invalid provider result type"})
    meta = dict(result.raw_metadata) if isinstance(result.raw_metadata, dict) else {}
    raw_items = result.items if isinstance(result.items, list) else None
    had_raw_items = bool(raw_items)
    clean_items: list[SearchItem] = []
    if raw_items is not None:
        for it in raw_items:
            if not isinstance(it, SearchItem):
                continue
            url = _valid_http_url(it.url)
            if not url:
                continue
            title = it.title.strip() if isinstance(it.title, str) and it.title.strip() else url
            snippet = it.snippet if isinstance(it.snippet, str) else ""
            source = it.source if isinstance(it.source, str) else (result.provider or fallback_name)
            pub = it.published_at if isinstance(it.published_at, str) and it.published_at.strip() else None
            score = _safe_float(it.score, 0.0)
            clean_items.append(SearchItem(
                title=title, url=url, snippet=snippet, source=source,
                published_at=pub, score=score))

    raw_answer = result.answer
    had_bad_answer = raw_answer is not None and not isinstance(raw_answer, str)
    clean_answer = raw_answer.strip() if isinstance(raw_answer, str) and raw_answer.strip() else None

    clean_cost = _safe_float(result.estimated_cost, 0.0)
    if clean_cost < 0:
        clean_cost = 0.0
    clean_latency = int(_safe_float(result.latency_ms, 0.0))

    # 上游返回了非列表 items，或返回的全部条目/答案均畸形不可用 → 转为结构化失败以触发换源
    malformed = (raw_items is None
                 or (had_raw_items and not clean_items and clean_answer is None)
                 or (had_bad_answer and not clean_items and clean_answer is None))
    if malformed and not meta.get("error"):
        meta["error"] = "malformed provider result"
        clean_cost = 0.0

    return ProviderResult(
        provider=result.provider if isinstance(result.provider, str) and result.provider else fallback_name,
        query=result.query if isinstance(result.query, str) else fallback_query,
        items=clean_items,
        answer=clean_answer,
        latency_ms=clean_latency,
        estimated_cost=clean_cost,
        raw_metadata=meta,
    )


_cancel_var: ContextVar[CallGuard | None] = ContextVar("search_cancel_guard", default=None)


@contextmanager
def cancel_scope(guard: CallGuard):
    """绑定当前搜索调用的取消与结算守卫（不改变 search_with_retry 签名，线程安全隔离）。"""
    token = _cancel_var.set(guard)
    try:
        yield
    finally:
        _cancel_var.reset(token)


def record_timeout_failure(name: str, guard: CallGuard | None = None) -> bool:
    """外层硬超时触发时在 _BREAKER_LOCK 内原子取消并结算一次故障，杜绝与工作线程重复记账。"""
    with _BREAKER_LOCK:
        if guard is not None:
            guard.cancelled = True
            guard.event.set()
            if guard.completed or guard.settled_current:
                guard.completed = True
                return False
            guard.completed = True
            guard.settled_current = True
        _record_failure_locked(name, "provider hard timeout")
        return True


def search_with_retry(provider: SearchProvider, request: SearchRequest,
                      retries: int = 2) -> ProviderResult:
    """调用 Provider 并做消毒、指数退避重试与熔断。"""
    name = provider.name
    guard = _cancel_var.get()
    if not provider.retry_safe:
        retries = 0
    if is_open(name):
        if guard is not None:
            with _BREAKER_LOCK:
                guard.completed = True
        return ProviderResult(provider=name, query=request.query,
                              raw_metadata={"error": "circuit_open"})
    result: ProviderResult | None = None
    last_err = ""
    for attempt in range(retries + 1):
        if guard is not None:
            with _BREAKER_LOCK:
                if guard.cancelled or guard.completed:
                    return ProviderResult(provider=name, query=request.query,
                                          raw_metadata={"error": "cancelled"})
                guard.settled_current = False
                d = _BREAKER.get(name)
                gen_before = int(d.get("gen", 0)) if d else 0
        else:
            gen_before = _breaker_gen(name)
        try:
            raw_res = provider.search(request)
        except Exception as exc:
            raw_res = ProviderResult(provider=name, query=request.query,
                                     raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
        result = sanitize_result(raw_res, fallback_name=name, fallback_query=request.query)
        err = error_of(result)
        if not err:
            _record_success(name, expected_gen=gen_before, guard=guard)
            return result
        last_err = err
        retry_after = (result.raw_metadata.get("retry_after_s")
                       if isinstance(result.raw_metadata, dict) else None)
        if isinstance(retry_after, int) and retry_after > 0:
            _record_failure(name, err, open_now=True, cooldown=min(retry_after, 86400),
                            guard=guard, final=True)
            return result
        if "429" in err or "rate limit" in err.lower():
            _record_failure(name, err, open_now=True, guard=guard, final=True)
            return result
        if _is_auth(err):
            _record_failure(name, err, open_now=True, cooldown=AUTH_COOLDOWN,
                            guard=guard, final=True)
            return result
        if not is_transient(err):
            _record_failure(name, err, guard=guard, final=True)
            return result
        if not _record_failure(name, err, guard=guard, final=(attempt == retries)):
            return result
        if attempt < retries:
            backoff = 0.5 * (2 ** attempt)
            if guard is not None:
                if guard.event.wait(timeout=backoff):
                    return result
            else:
                time.sleep(backoff)
    return result or ProviderResult(provider=name, query=request.query,
                                    raw_metadata={"error": last_err or "unknown"})
