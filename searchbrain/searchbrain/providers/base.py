"""Provider 抽象基类与注册。

所有 Provider 实现统一的 search() 接口，返回 ProviderResult。
核心系统不感知厂商差异；新增搜索源只需实现一个类并注册。
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

from ..models import ProviderResult, SearchRequest


class SearchProvider(ABC):
    name: str = ""
    # 统一能力标签（不再把所有东西都当“搜索引擎”）：
    #   search_web      通用网页搜索
    #   search_social   社媒/舆情搜索（X/Reddit/论坛）
    #   search_code     GitHub/代码搜索
    #   fetch_url       抓取指定 URL
    #   extract_page    网页结构化提取
    #   crawl_site      整站/列表抓取
    #   research        多步深度研究
    #   answer_with_citations  问答+逐条引用
    capabilities: set[str] = set()
    # 成本档：low / medium / high
    cost_level: str = "medium"
    # 深度档（S3/S4）用的成本档；None = 沿用 cost_level。
    # 2026-10-24：给"按次现金"的源用——随手查（S1/S2）先让额度源上，但深度
    # 研究/重要问题允许它按本身质量竞争（贵不等于不能用）。
    cost_level_deep: str | None = None
    # 延迟档（实测中位延迟）：fast <1s / medium 1-6s / slow >10s。
    # 慢源（模型型联网搜索）在浅层档位会被降权，只在 S3/S4 深度档参与，
    # 避免一次 70s+ 的超时把整个搜索拖垮。
    latency_class: str = "medium"
    # 证据产出形态：
    #   "urls"        返回可进证据层的 URL 列表（默认）
    #   "answer_only" 只返回答案文本、拿不到 URL（无法做引用/交叉验证）
    evidence_mode: str = "urls"
    # 计费形态（决定"额度不用白不用"的偏好）：
    #   "free"       完全免费（免 key 源）
    #   "quota"      有月度/每日额度或套餐，额度内零边际成本（用掉不额外花钱）
    #   "per_search" 按次/按量计费，每次都是真实现金支出
    billing: str = "quota"
    # 搜索 API 通常没有幂等键：超时后盲目重发可能重复扣次/扣费。
    # 只有明确保证幂等的 Provider 才可将它设为 True。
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


def register(provider: SearchProvider) -> None:
    _PROVIDERS[provider.name] = provider


def get(name: str) -> Optional[SearchProvider]:
    return _PROVIDERS.get(name)


def available() -> list[SearchProvider]:
    return list(_PROVIDERS.values())


# ---------------------------------------------------------------------------
# 失败判定 / 熔断 / 重试（并发与频繁调用下的健壮性层）
# ---------------------------------------------------------------------------
# 瞬时类错误：网络抖动、限流(429)、上游 5xx、超时、连接重置。这些值得重试。
_TRANSIENT_MARKERS = (
    "429", "503", "502", "504", "500", "timeout", "timed out",
    "please retry", "too many requests", "rate limit", "connection reset",
    "connection refused", "connection aborted", "econnreset", "eof",
    "remote end", "temporarily", "temporarily unavailable",
)
# 认证/权限类错误：凭据失效，重试无意义，直接熔断更长。
_AUTH_MARKERS = ("401", "403", "unauthorized", "forbidden", "invalid key",
                 "invalid api key", "auth", "no key")

# 连续失败多少次触发熔断
BREAK_FAILS = 3
# 瞬时错误熔断冷却（秒）
BREAK_COOLDOWN = 90
# 认证/权限错误熔断冷却（秒，凭据问题通常等用户修复，冷却更久）
AUTH_COOLDOWN = 600

# 熔断器：name -> {"fails": int, "until": float(epoch)}
_BREAKER: dict[str, dict] = {}
_BREAKER_LOCK = threading.Lock()


def error_of(result: ProviderResult) -> str:
    """取 ProviderResult 的错误信息；无错误返回空串。"""
    meta = result.raw_metadata if isinstance(result.raw_metadata, dict) else {}
    return meta.get("error") or ""


def is_failure(result: ProviderResult) -> bool:
    """是否失败结果（无 items 无 answer 且带 error）。"""
    return bool(error_of(result)) and not result.items and not result.answer


def is_transient(err: str) -> bool:
    e = err.lower()
    return any(m in e for m in _TRANSIENT_MARKERS)


def _is_auth(err: str) -> bool:
    e = err.lower()
    return any(m in e for m in _AUTH_MARKERS)


def _record_failure(name: str, err: str, open_now: bool = False,
                    cooldown: float = BREAK_COOLDOWN) -> None:
    with _BREAKER_LOCK:
        d = _BREAKER.setdefault(name, {"fails": 0, "until": 0.0})
        d["fails"] += 1
        # 认证错误（或累计达到阈值）→ 打开熔断
        if open_now or d["fails"] >= BREAK_FAILS:
            d["until"] = time.time() + cooldown


def _record_success(name: str) -> None:
    with _BREAKER_LOCK:
        d = _BREAKER.get(name)
        if d:
            d["fails"] = 0
            d["until"] = 0.0


def is_open(name: str) -> bool:
    """该 Provider 是否处于熔断打开状态（本轮不应再选它）。"""
    with _BREAKER_LOCK:
        d = _BREAKER.get(name)
        return bool(d) and d["until"] and time.time() < d["until"]


def search_with_retry(provider: SearchProvider, request: SearchRequest,
                      retries: int = 2) -> ProviderResult:
    """调用 Provider 并做指数退避重试 + 熔断。

    - 熔断打开 → 直接返回错误结果，不再发起无谓请求。
    - 限流时立即冷却；5xx/超时/连接重置等仅在 Provider 明确 `retry_safe` 时退避重试。
    - 认证错误（401/403）→ 立即熔断（更久冷却），重试无意义。
    - 连续达到 BREAK_FAILS 次失败 → 打开熔断，避免对限流源反复轰炸。
    """
    name = provider.name
    # 非幂等搜索在服务端已接受、客户端却超时的场景下可能已消耗额度；
    # 不将同一请求自动重发。调用方可显式提交一条新请求。
    if not provider.retry_safe:
        retries = 0
    if is_open(name):
        return ProviderResult(provider=name, query=request.query,
                              raw_metadata={"error": "circuit_open"})
    result: ProviderResult | None = None
    last_err = ""
    for attempt in range(retries + 1):
        try:
            result = provider.search(request)
        except OSError as exc:
            # 一些 Provider 会抛出网络异常而不是返回结果；仍要走统一的失败计数与换源。
            result = ProviderResult(provider=name, query=request.query,
                                    raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
        err = error_of(result)
        if not err:
            _record_success(name)
            return result
        last_err = err
        # 公共搜索池明确给出限流窗口时，直接换源，避免连续消耗查询预算。
        retry_after = (result.raw_metadata.get("retry_after_s")
                       if isinstance(result.raw_metadata, dict) else None)
        if isinstance(retry_after, int) and retry_after > 0:
            _record_failure(name, err, open_now=True, cooldown=min(retry_after, 86400))
            return result
        if "429" in err or "rate limit" in err.lower():
            _record_failure(name, err, open_now=True)
            return result
        # 认证/权限错误：不重试，立即熔断（等待凭据修复）
        if _is_auth(err):
            _record_failure(name, err, open_now=True, cooldown=AUTH_COOLDOWN)
            return result
        # 非瞬时未知错误：轻微计失败，不重试（避免打无效请求）
        if not is_transient(err):
            _record_failure(name, err)
            return result
        # 瞬时错误：退避后重试
        _record_failure(name, err)
        if attempt < retries:
            time.sleep(0.5 * (2 ** attempt))
    return result or ProviderResult(provider=name, query=request.query,
                                    raw_metadata={"error": last_err or "unknown"})
