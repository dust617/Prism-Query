"""在同一搜索中共享剩余时间，隔离并发请求；不更改进程全局 socket 设置。"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar

_deadline = ContextVar("search_deadline", default=float("inf"))


@contextmanager
def until(deadline: float):
    token = _deadline.set(min(deadline, _deadline.get()))
    try:
        yield
    finally:
        _deadline.reset(token)


def deadline() -> float:
    """返回当前生效的最早截止时间戳（单调时钟）；无限制时返回 inf。"""
    return _deadline.get()


def timeout(seconds: float) -> float:
    """在每次网络请求前重算，避免一连串兜底各自拿到完整超时。"""
    remaining = _deadline.get() - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("search time budget exhausted")
    return min(seconds, remaining)
