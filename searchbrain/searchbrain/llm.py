"""统一小模型调用层：自动路由到当前可用的最便宜 LLM。

用途：
    问题拆分、信息缺口分析这类"轻任务"任何便宜模型都能做好，
    不需要固定某个模型。这里维护一个候选端点池（按免费→便宜排序），
    调用时逐个尝试，第一个可用且成功的返回结果；全部失败返回 None，
    由调用方回退规则版。

设计（模型无关）：
    - 候选池集中定义，模型名一律从环境变量读（可随时换模型，不碰业务逻辑）
    - 只依赖 OpenAI 兼容的 chat/completions 端点
    - 单一入口 call()，业务层不感知具体模型/端点
"""
from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

from .config import get_key
from . import timing

# 候选端点池：按"免费 → 便宜"排序。
_CANDIDATES = [
    ("deepseek_volc",
     "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
     "ARK_API_KEY", "DEEPSEEK_VOLC_MODEL", ""),
    ("doubao",
     "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
     "ARK_API_KEY", "DOUBAO_MODEL", ""),
    ("deepseek",
     "https://api.deepseek.com/chat/completions",
     "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "deepseek-chat"),
]

_TIMEOUT = 30
_LLM_BREAK_FAILS = 3
_LLM_COOLDOWN = 90.0
_LLM_AUTH_COOLDOWN = 600.0
_LLM_BREAKER: dict[str, dict] = {}
_LLM_BREAKER_LOCK = threading.Lock()


def _breaker_key(url: str, model: str) -> str:
    return f"{url}|{model}"


def _is_breaker_open(url: str, model: str) -> bool:
    with _LLM_BREAKER_LOCK:
        st = _LLM_BREAKER.get(_breaker_key(url, model))
        return bool(st) and st["until"] > time.time()


def _breaker_gen(url: str, model: str) -> int:
    with _LLM_BREAKER_LOCK:
        st = _LLM_BREAKER.get(_breaker_key(url, model))
        return int(st.get("gen", 0)) if st else 0


def _mark_success(url: str, model: str, expected_gen: int | None = None) -> None:
    """仅当在途期间未发生新故障（代次一致）且无未到期冷却时清理故障记录。"""
    with _LLM_BREAKER_LOCK:
        st = _LLM_BREAKER.get(_breaker_key(url, model))
        if not st:
            return
        if expected_gen is not None and int(st.get("gen", 0)) != expected_gen:
            return
        if st.get("until", 0.0) > time.time():
            return
        st["fails"] = 0
        st["until"] = 0.0


def _mark_failure(url: str, model: str, *, open_now: bool = False,
                  cooldown: float = _LLM_COOLDOWN) -> None:
    with _LLM_BREAKER_LOCK:
        now = time.time()
        st = _LLM_BREAKER.setdefault(
            _breaker_key(url, model), {"fails": 0, "until": 0.0, "gen": 0})
        st["fails"] += 1
        st["gen"] = int(st.get("gen", 0)) + 1
        if open_now or st["fails"] >= _LLM_BREAK_FAILS:
            st["until"] = max(st.get("until", 0.0), now + cooldown)


def _active_candidates() -> list[tuple[str, str, str]]:
    cands = []
    for _name, url, key_env, model_env, model_default in _CANDIDATES:
        key = get_key(key_env)
        if not key:
            continue
        model = get_key(model_env) or model_default
        if not model:
            continue
        if _is_breaker_open(url, model):
            continue
        cands.append((url, key, model))
    return cands


def has_available_candidate() -> bool:
    """当前是否存在未熔断、已配置的小模型候选（供调用方避免无模型时的多余前置抓页）。"""
    return bool(_active_candidates())


def _extract_content(raw: object) -> str | None:
    """把 chat/completions 的 content 归一为非空文本；非文本/空白视为无效。"""
    if isinstance(raw, str):
        text = raw.strip()
        return text or None
    if isinstance(raw, list):
        parts = [c.get("text", "") for c in raw
                 if isinstance(c, dict) and isinstance(c.get("text"), str)]
        text = "\n".join(p.strip() for p in parts if p.strip()).strip()
        return text or None
    return None


def _chat(url: str, key: str, model: str, system: str, prompt: str,
          max_tokens: int, temperature: float,
          timeout: int | None = None) -> str | None:
    """调用一次 OpenAI 兼容 chat/completions；失败或无效内容返回 None 并维护端点熔断。"""
    gen_before = _breaker_gen(url, model)
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout or _TIMEOUT) as r:
            data = json.loads(r.read().decode("utf-8"))
        if not isinstance(data, dict):
            _mark_failure(url, model)
            return None
        if data.get("error"):
            err = data["error"]
            code = err.get("code") if isinstance(err, dict) else None
            if code in (401, 403):
                _mark_failure(url, model, open_now=True, cooldown=_LLM_AUTH_COOLDOWN)
            elif code == 429:
                _mark_failure(url, model, open_now=True, cooldown=_LLM_COOLDOWN)
            else:
                _mark_failure(url, model)
            return None
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            _mark_failure(url, model)
            return None
        msg = choices[0].get("message")
        raw_content = msg.get("content") if isinstance(msg, dict) else None
        content = _extract_content(raw_content)
        if content:
            _mark_success(url, model, expected_gen=gen_before)
            return content
        _mark_failure(url, model)
        return None
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            exc.close()
        except Exception:
            pass
        if code in (401, 403):
            _mark_failure(url, model, open_now=True, cooldown=_LLM_AUTH_COOLDOWN)
        elif code == 429:
            _mark_failure(url, model, open_now=True, cooldown=_LLM_COOLDOWN)
        else:
            _mark_failure(url, model)
        return None
    except Exception:
        _mark_failure(url, model)
        return None


def _is_valid_text(text: object, validator: Callable[[str], bool] | None) -> str | None:
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    if validator is not None:
        try:
            if not validator(cleaned):
                return None
        except Exception:
            return None
    return cleaned


def call(prompt: str, system: str = "", max_tokens: int = 600,
         temperature: float = 0.2, timeout: int | None = None,
         budget_s: float | None = None, race: bool = False,
         validator: Callable[[str], bool] | None = None) -> str | None:
    """按候选池顺序尝试最便宜可用模型；全部失败或未通过校验返回 None。"""
    cands = _active_candidates()
    if not cands:
        return None
    try:
        timeout = timing.timeout(timeout if timeout is not None else _TIMEOUT)
        if budget_s is not None:
            timeout = min(timeout, budget_s)
    except TimeoutError:
        return None
    if timeout <= 0:
        return None

    if race and len(cands) > 1:
        return _race(cands, system, prompt, max_tokens, temperature, timeout, validator)

    started = time.monotonic()
    for url, key, model in cands:
        try:
            per = timing.timeout(timeout)
        except TimeoutError:
            break
        if budget_s is not None:
            left = budget_s - (time.monotonic() - started)
            if left <= 1.0:
                break
            per = min(per, left) if per is not None else left
        raw = _chat(url, key, model, system, prompt, max_tokens, temperature,
                    timeout=per)
        valid = _is_valid_text(raw, validator)
        if valid:
            return valid
    return None


def _race(cands: list[tuple[str, str, str]], system: str, prompt: str,
          max_tokens: int, temperature: float, timeout: float,
          validator: Callable[[str], bool] | None = None) -> str | None:
    """并发跑所有候选，返回第一个通过有效性校验的文本；无效/空白响应不挤掉后续合格结果。"""
    results: queue.Queue = queue.Queue()
    stop = threading.Event()

    def worker(url: str, key: str, model: str) -> None:
        if stop.is_set():
            return
        text = _chat(url, key, model, system, prompt, max_tokens, temperature,
                     timeout=timeout)
        results.put(text)

    for url, key, model in cands:
        t = threading.Thread(target=worker, args=(url, key, model), daemon=True)
        t.start()

    deadline = time.monotonic() + timeout
    try:
        for _ in cands:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                raw = results.get(timeout=left)
            except queue.Empty:
                break
            valid = _is_valid_text(raw, validator)
            if valid:
                stop.set()
                return valid
    finally:
        stop.set()
    return None
