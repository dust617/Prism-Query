"""Jev 决策模型接入（TypeSafe System One，经 OpenRouter 托管）。

为什么用 Jev：
    SearchBrain 内部有大量「高频小判断」——这一问该不该搜、这一轮算不算够了、
    这条证据相关不相关。过去这些要么用正则规则（快但不理解语义），要么调
    chat 模型（慢、贵、还要解析自然语言 JSON）。Jev 不生成文本，直接对
    "带选项/是非/评分" 的问题返回**校准概率**，正好是这个形状。

接入路径：
    官方 api.typesafe.ai 需要单独注册；OpenRouter 已托管同一批模型，
    可直接复用现有的 OPENROUTER_API_KEY：
        POST https://openrouter.ai/api/alpha/decisions
        {"model": "~typesafe/jev-latest" | "typesafe/jev-1.13",
         "state": ..., "questions": {...}}
    注意：Jev 是决策模型，**不能**走 /chat/completions（会返回
    "is a decisions model" 错误），必须用 /api/alpha/decisions。

题型（questions 里每个 key 一个题）：
    noul   {"type":"noul","instructions":"..."}           → {"noul": 0.95}
    choice {"type":"choice","instructions":"...",
            "criteria":{"key":"说明",...}}                  → {"choice":"...","probabilities":{...}}
    score  {"type":"score","instructions":"...",
            "criteria":["差","一般","好"]}                  → {"score":1.79,"probabilities":{...}}

成本：实测单次约 $0.0000121（289 输入 token），比一次搜索便宜两个数量级。
失败一律返回 None，调用方回退规则/LLM，不影响主流程。
"""
from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request

from .config import env_bool, get_key

_URL = "https://openrouter.ai/api/alpha/decisions"
_DEFAULT_MODEL = "~typesafe/jev-latest"
_TIMEOUT = 20

# 判决备忘：同一 state+问题不重复花钱（MCP/HTTP 并发安全）
_MEMO: dict[str, object] = {}
_MEMO_MAX = 512
_MEMO_LOCK = threading.Lock()


def _enabled() -> bool:
    """SEARCHBRAIN_JEV=0 可整体关闭；无 OpenRouter key 时自动不可用。"""
    if not env_bool("SEARCHBRAIN_JEV", True):
        return False
    return bool(get_key("OPENROUTER_API_KEY"))


def available() -> bool:
    return _enabled()


def _model() -> str:
    return os.environ.get("SEARCHBRAIN_JEV_MODEL", _DEFAULT_MODEL).strip() \
        or _DEFAULT_MODEL


def decide(state: str, questions: dict,
           timeout: float | None = None) -> dict | None:
    """调用一次判定，返回 answers 字典；失败返回 None（调用方必须能兜底）。"""
    if not _enabled() or not state or not questions:
        return None
    key = get_key("OPENROUTER_API_KEY")
    body = {"model": _model(), "state": state, "questions": questions}
    req = urllib.request.Request(
        _URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"}, method="POST")
    try:
        with urllib.request.urlopen(
                req, timeout=_TIMEOUT if timeout is None else timeout) as r:
            data = json.loads(r.read().decode())
    except Exception:
        return None
    answers = data.get("answers")
    return answers if isinstance(answers, dict) else None


def noul(state: str, instructions: str) -> float | None:
    """是非判断，返回"成立"的校准概率（0~1）。"""
    memo_key = f"noul|{instructions}|{state}"
    with _MEMO_LOCK:
        if memo_key in _MEMO:
            return _MEMO[memo_key]  # type: ignore[return-value]
    answers = decide(state, {"q": {"type": "noul", "instructions": instructions}}, timeout=2)
    if not answers:
        return None
    raw = (answers.get("q") or {}).get("noul")
    if not isinstance(raw, (int, float)):
        return None
    prob = max(0.0, min(1.0, float(raw)))
    with _MEMO_LOCK:
        if len(_MEMO) >= _MEMO_MAX:
            _MEMO.clear()
        _MEMO[memo_key] = prob
    return prob


def choice(state: str, instructions: str,
           criteria: dict[str, str]) -> tuple[str, dict, float] | None:
    """从候选里选一个，返回 (选中项, 各候选概率, 置信度)。"""
    if not criteria:
        return None
    answers = decide(state, {"q": {"type": "choice", "instructions": instructions,
                                   "criteria": criteria}})
    if not answers:
        return None
    ans = answers.get("q") or {}
    picked = ans.get("choice")
    if picked not in criteria:
        return None
    probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else {}
    conf = ans.get("confidence") if isinstance(ans.get("confidence"), (int, float)) else 0.0
    return picked, probs, float(conf)


def score(state: str, instructions: str,
          criteria: list[str]) -> tuple[float, dict] | None:
    """在给定的有序刻度上打分，返回 (归一化 0~1 分数, 各档概率)。"""
    if not criteria:
        return None
    answers = decide(state, {"q": {"type": "score", "instructions": instructions,
                                   "criteria": criteria}})
    if not answers:
        return None
    ans = answers.get("q") or {}
    raw = ans.get("score")
    if not isinstance(raw, (int, float)):
        return None
    top = max(1, len(criteria) - 1)
    probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else {}
    return max(0.0, min(1.0, float(raw) / top)), probs


def score_many(state: str,
               spec: dict[str, tuple[str, list[str]]],
               timeout: float | None = None) -> dict[str, float] | None:
    """一次请求里评多个 score 题，返回 {题名: 归一化分数}。

    Jev 一次请求可以并行评估多个问题，所以给 N 条证据打分只需一次往返
    （这也是它比"每条证据调一次 LLM"便宜两个数量级的原因）。
    """
    if not spec:
        return None
    questions = {
        name: {"type": "score", "instructions": ins, "criteria": crit}
        for name, (ins, crit) in spec.items()
        if ins and len(crit) >= 2
    }
    if not questions:
        return None
    answers = decide(state, questions, timeout=timeout)
    if not answers:
        return None
    out: dict[str, float] = {}
    for name, crit in ((n, c) for n, (_i, c) in spec.items()):
        ans = answers.get(name)
        if not isinstance(ans, dict):
            continue
        raw = ans.get("score")
        if not isinstance(raw, (int, float)):
            continue
        top = max(1, len(crit) - 1)
        out[name] = max(0.0, min(1.0, float(raw) / top))
    return out or None
