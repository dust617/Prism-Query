"""Trigger 模型化：规则灰区时用小模型仲裁"该不该搜"。

为什么需要：
    规则词表再密也判不了语言灰区——"pnpm 和 npm 有什么区别"该搜
    （工具生态变化快），"TCP 和 UDP 有什么区别"不该搜（稳定知识）。
    两者规则分完全相同，只有语义判断能区分。

设计（与 gap_model.py 同模式）：
    - 只在规则分低于阈值且无明确负向信号（penalty=0）时调用，规则明确时不花钱
    - 提示词偏向"拿不准时倾向搜"（单次搜索成本低，凭记忆答错代价高）
    - 失败/超时/解析失败静默返回 None，调用方回退规则判定，不中断主流程
    - 判决按 query 做有界备忘，同题重查不重复花模型调用

开关：Defaults.TRIGGER_MODEL_ENABLED（SEARCHBRAIN_TRIGGER_MODEL=0 关闭）。
"""
from __future__ import annotations

import json
import os
import re
import threading

from . import jev
from . import llm

_SYSTEM = (
    "你是搜索触发判定器。判断：要可靠回答这个问题，是否需要联网获取外部信息？\n"
    "search=true：时效信息（最新版本/价格/新闻/当前状态）、具体外部事实（数字/日期/"
    "参数/发布情况/star数）、真实体验或口碑、任何具体产品/工具/库/框架/服务/公司/"
    "项目之间的比较或选型（它们的特性随版本迭代不断变化，凭记忆答容易过时）、"
    "任何答案依赖外部世界当前状态的问题。\n"
    "search=false：仅限于数学与推导、语言语法与翻译、通用概念解释（什么是递归/"
    "TCP与UDP的区别这类教科书稳定知识）、纯创作写作、针对用户本地内容的总结改写。\n"
    "拿不准时倾向 true：单次搜索成本极低，凭过时记忆给出错误事实代价高。\n"
    "样例：'Vite 和 Webpack 哪个构建快'→true；'X 当前价格'→true；"
    "'什么是幂等性'→false；'把这段话翻译成英文'→false。\n"
    '只输出 JSON：{"search": true/false, "reason": "一句话"}'
)

_PROMPT_TAIL = '\n只输出 JSON：{"search": true/false, "reason": "一句话"}'

# Jev 版仲裁只需要一句话的是非题（它不生成解释，只回概率）。
_JEV_INSTRUCTIONS = (
    "要可靠回答这个问题，是否需要联网获取模型外部的实时信息？"
    "需要=成立。以下情况算需要：时效信息（最新版本/价格/新闻/当前状态）、"
    "具体外部事实（数字/日期/参数/发布情况/star数）、真实体验或口碑、"
    "具体产品/工具/库/框架/服务/公司/项目之间的比较或选型、"
    "任何答案依赖外部世界当前状态的问题。"
    "以下不算：纯数学推导、语言语法与翻译、教科书级稳定概念"
    "（什么是递归/TCP与UDP的区别）、纯创作写作、对用户本地内容的总结改写。"
)

# Jev 概率落在该区间时不硬判，交给 chat 模型复核（见 _arbitrate_with_jev）。
# SEARCHBRAIN_JEV_LOW / SEARCHBRAIN_JEV_HIGH 可覆盖。
def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


_JEV_LOW = _env_float("SEARCHBRAIN_JEV_LOW", 0.20)
_JEV_HIGH = _env_float("SEARCHBRAIN_JEV_HIGH", 0.80)

# 判决备忘：同一 query 不重复仲裁（MCP/HTTP 并发安全）
_MEMO: dict[str, bool] = {}
_MEMO_MAX = 256
_MEMO_LOCK = threading.Lock()


def _parse_verdict(text: str) -> bool | None:
    """从模型输出提取 JSON 判决；解析失败返回 None（容忍代码块包裹/杂字）。"""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    verdict = data.get("search")
    return verdict if isinstance(verdict, bool) else None


def arbitrate(query: str) -> bool | None:
    """灰区仲裁：返回 True/False 判决；模型不可用或输出不可解析返回 None。

    优先用 Jev 决策模型（不问文本、只要一个校准概率，单次约 $0.00001，
    比 chat 模型便宜两个数量级）；Jev 不可用再回退到原来的 chat 模型仲裁。
    """
    key = (query or "").strip()
    if not key:
        return None
    with _MEMO_LOCK:
        if key in _MEMO:
            return _MEMO[key]
    verdict = _arbitrate_with_jev(key)
    if verdict is None:
        text = llm.call(f"用户问题: {key}\n{_PROMPT_TAIL}",
                        system=_SYSTEM, max_tokens=120, temperature=0.0,
                        timeout=3, budget_s=3)
        verdict = _parse_verdict(text or "")
    if verdict is not None:
        with _MEMO_LOCK:
            if len(_MEMO) >= _MEMO_MAX:
                _MEMO.clear()
            _MEMO[key] = verdict
    return verdict


def _arbitrate_with_jev(query: str) -> bool | None:
    """用 Jev 判"要不要搜"；不可用/失败/拿不准时返回 None 交给 chat 模型。

    Jev 回的是校准概率，落在 [_JEV_LOW, _JEV_HIGH] 的"拿不准带"时不硬判，
    交给 chat 模型复核——实测 `pnpm vs npm 有什么区别` 这类"工具生态随版本
    变化"的语义边界，Jev 给 0.27（倾向不搜），而 chat 模型能给对。
    绝大多数题（实测 0.02~0.04 或 0.91~0.96）都在带外，只花 Jev 的一次调用。
    """
    try:
        if not jev.available():
            return None
        prob = jev.noul(query, _JEV_INSTRUCTIONS)
    except Exception:
        return None
    if prob is None:
        return None
    if _JEV_LOW <= prob <= _JEV_HIGH:
        return None
    return prob >= 0.5
