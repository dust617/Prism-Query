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
import urllib.request

from .config import get_key

# 候选端点池：按"免费 → 便宜"排序。
# 每个端点: (name, chat/completions URL, key_env, model_env, model_default)
# model_default 仅在无法从 env 读取时用；火山方舟的接入点 ID 必须由 env 指定。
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


def _chat(url: str, key: str, model: str, system: str, prompt: str,
          max_tokens: int, temperature: float,
          timeout: int | None = None) -> str | None:
    """调用一次 OpenAI 兼容 chat/completions；失败返回 None。"""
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
        return data["choices"][0]["message"]["content"]
    except Exception:
        return None


def call(prompt: str, system: str = "", max_tokens: int = 600,
         temperature: float = 0.2, timeout: int | None = None) -> str | None:
    """按候选池顺序尝试最便宜可用模型；全部失败返回 None。

    timeout：单次请求超时秒数；轻任务（如触发仲裁）可传小值避免灰区阻塞。
    """
    for _name, url, key_env, model_env, model_default in _CANDIDATES:
        key = get_key(key_env)
        if not key:
            continue
        model = get_key(model_env) or model_default
        if not model:
            continue  # 火山方舟接入点 ID 未配置，跳过
        text = _chat(url, key, model, system, prompt, max_tokens, temperature,
                     timeout=timeout)
        if text:
            return text
    return None
