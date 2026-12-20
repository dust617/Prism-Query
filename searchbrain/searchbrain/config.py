"""配置与凭据加载。

凭据从环境变量或本机 .env 文件读取（不写入源码）。
"""
from __future__ import annotations

import math
import os
from pathlib import Path

def env_bool(name: str, default: bool = False) -> bool:
    """统一布尔环境变量解析：1/true/on/yes 为真，0/false/off/no 为假，其余回退默认。"""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "on", "yes"):
        return True
    if val in ("0", "false", "off", "no"):
        return False
    return default


KEYLESS = env_bool("SEARCHBRAIN_KEYLESS", False)

def _credential_file() -> Path:
    # 显式路径优先；未设置时才保留旧客户端的自动发现顺序。
    explicit = os.environ.get("SEARCHBRAIN_CRED_FILE")
    if explicit:
        return Path(explicit)
    roots = (Path(__file__).resolve().parent.parent.parent,
             Path(__file__).resolve().parent.parent)
    candidates = [root / ".searchbrain-credentials.env" for root in roots]
    return next((path for path in candidates if path.exists()), candidates[0])


def _load_dotenv(path: Path) -> None:
    """极简 .env 解析：KEY=VALUE。已存在的环境变量不覆盖。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _load_auth_json() -> None:
    """兼容 ~/.pi/agent/auth.json 里的 key（zhipu/deepseek/百炼）。"""
    auth = Path.home() / ".pi" / "agent" / "auth.json"
    if not auth.exists():
        return
    try:
        import json
        data = json.loads(auth.read_text(encoding="utf-8"))
    except Exception:
        return
    mapping = {"zhipu": "ZHIPU_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}
    for key_in_json, env_name in mapping.items():
        entry = data.get(key_in_json, {})
        val = entry.get("key") if isinstance(entry, dict) else entry
        if isinstance(val, str) and val and env_name not in os.environ:
            os.environ[env_name] = val


if not KEYLESS:
    _load_dotenv(_credential_file())
    _load_auth_json()


def get_key(name: str) -> str | None:
    """读取一个凭据，未配置返回 None。"""
    return None if KEYLESS else (os.environ.get(name) or None)


def _jwt_expired(token: str) -> bool:
    """判断 JWT 是否已过期（无需网络请求）；非 JWT/无 exp 视为未过期，畸形载荷视为不可用。"""
    import base64 as _b64
    import json as _json
    import time as _time

    if not isinstance(token, str) or token.count(".") != 2:
        return False
    try:
        part = token.split(".")[1]
        part += "=" * (-len(part) % 4)
        payload = _json.loads(_b64.urlsafe_b64decode(part))
    except Exception:
        return False
    if not isinstance(payload, dict):
        return True
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)):
        return False
    return _time.time() >= exp


def openai_auth_usable() -> bool:
    """OpenAI 凭据是否值得注册为搜索源。

    失效的登录态（JWT 已过期）不再注册：否则每轮路由都会先试一次、
    必然 401，白占一个搜索名额并浪费一次往返（实测 422ms 后失败）。
    """
    auth = resolve_openai_auth()
    if not auth:
        return False
    secret, kind = auth
    return not _jwt_expired(secret)


def resolve_openai_auth() -> tuple[str, str] | None:
    """解析 OpenAI 搜索凭据，返回 (secret, kind)。kind ∈ {"codex", "key"}。

    优先级：
      1. OPENAI_CODEX_TOKEN 环境变量（已登录的 OpenAI 会话凭据）
      2. 本机 Pi/Codex 已保存的会话登录态
      3. OPENAI_API_KEY（真 API Key，走官方/网关 Responses）

    自动跳过已过期的 JWT 会话凭据，避免旧登录态屏蔽有效 Codex token 或 API Key。
    绝不在日志或返回值中泄露 secret；调用方负责脱敏。
    """
    if KEYLESS:
        return None
    import json as _json
    from pathlib import Path as _Path

    candidates: list[tuple[str, str]] = []
    env_codex = os.environ.get("OPENAI_CODEX_TOKEN") or None
    if env_codex:
        candidates.append((env_codex, "codex"))
    # 本机已有登录会话：Pi 与 Codex 两处都可能是"长期都有"的订阅授权
    auth_pi = _Path.home() / ".pi" / "agent" / "auth.json"
    if auth_pi.exists():
        try:
            d = _json.loads(auth_pi.read_text(encoding="utf-8"))
            v = (d.get("openai-codex") or {}).get("access")
            if isinstance(v, str) and v:
                candidates.append((v, "codex"))
        except Exception:
            pass
    auth_codex = _Path.home() / ".codex" / "auth.json"
    if auth_codex.exists():
        try:
            d = _json.loads(auth_codex.read_text(encoding="utf-8"))
            v = (d.get("tokens") or {}).get("access_token")
            if isinstance(v, str) and v:
                candidates.append((v, "codex"))
        except Exception:
            pass
    for secret, kind in candidates:
        if not _jwt_expired(secret):
            return secret, kind
    env_key = os.environ.get("OPENAI_API_KEY") or None
    if env_key:
        return env_key, "key"
    return None


def _env_float(name: str, default: float, minimum: float,
               maximum: float) -> float:
    """读取有界有限 float；非法、NaN/Inf 或越界都回退默认值。"""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or not minimum <= value <= maximum:
        return default
    return value


def normalize_search_bias(value: float | None, default: float = 1.2) -> float:
    """返回真正参与计算的搜索倾向系数（0.5–3.0，非法则回退）。"""
    candidate = default if value is None else value
    try:
        normalized = float(candidate)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(normalized):
        return default
    return min(3.0, max(0.5, normalized))


# 常用阈值（可按需调整；两个都可以用环境变量覆盖）
class Defaults:
    # Search Trigger：超过阈值才搜索（SEARCHBRAIN_NEED_THRESHOLD 可覆盖）。
    NEED_THRESHOLD = _env_float("SEARCHBRAIN_NEED_THRESHOLD", 0.35, 0.0, 1.0)
    # 搜索倾向系数：1.0 = 原样；默认 1.50 让"边界题"更容易落到搜索侧——
    # 用户侧额度普遍用不完，漏搜（答案过期/片面）的代价高于多搜一次。
    # 1.20 时 0.30 临界题只升到 0.36，刚好越线；1.50 时升到 0.45，
    # 灰区更多交给规则直接放行，只有明确负向信号才不搜。
    # 环境变量 SEARCHBRAIN_SEARCH_BIAS 可覆盖，安全范围 0.5–3.0。
    SEARCH_BIAS = _env_float("SEARCHBRAIN_SEARCH_BIAS", 1.50, 0.5, 3.0)
    # 单次搜索成本上限（美元），超过则强制停止
    MAX_COST = 0.20
    MAX_QUERIES = 12
    MAX_ROUNDS = 4
    # InfoGap 模型化：S3/S4 档位、规则无缺口时，用小模型补判一次
    GAP_MODEL_ENABLED = True
    # Trigger 灰区模型仲裁：规则分低于阈值但无明确负向时，用小模型判一次
    # "该不该搜"（判要搜按 S1 档起步）。SEARCHBRAIN_TRIGGER_MODEL=0 关闭。
    TRIGGER_MODEL_ENABLED = env_bool("SEARCHBRAIN_TRIGGER_MODEL", True)
