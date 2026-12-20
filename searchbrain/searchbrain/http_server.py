"""SearchBrain 极简 HTTP API（零依赖，stdlib）。

把 search() 暴露成一个本地 HTTP 服务，供任何能发 HTTP 的客户端调用：

    POST /search   {"query": "...", "mode": "auto", "search_bias": null,
                    "output": "full|compact|facts"}
    GET  /health   {"ok": true, "version": "..."}

默认只监听 127.0.0.1（本机），默认禁止跨站 Origin 访问（仅当配置
SEARCHBRAIN_HTTP_CORS_ORIGIN 白名单时回显），并支持可选 Bearer 鉴权
（SEARCHBRAIN_HTTP_TOKEN）。
"""
from __future__ import annotations

import json
import math
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .models import SearchMode, SearchRequest
from .orchestrator import search

_HOST = os.environ.get("SEARCHBRAIN_HTTP_HOST", "127.0.0.1")
_PORT = int(os.environ.get("SEARCHBRAIN_HTTP_PORT", "8973"))
_HOST_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)


def _cors_origin(handler: BaseHTTPRequestHandler) -> str | None:
    """仅当显式配置 SEARCHBRAIN_HTTP_CORS_ORIGIN 白名单且命中时回显 Origin，默认禁止跨站访问。"""
    allowed = [o.strip() for o in os.environ.get("SEARCHBRAIN_HTTP_CORS_ORIGIN", "").split(",")
               if o.strip()]
    if not allowed:
        return None
    origin = handler.headers.get("Origin", "").strip()
    if origin and origin in allowed:
        return origin
    return None


def _auth_ok(handler: BaseHTTPRequestHandler) -> bool:
    """若配置了 SEARCHBRAIN_HTTP_TOKEN，则 POST /search 必须携带匹配的 Bearer token。"""
    expected = os.environ.get("SEARCHBRAIN_HTTP_TOKEN", "").strip()
    if not expected:
        return True
    auth = handler.headers.get("Authorization", "").strip()
    return auth == f"Bearer {expected}"


def _valid_domains(raw: object) -> list[str] | None:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > 20:
        return None
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            return None
        host = item.strip().rstrip(".")
        if not host or len(host) > 120 or not _HOST_RE.match(host):
            return None
        out.append(host.lower())
    return out


def _safe_finite_float(raw: object) -> float | None:
    """将 int/float 安全转为有限 float，防止超大整数触发 OverflowError。"""
    if type(raw) not in (int, float):
        return None
    try:
        val = float(raw)
    except (OverflowError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _handler_payload(handler: BaseHTTPRequestHandler) -> dict | None:
    """读取并解析请求体 JSON；失败返回 None 并写 400。"""
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError:
        length = 0
    if length > 32_768:
        handler._send_json({"error": "request too large"}, 413)
        return None
    if length <= 0:
        handler._send_json({"error": "empty body"}, 400)
        return None
    try:
        data = json.loads(handler.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            handler._send_json({"error": "expected a JSON object"}, 400)
            return None
        return data
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError):
        handler._send_json({"error": "invalid json"}, 400)
        return None


class SearchBrainHandler(BaseHTTPRequestHandler):
    server_version = f"SearchBrain/{__version__}"

    def do_GET(self):
        if self.path in ("/health", "/healthz"):
            self._send_json({"ok": True, "version": __version__})
            return
        if self.path == "/":
            self._send_json({"service": "SearchBrain",
                             "endpoints": ["POST /search", "GET /health"]})
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/search":
            self._send_json({"error": "not found"}, 404)
            return
        # 阻断浏览器未授权跨站简单请求（如 text/plain POST 触发 CSRF 盗刷额度）
        req_origin = self.headers.get("Origin", "").strip()
        if req_origin and _cors_origin(self) is None:
            self._send_json({"error": "forbidden origin"}, 403)
            return
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json({"error": "content-type must be application/json"}, 415)
            return
        if not _auth_ok(self):
            self._send_json({"error": "unauthorized"}, 401)
            return
        payload = _handler_payload(self)
        if payload is None:
            return
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 1000:
            self._send_json({"error": "query must contain 1-1000 characters"}, 400)
            return
        limit = payload.get("max_queries")
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 12):
            self._send_json({"error": "max_queries must be an integer between 1 and 12"}, 400)
            return
        max_results = payload.get("max_results", 8)
        if type(max_results) is not int or not 1 <= max_results <= 20:
            self._send_json({"error": "max_results must be an integer between 1 and 20"}, 400)
            return
        freshness_days = payload.get("freshness_days")
        if freshness_days is not None and (type(freshness_days) is not int or not 1 <= freshness_days <= 3650):
            self._send_json({"error": "freshness_days must be an integer between 1 and 3650"}, 400)
            return
        domains = _valid_domains(payload.get("domains"))
        exclude_domains = _valid_domains(payload.get("exclude_domains"))
        if domains is None or exclude_domains is None:
            self._send_json({"error": "domains/exclude_domains must be lists of valid hostnames"}, 400)
            return
        provider_hint = payload.get("provider_hint")
        if provider_hint is not None and (not isinstance(provider_hint, str)
                                          or not provider_hint.strip() or len(provider_hint) > 40):
            self._send_json({"error": "provider_hint must be a 1-40 character string"}, 400)
            return
        max_cost = payload.get("max_cost")
        if max_cost is not None:
            parsed_cost = _safe_finite_float(max_cost)
            if parsed_cost is None or not 0 < parsed_cost <= 5.0:
                self._send_json({"error": "max_cost must be a finite number in (0, 5.0]"}, 400)
                return
            max_cost = parsed_cost
        exact = payload.get("exact")
        if exact is not None and (not isinstance(exact, str) or not exact.strip() or len(exact) > 160):
            self._send_json({"error": "exact must contain 1-160 characters"}, 400)
            return
        mode_raw = payload.get("mode", "auto")
        if not isinstance(mode_raw, str) or mode_raw not in SearchMode._value2member_map_:
            self._send_json({"error": "invalid mode"}, 400)
            return
        mode = SearchMode(mode_raw)
        bias_raw = payload.get("search_bias")
        bias = None
        if bias_raw is not None:
            bias = _safe_finite_float(bias_raw)
            if bias is None:
                self._send_json({"error": "search_bias must be a finite number"}, 400)
                return
        try:
            request = SearchRequest(
                query=query.strip(), mode=mode, max_results=max_results,
                freshness_days=freshness_days, domains=domains,
                exclude_domains=exclude_domains,
                provider_hint=provider_hint.strip() if provider_hint else None,
                max_cost=max_cost, max_queries=limit, search_bias=bias, exact=exact,
            )
            resp = search(request)
        except Exception:
            self._send_json({"error": "search failed"}, 500)
            return
        output = payload.get("output", "full")
        if output == "compact":
            body = resp.compact_dict()
        elif output == "facts":
            body = resp.facts_dict()
        else:
            body = resp.to_dict()
        self._send_json(body)

    def _send_json(self, obj, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        origin = _cors_origin(self)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        origin = _cors_origin(self)
        if not origin:
            self.send_response(403)
            self.end_headers()
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.end_headers()

    def log_message(self, fmt, *args):
        pass


def create_server(host: str | None = None,
                  port: int | None = None) -> ThreadingHTTPServer:
    """构造（但不启动）服务器，便于测试与嵌入。"""
    return ThreadingHTTPServer((host or _HOST, port or _PORT),
                               SearchBrainHandler)


def main() -> int:
    server = create_server()
    print(f"SearchBrain HTTP API 监听 http://{_HOST}:{_PORT}")
    print("  POST /search  |  GET /health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
