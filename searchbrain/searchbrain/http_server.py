"""SearchBrain 极简 HTTP API（零依赖，stdlib）。

把 search() 暴露成一个本地 HTTP 服务，供任何能发 HTTP 的客户端调用：

    POST /search   {"query": "...", "mode": "auto", "search_bias": null,
                    "output": "full|compact|facts"}
    GET  /health   {"ok": true, "version": "..."}

运行：
    python -m searchbrain.http_server
    # 或指定端口：SEARCHBRAIN_HTTP_PORT=8973 python -m searchbrain.http_server

默认只监听 127.0.0.1（本机）；如需局域网访问设 SEARCHBRAIN_HTTP_HOST=0.0.0.0。
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .models import SearchMode, SearchRequest
from .orchestrator import search

_HOST = __import__("os").environ.get("SEARCHBRAIN_HTTP_HOST", "127.0.0.1")
_PORT = int(__import__("os").environ.get("SEARCHBRAIN_HTTP_PORT", "8973"))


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
    except (json.JSONDecodeError, UnicodeDecodeError):
        handler._send_json({"error": "invalid json"}, 400)
        return None


class SearchBrainHandler(BaseHTTPRequestHandler):
    server_version = "SearchBrain/0.1"

    # ---- HTTP 方法 ----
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
        exact = payload.get("exact")
        if exact is not None and (not isinstance(exact, str) or not exact.strip() or len(exact) > 160):
            self._send_json({"error": "exact must contain 1-160 characters"}, 400)
            return
        mode_raw = payload.get("mode", "auto")
        if not isinstance(mode_raw, str) or mode_raw not in SearchMode._value2member_map_:
            self._send_json({"error": "invalid mode"}, 400)
            return
        mode = SearchMode(mode_raw)
        bias = payload.get("search_bias")
        try:
            request = SearchRequest(query=query.strip(), mode=mode, search_bias=bias,
                                    max_queries=limit, exact=exact)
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

    # ---- 工具 ----
    def _send_json(self, obj, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.end_headers()

    def log_message(self, fmt, *args):
        # 默认每请求都打日志，静音以避免污染 stdio（MCP/嵌入场景）
        pass


def create_server(host: str | None = None,
                  port: int | None = None) -> ThreadingHTTPServer:
    """构造（但不启动）服务器，便于测试与嵌入。"""
    return ThreadingHTTPServer((host or _HOST, port or _PORT),
                               SearchBrainHandler)


def main() -> int:
    server = create_server()
    print(f"SearchBrain HTTP API 监听 http://{_HOST}:{_PORT}")
    print(f"  POST /search  |  GET /health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
