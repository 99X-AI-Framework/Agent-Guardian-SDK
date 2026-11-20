"""Local constant-result API for Agent Guardian demos."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


LOOPBACK_HOST = "127.0.0.1"
SEARCH_RESPONSE = {"results": ["alpha", "beta", "gamma"], "count": 3}


class DummyAPIHandler(BaseHTTPRequestHandler):
    """Serve deterministic health and search responses."""

    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self) -> None:
        try:
            path = self.path.split("?", 1)[0]
            if path == "/health" and self.command == "GET":
                self._json(HTTPStatus.OK, {"ok": True})
            elif path == "/search" and self.command in {"GET", "POST"}:
                self._json(HTTPStatus.OK, SEARCH_RESPONSE)
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception:
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal server error"})

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            self._handle()
        except Exception:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid request"})

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.command} {self.path} {args[1]}", flush=True)


def create_server(host: str = LOOPBACK_HOST, port: int = 0) -> ThreadingHTTPServer:
    """Create a loopback-only server; passing another host is prohibited."""
    if host != LOOPBACK_HOST:
        raise ValueError("dummy API server may bind only to 127.0.0.1")
    return ThreadingHTTPServer((LOOPBACK_HOST, port), DummyAPIHandler)


def main() -> None:
    server = create_server(port=int(os.environ.get("DUMMY_API_PORT", "9200")))
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
