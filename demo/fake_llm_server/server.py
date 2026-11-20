"""Local fake OpenAI-compatible server for Agent Guardian demos."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


LOOPBACK_HOST = "127.0.0.1"


class FakeLLMHandler(BaseHTTPRequestHandler):
    """Serve a minimal local OpenAI chat-completions API."""

    def _json(self, status: int, data: dict, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        try:
            if self.path == "/health":
                self._json(HTTPStatus.OK, {"ok": True})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception:
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal server error"})

    def do_POST(self) -> None:
        try:
            if self.path != "/v1/chat/completions":
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"
            if os.environ.get("FAKE_FAULT") == "429":
                self._json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "simulated rate limit"}, {"Retry-After": "1"})
                return
            request = json.loads(body)
            self._json(HTTPStatus.OK, {
                "id": "chatcmpl-fake", "object": "chat.completion",
                "model": request.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "I will search for the answer."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            })
        except Exception:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid request"})

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.command} {self.path} {args[1]}", flush=True)


def create_server(host: str = LOOPBACK_HOST, port: int = 0) -> ThreadingHTTPServer:
    """Create a loopback-only server; passing another host is prohibited."""
    if host != LOOPBACK_HOST:
        raise ValueError("fake LLM server may bind only to 127.0.0.1")
    return ThreadingHTTPServer((LOOPBACK_HOST, port), FakeLLMHandler)


def main() -> None:
    server = create_server(port=int(os.environ.get("FAKE_LLM_PORT", "9100")))
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
