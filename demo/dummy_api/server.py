"""Dummy Search API Server.

Runs offline on 127.0.0.1:9200 using standard library http.server.ThreadingHTTPServer.
Provides constant responses for /search and /health.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from urllib.parse import urlparse


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("DUMMY_API_PORT", 9200))


class DummyAPIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Log format: METHOD PATH STATUS
        status = args[1] if len(args) > 1 else "-"
        print(f"[dummy_api] {self.command} {self.path} {status}", file=sys.stderr)

    def _send_json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, {"ok": True})
            elif parsed.path == "/search":
                self._send_json(200, {"results": ["alpha", "beta", "gamma"], "count": 3})
            else:
                self._send_json(404, {"error": "Not found"})
        except Exception as e:
            print(f"[dummy_api] Error handling GET {self.path}: {e}", file=sys.stderr)
            try:
                self._send_json(500, {"error": str(e)})
            except Exception:
                pass

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/search":
                # Consume payload if present
                content_length = int(self.headers.get("Content-Length", 0))
                if content_length > 0:
                    self.rfile.read(content_length)
                self._send_json(200, {"results": ["alpha", "beta", "gamma"], "count": 3})
            else:
                self._send_json(404, {"error": "Not found"})
        except Exception as e:
            print(f"[dummy_api] Error handling POST {self.path}: {e}", file=sys.stderr)
            try:
                self._send_json(500, {"error": str(e)})
            except Exception:
                pass


def create_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Create and return a ThreadingHTTPServer instance bound to 127.0.0.1."""
    server = ThreadingHTTPServer((host, port), DummyAPIHandler)
    server.daemon_threads = True
    return server


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    server = create_server(host, port)
    actual_port = server.server_address[1]
    print(f"Dummy API Server listening on http://{host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT
    run_server(port=port)
