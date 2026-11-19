"""Fake OpenAI-compatible LLM Server.

Runs offline on 127.0.0.1:9100 using standard library http.server.ThreadingHTTPServer.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("FAKE_LLM_PORT", 9100))


class FakeLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Log format: METHOD PATH STATUS
        status = args[1] if len(args) > 1 else "-"
        print(f"[fake_llm_server] {self.command} {self.path} {status}", file=sys.stderr)

    def _send_json(self, status: int, data: dict, headers: dict = None):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if headers:
            for k, v in headers.items():
                self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path == "/health":
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "Not found"})
        except Exception as e:
            print(f"[fake_llm_server] Error handling GET {self.path}: {e}", file=sys.stderr)
            try:
                self._send_json(500, {"error": str(e)})
            except Exception:
                pass

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b""

            # Check fault simulation mode
            if os.environ.get("FAKE_FAULT") == "429":
                self._send_json(
                    429,
                    {"error": {"message": "Rate limit exceeded", "type": "requests", "code": 429}},
                    headers={"Retry-After": 1},
                )
                return

            if self.path == "/v1/chat/completions":
                req_model = "fake-model"
                if raw_body:
                    try:
                        req_data = json.loads(raw_body.decode("utf-8"))
                        req_model = req_data.get("model", "fake-model")
                    except Exception:
                        pass

                response_data = {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "I will search for the answer.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 8,
                        "total_tokens": 18,
                    },
                }
                self._send_json(200, response_data)
            else:
                self._send_json(404, {"error": "Not found"})
        except Exception as e:
            print(f"[fake_llm_server] Error handling POST {self.path}: {e}", file=sys.stderr)
            try:
                self._send_json(500, {"error": str(e)})
            except Exception:
                pass


def create_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Create and return a ThreadingHTTPServer instance bound to 127.0.0.1."""
    server = ThreadingHTTPServer((host, port), FakeLLMHandler)
    server.daemon_threads = True
    return server


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    server = create_server(host, port)
    actual_port = server.server_address[1]
    print(f"Fake LLM Server listening on http://{host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT
    run_server(port=port)
