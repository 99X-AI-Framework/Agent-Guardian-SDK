"""Loopback FakeSupervisor test harness for Stage 9 & Stage 10 directive channel tests.

# TODO(M4): Test-only stand-in for M4's bidirectional Supervisor control-plane socket
# (REQ-5.4..REQ-5.10). Uses identical 4-byte big-endian length-prefixed UTF-8 JSON frames.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import hmac
import json
import socket
import socketserver
import threading
import time
from typing import Any, Callable
import uuid

from agent_guardian.supervisor.tcp_server import encode, read_message


DirectiveHandler = Callable[[dict[str, Any]], dict[str, Any] | list[dict[str, Any]] | bytes | None]


def make_directive_frame(
    *,
    action: str = "CONTINUE",
    correlation_id: str,
    message_id: str | None = None,
    expires_at: str | None = None,
    expires_in_sec: float = 30.0,
    parameters: dict[str, Any] | None = None,
    protocol_version: str = "1.1",
) -> dict[str, Any]:
    """Build a valid Supervisor DIRECTIVE dictionary for FakeSupervisor responses."""
    resolved_expires = (
        expires_at
        if expires_at is not None
        else (datetime.now(timezone.utc) + timedelta(seconds=expires_in_sec)).isoformat().replace("+00:00", "Z")
    )
    return {
        "type": "DIRECTIVE",
        "protocol_version": protocol_version,
        "message_id": message_id if message_id is not None else str(uuid.uuid4()),
        "correlation_id": correlation_id,
        "expires_at": resolved_expires,
        "action": action,
        "parameters": dict(parameters or {}),
    }


class _FakeDirectiveTCPHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server: FakeSupervisor = self.server  # type: ignore[assignment]
        server._register_client_socket(self.connection)
        try:
            # 1. Expect HELLO frame on connection open (REQ-5.4, REQ-5.5)
            raw_hello = read_message(self.rfile)
            if raw_hello is None:
                return
            hello = json.loads(raw_hello.decode("utf-8"))
            server._record_handshake(hello)

            if hello.get("type") != "HELLO":
                ack_err = {"type": "HELLO_ACK", "ok": False, "error": "expected HELLO"}
                self.wfile.write(encode(ack_err))
                self.wfile.flush()
                return

            client_token = str(hello.get("token") or "")
            if server.expected_token is not None and not hmac.compare_digest(client_token, server.expected_token):
                server._increment_rejected_handshakes()
                ack_bad = {"type": "HELLO_ACK", "ok": False, "error": "invalid run token"}
                self.wfile.write(encode(ack_bad))
                self.wfile.flush()
                return

            client_versions = hello.get("supported_versions") or []
            if server.forced_version is not None:
                chosen_version = server.forced_version
            elif "1.1" in client_versions:
                chosen_version = "1.1"
            elif "1.0" in client_versions:
                chosen_version = "1.0"
            else:
                chosen_version = "1.1"

            ack_ok: dict[str, Any] = {
                "type": "HELLO_ACK",
                "ok": True,
                "protocol_version": chosen_version,
                "gated_tools": list(server.gated_tools),
            }
            self.wfile.write(encode(ack_ok))
            self.wfile.flush()

            # 2. Serve DIRECTIVE_REQUEST frames on the authenticated connection
            while not server._stopped.is_set():
                raw_req = read_message(self.rfile)
                if raw_req is None:
                    break
                req = json.loads(raw_req.decode("utf-8"))
                server._record_request(req)

                delay_sec, reply_spec = server._next_reply(req, chosen_version)
                if delay_sec > 0.0:
                    if server._stopped.wait(timeout=delay_sec):
                        break

                if reply_spec is None:
                    continue
                if isinstance(reply_spec, bytes):
                    self.wfile.write(reply_spec)
                    self.wfile.flush()
                elif isinstance(reply_spec, list):
                    for item in reply_spec:
                        self.wfile.write(item if isinstance(item, bytes) else encode(item))
                    self.wfile.flush()
                else:
                    self.wfile.write(encode(reply_spec))
                    self.wfile.flush()
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        finally:
            server._unregister_client_socket(self.connection)


class FakeSupervisor(socketserver.ThreadingTCPServer):
    """Loopback-only controllable fake Supervisor for directive authentication, negotiation & fault tests."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        port: int = 0,
        *,
        expected_token: str | None = None,
        forced_version: str | None = None,
        gated_tools: list[str] | None = None,
        default_delay_sec: float = 0.0,
        handler: DirectiveHandler | None = None,
    ) -> None:
        self.expected_token = expected_token
        self.forced_version = forced_version
        self.gated_tools: list[str] = list(gated_tools or [])
        self.default_delay_sec = float(default_delay_sec)
        self._handler = handler

        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._queued_replies: deque[tuple[float, Any]] = deque()
        self._client_sockets: set[socket.socket] = set()
        self.handshakes: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.rejected_handshakes = 0
        super().__init__(("127.0.0.1", port), _FakeDirectiveTCPHandler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def _register_client_socket(self, sock: socket.socket) -> None:
        with self._lock:
            self._client_sockets.add(sock)

    def _unregister_client_socket(self, sock: socket.socket) -> None:
        with self._lock:
            self._client_sockets.discard(sock)

    def _record_handshake(self, hello: dict[str, Any]) -> None:
        with self._lock:
            self.handshakes.append(hello)

    def _record_request(self, req: dict[str, Any]) -> None:
        with self._lock:
            self.requests.append(req)

    def _increment_rejected_handshakes(self) -> None:
        with self._lock:
            self.rejected_handshakes += 1

    def enqueue_reply(
        self,
        reply: dict[str, Any] | list[dict[str, Any]] | bytes | Callable[[dict[str, Any]], Any] | None,
        *,
        delay_sec: float = 0.0,
    ) -> None:
        """Enqueue a canned reply (or callable/raw bytes/None for hang) with optional simulated delay."""
        with self._lock:
            self._queued_replies.append((float(delay_sec), reply))

    def set_handler(self, handler: DirectiveHandler | None) -> None:
        with self._lock:
            self._handler = handler

    def _next_reply(self, req: dict[str, Any], chosen_version: str) -> tuple[float, Any]:
        with self._lock:
            if self._queued_replies:
                delay_sec, item = self._queued_replies.popleft()
                if callable(item):
                    return delay_sec, item(req)
                return delay_sec, item
            handler = self._handler
            default_delay = self.default_delay_sec

        if handler is not None:
            return default_delay, handler(req)

        return default_delay, make_directive_frame(
            action="CONTINUE",
            correlation_id=str(req.get("correlation_id") or ""),
            protocol_version=chosen_version,
        )

    def start(self) -> FakeSupervisor:
        if self._thread and self._thread.is_alive():
            return self
        self._stopped.clear()
        self._thread = threading.Thread(
            target=self.serve_forever,
            name="fake-supervisor-directive",
            daemon=True,
        )
        self._thread.start()
        time.sleep(0.01)
        return self

    def kill_connections(self) -> None:
        """Force-close all active worker sockets immediately to simulate mid-run Supervisor crash."""
        with self._lock:
            socks = list(self._client_sockets)
            self._client_sockets.clear()
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def stop(self) -> None:
        """Stop accepting new connections and terminate all active worker sockets."""
        self._stopped.set()
        self.kill_connections()
        try:
            self.shutdown()
        except Exception:
            pass
        try:
            self.server_close()
        except Exception:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> FakeSupervisor:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
