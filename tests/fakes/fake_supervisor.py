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
        is_telemetry_conn = False
        try:
            raw_first = read_message(self.rfile)
            if raw_first is None:
                return
            first_msg = json.loads(raw_first.decode("utf-8"))

            # Telemetry stream handling: TELEMETRY_AUTH frame or v1.0 raw event envelope
            if first_msg.get("type") == "TELEMETRY_AUTH" or (
                "event_type" in first_msg and "type" not in first_msg
            ):
                is_telemetry_conn = True
                server._register_telemetry_socket(self.connection)
                conn_frames: list[dict[str, Any]] = [first_msg]
                server._register_telemetry_connection(conn_frames)

                if first_msg.get("type") == "TELEMETRY_AUTH":
                    server._record_telemetry_auth(first_msg)
                    tok = str(first_msg.get("token") or "")
                    if server.expected_token is not None and not hmac.compare_digest(
                        tok, server.expected_token
                    ):
                        server._increment_rejected_telemetry_auths()
                        return
                else:
                    if server.require_telemetry_auth:
                        server._increment_rejected_telemetry_auths()
                        return
                    server._record_telemetry_message(first_msg)

                while not server._stopped.is_set():
                    raw_tel = read_message(self.rfile)
                    if raw_tel is None:
                        break
                    tel_msg = json.loads(raw_tel.decode("utf-8"))
                    server._append_telemetry_connection_frame(conn_frames, tel_msg)
                    server._record_telemetry_message(tel_msg)
                return

            # 1. Expect HELLO frame on directive connection open (REQ-5.4, REQ-5.5)
            hello = first_msg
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
            # INTEGRATION(M1 -> M1): optional HELLO_ACK policy fields for M1-04 / M1-05 tests.
            if server.tool_classes is not None:
                ack_ok["tool_classes"] = server.tool_classes
            if server.approval_timeout_sec is not None:
                ack_ok["approval_timeout_sec"] = server.approval_timeout_sec
            if server.check_llm_calls is not None:
                ack_ok["check_llm_calls"] = server.check_llm_calls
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
            if is_telemetry_conn:
                server._unregister_telemetry_socket(self.connection)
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
        tool_classes: Any = None,  # INTEGRATION(M1 -> M1)
        approval_timeout_sec: Any = None,  # INTEGRATION(M1 -> M1)
        check_llm_calls: Any = None,  # INTEGRATION(M1 -> M1)
        default_delay_sec: float = 0.0,
        handler: DirectiveHandler | None = None,
        require_telemetry_auth: bool = False,
    ) -> None:
        self.expected_token = expected_token
        self.forced_version = forced_version
        self.gated_tools: list[str] = list(gated_tools or [])
        self.tool_classes = tool_classes  # INTEGRATION(M1 -> M1)
        self.approval_timeout_sec = approval_timeout_sec  # INTEGRATION(M1 -> M1)
        self.check_llm_calls = check_llm_calls  # INTEGRATION(M1 -> M1)
        self.default_delay_sec = float(default_delay_sec)
        self._handler = handler
        self.require_telemetry_auth = bool(require_telemetry_auth)

        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._queued_replies: deque[tuple[float, Any]] = deque()
        self._client_sockets: set[socket.socket] = set()
        self._telemetry_sockets: set[socket.socket] = set()
        self.handshakes: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.rejected_handshakes = 0
        self.telemetry_connections: list[list[dict[str, Any]]] = []
        self.telemetry_auth_frames: list[dict[str, Any]] = []
        self.telemetry_messages: list[dict[str, Any]] = []
        self.rejected_telemetry_auths = 0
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

    def _register_telemetry_socket(self, sock: socket.socket) -> None:
        with self._lock:
            self._telemetry_sockets.add(sock)

    def _unregister_telemetry_socket(self, sock: socket.socket) -> None:
        with self._lock:
            self._telemetry_sockets.discard(sock)

    def _register_telemetry_connection(self, frames: list[dict[str, Any]]) -> None:
        with self._lock:
            self.telemetry_connections.append(frames)

    def _append_telemetry_connection_frame(
        self,
        frames: list[dict[str, Any]],
        msg: dict[str, Any],
    ) -> None:
        with self._lock:
            frames.append(msg)

    def _record_telemetry_auth(self, auth_msg: dict[str, Any]) -> None:
        with self._lock:
            self.telemetry_auth_frames.append(auth_msg)

    def _record_telemetry_message(self, msg: dict[str, Any]) -> None:
        with self._lock:
            self.telemetry_messages.append(msg)

    def _increment_rejected_telemetry_auths(self) -> None:
        with self._lock:
            self.rejected_telemetry_auths += 1

    def kill_telemetry_connections(self) -> None:
        """Force-close active telemetry client sockets to test Sender reconnect + re-auth."""
        with self._lock:
            socks = list(self._telemetry_sockets)
            self._telemetry_sockets.clear()
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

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
