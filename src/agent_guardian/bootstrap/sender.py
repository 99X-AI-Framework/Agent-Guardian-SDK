"""Bounded background TCP sender thread for Agent Guardian worker telemetry."""

from __future__ import annotations

import asyncio
import errno
import json
import math
import os
import queue
import select
import socket
import struct
import threading
import time
from typing import Any


MAX_MESSAGE_BYTES = 1_048_576
DEFAULT_QUEUE_MAXSIZE = 1000
DEFAULT_CONNECT_TIMEOUT_SEC = 5.0  # SRS 5.1: IPC connect timeout defaults to 5 seconds (configurable)

_INPROGRESS_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EINPROGRESS", None),
        getattr(errno, "EALREADY", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "WSAEWOULDBLOCK", 10035),
        getattr(errno, "WSAEINPROGRESS", 10036),
        getattr(errno, "WSAEALREADY", 10037),
    )
    if code is not None
)


def parse_connect_timeout(
    value: Any,
    default: float = DEFAULT_CONNECT_TIMEOUT_SEC,
) -> float:
    """Parse a positive finite connect timeout in seconds, falling back to default (SRS 5.1)."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed <= 0.0:
        return default
    return parsed


def parse_telemetry_auth(value: Any) -> bool:
    """Return True when telemetry socket authentication (GUARDIAN_TELEMETRY_AUTH=1) is enabled."""
    raw = os.environ.get("GUARDIAN_TELEMETRY_AUTH") if value is None else value
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw == 1
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return False


def encode_frame(message: dict[str, Any]) -> bytes:
    """Encode a worker message dict as a 4-byte big-endian length-prefixed UTF-8 JSON frame."""
    body = json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if not body or len(body) > MAX_MESSAGE_BYTES:
        raise ValueError(f"Encoded message size {len(body)} out of valid range (1..{MAX_MESSAGE_BYTES})")
    return struct.pack(">I", len(body)) + body


frame_message = encode_frame


class Sender:
    """Non-blocking bounded queue backed by a daemon TCP sender thread."""

    def __init__(
        self,
        port: int | str,
        host: str | int = "127.0.0.1",
        maxsize: int = DEFAULT_QUEUE_MAXSIZE,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_SEC,
        io_timeout: float = 1.0,
        auto_start: bool = True,
        *,
        protocol_version: str = "1.0",
        run_id: str | None = None,
        token: str | None = None,
        telemetry_auth: bool | str | None = None,
    ) -> None:
        if isinstance(port, str) and isinstance(host, int):
            self.host = port
            self.port = host
        else:
            self.port = int(port)
            self.host = str(host)

        self.maxsize = maxsize
        self.connect_timeout = parse_connect_timeout(connect_timeout)
        self.io_timeout = float(io_timeout)
        self._protocol_version = str(protocol_version)
        self._run_id = str(run_id) if run_id is not None else str(os.environ.get("GUARDIAN_RUN_ID") or "")
        # Never expose _token in repr, logs, or error strings (REQ-4.2, REQ-5.4, SRS 5.3).
        self._token = str(token) if token is not None else str(os.environ.get("GUARDIAN_RUN_TOKEN") or "")
        self.telemetry_auth = parse_telemetry_auth(telemetry_auth)

        self.queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=maxsize)
        self._queue = self.queue

        self._lock = threading.Lock()
        self._dropped_count = 0
        self._stop_event = threading.Event()
        self._flush_deadline: float | None = None
        self._final_message: dict[str, Any] | None = None
        self._sock: socket.socket | None = None
        self._connect_failed = False

        self._thread = threading.Thread(
            target=self._run,
            name="agent-guardian-sender",
            daemon=True,
        )
        if auto_start:
            self.start()

    def start(self) -> None:
        """Start the background daemon sender thread if not already started."""
        if self._thread.ident is None:
            try:
                self._thread.start()
            except RuntimeError:
                pass

    @property
    def protocol_version(self) -> str:
        """Return the active protocol version agreed with Worker / DirectiveClient (REQ-5.5)."""
        with self._lock:
            return self._protocol_version

    def set_protocol_version(self, version: str) -> None:
        """Synchronize Sender protocol version after REQ-5.5 handshake negotiation."""
        with self._lock:
            self._protocol_version = str(version)

    def __repr__(self) -> str:
        return (
            f"Sender(host={self.host!r}, port={self.port}, "
            f"protocol_version={self.protocol_version!r}, telemetry_auth={self.telemetry_auth})"
        )

    def _should_send_telemetry_auth(self) -> bool:
        """Send TELEMETRY_AUTH only when enabled and never in frozen protocol v1.0 mode."""
        with self._lock:
            return bool(self.telemetry_auth) and self._protocol_version != "1.0"

    @property
    def dropped_count(self) -> int:
        """Return total number of messages dropped due to queue overflow or send errors."""
        with self._lock:
            return self._dropped_count

    @property
    def queue_depth(self) -> int:
        """Return current number of queued messages awaiting transmission."""
        return self.queue.qsize()

    def _increment_dropped(self, count: int = 1) -> None:
        with self._lock:
            self._dropped_count += count

    def enqueue(self, message: dict[str, Any]) -> bool:
        """Non-blockingly enqueue a message; increments dropped_count on overflow. Never raises."""
        try:
            if self._stop_event.is_set():
                self._increment_dropped(1)
                return False
            self.queue.put_nowait(message)
            return True
        except queue.Full:
            self._increment_dropped(1)
            return False
        except Exception:
            return False

    send = enqueue
    put = enqueue

    def _remaining_budget(self, default_timeout: float) -> float:
        deadline = self._flush_deadline
        if deadline is None:
            return default_timeout
        remaining = deadline - time.monotonic()
        return max(0.01, min(default_timeout, remaining))

    def _deadline_expired(self) -> bool:
        deadline = self._flush_deadline
        return deadline is not None and time.monotonic() >= deadline

    def _close_socket(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _connect_with_budget(self, initial_budget: float) -> socket.socket | None:
        """Connect within initial_budget while dynamically honouring any shutdown _flush_deadline."""
        connect_deadline = time.monotonic() + max(0.01, initial_budget)
        try:
            addr_infos = socket.getaddrinfo(self.host, self.port, 0, socket.SOCK_STREAM)
        except Exception:
            return None

        for af, socktype, proto, _, sockaddr in addr_infos:
            if self._deadline_expired() or time.monotonic() >= connect_deadline:
                return None

            sock: socket.socket | None = None
            try:
                sock = socket.socket(af, socktype, proto)
                sock.setblocking(False)
                err = sock.connect_ex(sockaddr)
                if err == 0:
                    sock.settimeout(self._remaining_budget(self.io_timeout))
                    return sock
                if err not in _INPROGRESS_ERRNOS:
                    sock.close()
                    sock = None
                    continue

                while True:
                    effective_deadline = connect_deadline
                    flush_deadline = self._flush_deadline
                    if flush_deadline is not None:
                        effective_deadline = min(effective_deadline, flush_deadline)
                    remaining = effective_deadline - time.monotonic()
                    if remaining <= 0.0:
                        sock.close()
                        sock = None
                        return None

                    _, writable, exceptional = select.select(
                        [],
                        [sock],
                        [sock],
                        min(0.05, remaining),
                    )
                    if writable or exceptional:
                        so_error = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                        if so_error == 0 and not (exceptional and not writable):
                            sock.settimeout(self._remaining_budget(self.io_timeout))
                            return sock
                        sock.close()
                        sock = None
                        break
            except Exception:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
                sock = None

        return None

    @staticmethod
    def _is_socket_closed_by_peer(sock: socket.socket) -> bool:
        """Non-blockingly check whether the peer has closed or reset an idle TCP socket."""
        try:
            readable, _, exceptional = select.select([sock], [], [sock], 0.0)
            if exceptional:
                return True
            if not readable:
                return False
            sock.setblocking(False)
            try:
                data = sock.recv(1, socket.MSG_PEEK)
                return data == b""
            except BlockingIOError:
                return False
            except OSError:
                return True
        except OSError:
            return True

    def _ensure_connected(self) -> socket.socket | None:
        if self._sock is not None:
            if not self._is_socket_closed_by_peer(self._sock):
                return self._sock
            self._close_socket()
        if self._deadline_expired():
            return None
        if self._stop_event.is_set() and self._connect_failed:
            return None

        timeout = self._remaining_budget(self.connect_timeout)
        sock = self._connect_with_budget(timeout)
        if sock is not None:
            if self._should_send_telemetry_auth():
                try:
                    auth_frame = encode_frame(
                        {
                            "type": "TELEMETRY_AUTH",
                            "run_id": self._run_id,
                            "token": self._token,
                        }
                    )
                    sock.settimeout(self._remaining_budget(self.io_timeout))
                    sock.sendall(auth_frame)
                except Exception:
                    self._connect_failed = True
                    try:
                        sock.close()
                    except Exception:
                        pass
                    return None
            self._sock = sock
            self._connect_failed = False
            return sock

        self._connect_failed = True
        self._close_socket()
        return None

    def _send_raw_message(self, message: dict[str, Any]) -> bool:
        try:
            frame = encode_frame(message)
        except Exception:
            self._increment_dropped(1)
            return True

        had_cached_socket = self._sock is not None
        sock = self._ensure_connected()
        if sock is None:
            return False

        try:
            sock.settimeout(self._remaining_budget(self.io_timeout))
            sock.sendall(frame)
            return True
        except Exception:
            self._close_socket()
            if had_cached_socket and not self._deadline_expired():
                reconnected = self._ensure_connected()
                if reconnected is not None:
                    try:
                        reconnected.settimeout(self._remaining_budget(self.io_timeout))
                        reconnected.sendall(frame)
                        return True
                    except Exception:
                        self._close_socket()
            self._connect_failed = True
            return False

    def _drain_without_sending(self) -> None:
        drained = 0
        while True:
            try:
                self.queue.get_nowait()
                self.queue.task_done()
                drained += 1
            except queue.Empty:
                break
        if drained:
            self._increment_dropped(drained)

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set() or not self.queue.empty():
                if self._stop_event.is_set() and (self._deadline_expired() or self._connect_failed):
                    self._drain_without_sending()
                    break

                try:
                    msg = self.queue.get(timeout=0.01)
                except queue.Empty:
                    continue

                try:
                    sent = self._send_raw_message(msg)
                    if not sent:
                        self._increment_dropped(1)
                        if self._stop_event.is_set():
                            self._drain_without_sending()
                            break
                        self._stop_event.wait(0.05)
                finally:
                    self.queue.task_done()

            with self._lock:
                final_msg = self._final_message
                self._final_message = None

            if final_msg is not None and not self._deadline_expired() and not self._connect_failed:
                if not self._send_raw_message(final_msg):
                    self._increment_dropped(1)
        finally:
            self._close_socket()

    def wait_until_drained(self, timeout: float = 0.5) -> bool:
        """Wait boundedly for currently queued messages (e.g. TOOL_START) to flush without stopping Sender (REQ-5.11)."""
        deadline = time.monotonic() + max(0.01, float(timeout))
        while time.monotonic() < deadline:
            if self._stop_event.is_set() or self._connect_failed:
                return False
            if self.queue.unfinished_tasks == 0:
                return True
            time.sleep(min(0.005, max(0.001, deadline - time.monotonic())))
        return self.queue.unfinished_tasks == 0

    async def wait_until_drained_async(self, timeout: float = 0.5) -> bool:
        """Await bounded flush of queued messages without blocking the asyncio event loop (REQ-2.6, REQ-5.11)."""
        deadline = time.monotonic() + max(0.01, float(timeout))
        while time.monotonic() < deadline:
            if self._stop_event.is_set() or self._connect_failed:
                return False
            if self.queue.unfinished_tasks == 0:
                return True
            await asyncio.sleep(min(0.005, max(0.001, deadline - time.monotonic())))
        return self.queue.unfinished_tasks == 0

    def flush(self, timeout: float = 2.0, final_message: dict[str, Any] | None = None) -> None:
        """Drain queued messages and deliver final_message within timeout seconds. Never raises."""
        try:
            deadline = time.monotonic() + max(0.0, float(timeout))
            with self._lock:
                if final_message is not None:
                    self._final_message = final_message
                self._flush_deadline = deadline

            self._stop_event.set()
            if self._thread.ident is None:
                self.start()

            if self._thread.is_alive() and threading.current_thread() is not self._thread:
                remaining = max(0.0, deadline - time.monotonic())
                self._thread.join(timeout=remaining + 0.05)

            if self._thread.is_alive():
                self._close_socket()
        except Exception:
            pass

    def close(self, timeout: float = 2.0) -> None:
        """Close the sender thread and socket, waiting up to timeout seconds."""
        self.flush(timeout=timeout)


BoundedSender = Sender
