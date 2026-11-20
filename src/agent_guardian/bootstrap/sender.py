"""Bounded background TCP sender thread for Agent Guardian worker telemetry."""

from __future__ import annotations

import json
import queue
import socket
import struct
import threading
import time
from typing import Any


MAX_MESSAGE_BYTES = 1_048_576
DEFAULT_QUEUE_MAXSIZE = 1000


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
        connect_timeout: float = 1.0,
        io_timeout: float = 1.0,
        auto_start: bool = True,
    ) -> None:
        if isinstance(port, str) and isinstance(host, int):
            self.host = port
            self.port = host
        else:
            self.port = int(port)
            self.host = str(host)

        self.maxsize = maxsize
        self.connect_timeout = float(connect_timeout)
        self.io_timeout = float(io_timeout)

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

    def _ensure_connected(self) -> socket.socket | None:
        if self._sock is not None:
            return self._sock
        if self._deadline_expired():
            return None
        if self._stop_event.is_set() and self._connect_failed:
            return None

        timeout = self._remaining_budget(self.connect_timeout)
        try:
            sock = socket.create_connection((self.host, self.port), timeout=timeout)
            sock.settimeout(self._remaining_budget(self.io_timeout))
            self._sock = sock
            self._connect_failed = False
            return sock
        except Exception:
            self._connect_failed = True
            self._close_socket()
            return None

    def _send_raw_message(self, message: dict[str, Any]) -> bool:
        try:
            frame = encode_frame(message)
        except Exception:
            self._increment_dropped(1)
            return True

        sock = self._ensure_connected()
        if sock is None:
            return False

        try:
            sock.settimeout(self._remaining_budget(self.io_timeout))
            sock.sendall(frame)
            return True
        except Exception:
            self._connect_failed = True
            self._close_socket()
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
                self._thread.join(timeout=remaining)

            if self._thread.is_alive():
                self._close_socket()
        except Exception:
            pass

    def close(self, timeout: float = 2.0) -> None:
        """Close the sender thread and socket, waiting up to timeout seconds."""
        self.flush(timeout=timeout)


BoundedSender = Sender
