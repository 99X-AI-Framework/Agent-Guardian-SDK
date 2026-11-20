"""Loopback TCP ingestion for framed worker messages.

This module only frames and queues bytes. JSON validation and all database work
belong to the Supervisor processor, never a TCP handler.
"""

from __future__ import annotations

import json
import queue
import socketserver
import struct
import sys
import threading
from typing import BinaryIO


MAX_MESSAGE_BYTES = 1_048_576


def encode(message: dict) -> bytes:
    """Encode a JSON object as a four-byte big-endian length-prefixed frame."""
    body = json.dumps(message, separators=(",", ":")).encode("utf-8")
    if not body or len(body) > MAX_MESSAGE_BYTES:
        raise ValueError("message length must be between 1 and 1048576 bytes")
    return struct.pack(">I", len(body)) + body


def _read_exact(sock_file: BinaryIO, length: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        chunk = sock_file.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_message(sock_file: BinaryIO) -> bytes | None:
    """Read one frame, returning ``None`` on clean EOF and rejecting bad frames."""
    header = sock_file.read(4)
    if not header:
        return None
    if len(header) < 4:
        remainder = _read_exact(sock_file, 4 - len(header))
        if remainder is None:
            raise ValueError("truncated frame header")
        header += remainder
    length = struct.unpack(">I", header)[0]
    if length == 0 or length > MAX_MESSAGE_BYTES:
        raise ValueError("invalid frame length")
    payload = _read_exact(sock_file, length)
    if payload is None:
        raise ValueError("truncated frame payload")
    return payload


class _IngestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server: IngestServer = self.server  # type: ignore[assignment]
        while True:
            try:
                payload = read_message(self.rfile)
            except ValueError as exc:
                server._increment("rejected_oversize")
                print(f"WARNING: rejected framed client message: {exc}", file=sys.stderr, flush=True)
                break
            if payload is None:
                break
            server._increment("received")
            try:
                server.message_queue.put_nowait(payload)
                server._increment("queued")
            except queue.Full:
                server._increment("dropped_queue_full")


class IngestServer(socketserver.ThreadingTCPServer):
    """A loopback-only threaded receiver that queues raw, validly framed bytes."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port: int, message_queue: queue.Queue[bytes] | None = None) -> None:
        self.message_queue = message_queue or queue.Queue(maxsize=10_000)
        self._stats = {"received": 0, "queued": 0, "dropped_queue_full": 0, "rejected_oversize": 0}
        self._stats_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        super().__init__(("127.0.0.1", port), _IngestHandler)

    def _increment(self, name: str) -> None:
        with self._stats_lock:
            self._stats[name] += 1

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def start(self) -> None:
        """Start serving in a daemon thread."""
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.serve_forever, daemon=True, name="guardian-ingest")
        self._thread.start()

    def stop(self) -> None:
        """Stop serving and release the loopback socket."""
        self.shutdown()
        self.server_close()
        if self._thread:
            self._thread.join(timeout=2)
