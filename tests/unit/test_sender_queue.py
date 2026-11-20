"""Unit tests for the bounded background TCP sender thread and framing."""

from __future__ import annotations

import json
import queue
import socket
import struct
import time
import uuid

import pytest

from agent_guardian.bootstrap.sender import (
    DEFAULT_QUEUE_MAXSIZE,
    MAX_MESSAGE_BYTES,
    Sender,
    encode_frame,
)
from agent_guardian.contract import validate_worker_message
from agent_guardian.supervisor.tcp_server import IngestServer


def _make_valid_msg(event_type: str = "RUN_START", seq: int = 1, payload: dict | None = None) -> dict:
    msg = {
        "protocol_version": "1.0",
        "message_id": str(uuid.uuid4()),
        "run_id": "test-run-001",
        "step_id": "step-0",
        "correlation_id": str(uuid.uuid4()),
        "parent_correlation_id": None,
        "seq": seq,
        "event_type": event_type,
        "timestamp": "2026-11-20T10:00:00Z",
        "payload": payload if payload is not None else {},
    }
    assert validate_worker_message(msg) == []
    return msg


@pytest.fixture()
def ingest_server():
    messages: queue.Queue[bytes] = queue.Queue(maxsize=10_000)
    server = IngestServer(0, messages)
    server.start()
    try:
        yield server, messages
    finally:
        server.stop()


def test_encode_frame_4_byte_big_endian_and_max_size():
    msg = _make_valid_msg("RUN_START", seq=1)
    frame = encode_frame(msg)
    (length,) = struct.unpack(">I", frame[:4])
    body = frame[4:]
    assert length == len(body)
    decoded = json.loads(body.decode("utf-8"))
    assert decoded == msg
    assert validate_worker_message(decoded) == []

    oversized = _make_valid_msg(
        "TOOL_EXECUTION",
        seq=2,
        payload={
            "tool_name": "big_tool",
            "provider": "custom",
            "arguments": {},
            "output_sample": "x" * (MAX_MESSAGE_BYTES + 100),
            "status": "SUCCESS",
            "duration_ms": 1,
            "is_transport_detail": False,
        },
    )
    with pytest.raises(ValueError):
        encode_frame(oversized)


def test_framed_tcp_delivery(ingest_server):
    server, received = ingest_server
    port = server.server_address[1]

    sender = Sender(port=port)
    assert sender.maxsize == DEFAULT_QUEUE_MAXSIZE

    run_start = _make_valid_msg("RUN_START", seq=1, payload={})
    heartbeat = _make_valid_msg("HEARTBEAT", seq=2, payload={"dropped_count": 0, "queue_depth": 0})
    run_end = _make_valid_msg("RUN_END", seq=3, payload={"exit_status": 0})

    assert sender.enqueue(run_start) is True
    assert sender.enqueue(heartbeat) is True
    sender.flush(timeout=2.0, final_message=run_end)

    deadline = time.monotonic() + 2.0
    while received.qsize() < 3 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert received.qsize() == 3
    delivered = [json.loads(received.get_nowait().decode("utf-8")) for _ in range(3)]
    for msg in delivered:
        assert validate_worker_message(msg) == []
    assert [m["event_type"] for m in delivered] == ["RUN_START", "HEARTBEAT", "RUN_END"]
    assert [m["seq"] for m in delivered] == [1, 2, 3]


def test_queue_overflow_tracks_dropped_and_delivers_run_end(ingest_server):
    server, received = ingest_server
    port = server.server_address[1]

    # Hold auto_start=False while saturating the bounded queue so overflow is 100% deterministic.
    sender = Sender(port=port, maxsize=10, auto_start=False)
    for i in range(1, 16):
        accepted = sender.enqueue(
            _make_valid_msg(
                "HEARTBEAT",
                seq=i,
                payload={"dropped_count": sender.dropped_count, "queue_depth": sender.queue_depth},
            )
        )
        if i <= 10:
            assert accepted is True
        else:
            assert accepted is False

    assert sender.dropped_count == 5
    assert sender.queue_depth == 10

    # Even with all 10 queue slots full, flush(..., final_message=run_end) must deliver RUN_END.
    run_end = _make_valid_msg("RUN_END", seq=16, payload={"exit_status": 0})
    sender.flush(timeout=2.0, final_message=run_end)

    deadline = time.monotonic() + 2.0
    while received.qsize() < 11 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert received.qsize() == 11
    delivered = [json.loads(received.get_nowait().decode("utf-8")) for _ in range(11)]
    for msg in delivered:
        assert validate_worker_message(msg) == []
    assert [m["event_type"] for m in delivered[:-1]] == ["HEARTBEAT"] * 10
    assert delivered[-1]["event_type"] == "RUN_END"
    assert delivered[-1]["seq"] == 16


def test_dead_supervisor_flush_never_hangs_past_timeout():
    # Pick an ephemeral port and immediately close it so no server is listening.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]

    sender = Sender(port=dead_port, connect_timeout=1.0, io_timeout=1.0)
    for i in range(1, 25):
        sender.enqueue(_make_valid_msg("HEARTBEAT", seq=i, payload={"dropped_count": 0, "queue_depth": 0}))

    run_end = _make_valid_msg("RUN_END", seq=25, payload={"exit_status": 1})
    start = time.monotonic()
    sender.flush(timeout=2.0, final_message=run_end)
    elapsed = time.monotonic() - start

    assert elapsed < 2.2
    assert sender.dropped_count >= 1
