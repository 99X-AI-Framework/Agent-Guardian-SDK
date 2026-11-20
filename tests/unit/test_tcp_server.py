"""Socket-level tests for the framing-only ingest server."""

import queue
import socket
import struct
import time

import pytest

from agent_guardian.supervisor.tcp_server import IngestServer, MAX_MESSAGE_BYTES, encode, read_message


@pytest.fixture()
def server():
    messages: queue.Queue[bytes] = queue.Queue(maxsize=10_000)
    instance = IngestServer(0, messages)
    instance.start()
    try:
        yield instance, messages
    finally:
        instance.stop()


def _wait_for(predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def test_encode_and_read_round_trip():
    import io
    assert read_message(io.BytesIO(encode({"answer": 42}))) == b'{"answer":42}'
    assert read_message(io.BytesIO()) is None


def test_valid_and_malformed_payload_are_queued(server):
    instance, messages = server
    with socket.create_connection(("127.0.0.1", instance.server_address[1])) as client:
        client.sendall(encode({"valid": True}) + encode({"not": "validated here"}))
    _wait_for(lambda: instance.stats()["queued"] == 2)
    assert messages.get_nowait() == b'{"valid":true}'
    assert messages.get_nowait() == b'{"not":"validated here"}'
    assert instance.stats()["received"] == 2


def test_oversized_connection_closes_and_server_stays_live(server):
    instance, messages = server
    port = instance.server_address[1]
    with socket.create_connection(("127.0.0.1", port)) as bad_client:
        bad_client.sendall(struct.pack(">I", MAX_MESSAGE_BYTES + 1))
        bad_client.settimeout(1)
        assert bad_client.recv(1) == b""
    _wait_for(lambda: instance.stats()["rejected_oversize"] == 1)
    with socket.create_connection(("127.0.0.1", port)) as good_client:
        good_client.sendall(encode({"after": "bad-frame"}))
    _wait_for(lambda: instance.stats()["queued"] == 1)
    assert messages.get_nowait() == b'{"after":"bad-frame"}'


def test_invalid_lengths_raise_value_error():
    import io
    with pytest.raises(ValueError):
        read_message(io.BytesIO(b"\x00\x00\x00\x00"))
    with pytest.raises(ValueError):
        read_message(io.BytesIO(b"\x00\x00"))
