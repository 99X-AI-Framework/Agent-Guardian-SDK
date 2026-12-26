"""Stage 6 unit tests: HTTPX v1.1 enrichment, outbound in-flight request tracking, and v1.0 invariance.

SRS references: REQ-2.1, REQ-2.5, REQ-2.6, REQ-3.4, REQ-4.2, REQ-7.1, REQ-8.5, SRS 3.2.2.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from typing import Any

import httpx
import pytest

from agent_guardian.bootstrap.hooks.httpx_hook import (
    get_inflight_requests,
    get_inflight_stats,
    install_httpx_hook,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.worker import Worker
from agent_guardian.contract import validate_worker_message
from agent_guardian.supervisor.tcp_server import IngestServer


class _StubHttpxWorker:
    """Minimal worker stub supporting explicit protocol_version ('1.0' or '1.1')."""

    def __init__(self, *, protocol_version: str = "1.1", run_id: str = "run-stage6-test") -> None:
        self.protocol_version = protocol_version
        self.run_id = run_id
        self.messages: list[dict[str, Any]] = []
        self._seq = 0
        self._step = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def next_step_id(self) -> str:
        self._step += 1
        return f"step-{self._step}"

    def emit(self, message: dict[str, Any]) -> None:
        self.messages.append(message)


def _drain_until_run_end(received: queue.Queue[bytes], timeout: float = 2.0) -> list[dict[str, Any]]:
    """Drain framed messages from IngestServer queue until RUN_END arrives (bounded)."""
    delivered: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        while not received.empty():
            delivered.append(json.loads(received.get_nowait().decode("utf-8")))
        if any(m.get("event_type") == "RUN_END" for m in delivered):
            break
        time.sleep(0.01)
    return delivered


@pytest.fixture(autouse=True)
def _clean_httpx():
    uninstall_httpx_hook()
    yield
    uninstall_httpx_hook()


def test_httpx_v1_1_429_retry_after_idempotency_key_and_no_secret_leak():
    worker = _StubHttpxWorker(protocol_version="1.1")
    install_httpx_hook(worker)

    secret_idem_key = "idem-httpx-secret-value-42"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                429,
                headers={"Retry-After": "17"},
                json={"error": "rate_limited"},
                request=request,
            )
        return httpx.Response(200, json={"ok": True}, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        resp_429 = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": "Bearer sk-top-secret-key",
                "Idempotency-Key": secret_idem_key,
            },
            json={"model": "gpt-4o-mini"},
        )
        assert resp_429.status_code == 429

        resp_200 = client.get("https://openrouter.ai/api/v1/models")
        assert resp_200.status_code == 200

    assert len(worker.messages) == 2
    msg_429, msg_200 = worker.messages
    assert validate_worker_message(msg_429) == []
    assert validate_worker_message(msg_200) == []

    p429 = msg_429["payload"]
    assert msg_429["protocol_version"] == "1.1"
    assert p429["provider"] == "openai"
    assert p429["transport"] == "httpx"
    assert p429["http_status"] == 429
    assert p429["status"] == "ERROR"
    assert p429["error_class"] is None
    assert p429["retry_after"] == "17"
    assert p429["idempotency_key_present"] is True

    p200 = msg_200["payload"]
    assert p200["provider"] == "openrouter"
    assert p200["transport"] == "httpx"
    assert p200["http_status"] == 200
    assert p200["status"] == "SUCCESS"
    assert p200["error_class"] is None
    assert p200["retry_after"] is None
    assert p200["idempotency_key_present"] is False

    serialized = json.dumps(worker.messages)
    assert secret_idem_key not in serialized
    assert "sk-top-secret-key" not in serialized


def test_httpx_v1_1_async_429_retry_after_and_x_idempotency_key():
    worker = _StubHttpxWorker(protocol_version="1.1")
    install_httpx_hook(worker)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "3"}, json={"error": "slow_down"}, request=request)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"X-Idempotency-Key": "secret-x-idem"},
                json={},
            )
            assert resp.status_code == 429

    asyncio.run(_run())

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    payload = msg["payload"]
    assert payload["transport"] == "httpx"
    assert payload["http_status"] == 429
    assert payload["status"] == "ERROR"
    assert payload["retry_after"] == "3"
    assert payload["idempotency_key_present"] is True
    assert "secret-x-idem" not in json.dumps(msg)


@pytest.mark.parametrize(
    ("exc_factory", "expected_class"),
    [
        (lambda: httpx.ReadTimeout("read timed out"), "TIMEOUT"),
        (lambda: httpx.ConnectTimeout("connect timed out"), "TIMEOUT"),
        (lambda: httpx.PoolTimeout("pool timed out"), "TIMEOUT"),
        (lambda: httpx.ConnectError("connection refused"), "CONNECT"),
        (lambda: httpx.RemoteProtocolError("peer closed prematurely"), "TRANSPORT"),
        (lambda: httpx.ReadError("socket read error"), "TRANSPORT"),
    ],
)
def test_httpx_v1_1_exception_classification_sync_and_async_reraises_unchanged(
    exc_factory,
    expected_class: str,
):
    worker = _StubHttpxWorker(protocol_version="1.1")
    install_httpx_hook(worker)

    # 1. Sync Client
    sync_exc = exc_factory()

    def sync_handler(_req: httpx.Request) -> httpx.Response:
        raise sync_exc

    with httpx.Client(transport=httpx.MockTransport(sync_handler)) as client:
        with pytest.raises(type(sync_exc)) as sync_info:
            client.get("http://127.0.0.1:9100/v1/models")
        assert sync_info.value is sync_exc

    # 2. AsyncClient
    async_exc = exc_factory()

    async def async_handler(_req: httpx.Request) -> httpx.Response:
        raise async_exc

    async def _run_async() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(async_handler)) as client:
            with pytest.raises(type(async_exc)) as async_info:
                await client.get("http://127.0.0.1:9100/v1/models")
            assert async_info.value is async_exc

    asyncio.run(_run_async())

    assert get_inflight_requests() == []
    assert len(worker.messages) == 2
    for msg in worker.messages:
        assert validate_worker_message(msg) == []
        assert msg["payload"]["transport"] == "httpx"
        assert msg["payload"]["status"] == "ERROR"
        assert msg["payload"]["http_status"] is None
        assert msg["payload"]["error_class"] == expected_class
        assert msg["payload"]["retry_after"] is None


def test_heartbeat_v1_1_exposes_inflight_request_during_slow_mock_transport():
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()

    entered_transport = threading.Event()
    release_transport = threading.Event()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        entered_transport.set()
        assert release_transport.wait(timeout=3.0), "slow transport timed out waiting for test release"
        return httpx.Response(200, json={"done": True}, request=request)

    try:
        port = server.server_address[1]
        worker = Worker(
            port=port,
            run_id="run-stage6-inflight",
            protocol_version="1.1",
            heartbeat_interval=60.0,
        )
        worker.start()
        install_httpx_hook(worker)

        request_errors: list[BaseException] = []

        def _client_call() -> None:
            try:
                with httpx.Client(transport=httpx.MockTransport(slow_handler)) as client:
                    resp = client.post("https://api.openai.com/v1/chat/completions", json={"stream": False})
                    assert resp.status_code == 200
            except BaseException as exc:  # pragma: no cover
                request_errors.append(exc)

        req_thread = threading.Thread(target=_client_call, daemon=True)
        req_thread.start()

        assert entered_transport.wait(timeout=2.0)
        # Age the in-flight request briefly so oldest_inflight_ms is strictly positive.
        time.sleep(0.06)

        inflight_snapshot = get_inflight_requests()
        assert len(inflight_snapshot) == 1
        inflight_corr_id = inflight_snapshot[0].correlation_id
        assert inflight_snapshot[0].method == "POST"
        assert inflight_snapshot[0].host == "api.openai.com"
        count, age_ms = get_inflight_stats()
        assert count == 1 and age_ms is not None and age_ms >= 40

        hb_during = worker.emit_heartbeat()
        assert hb_during is not None
        assert validate_worker_message(hb_during) == []
        assert hb_during["payload"]["inflight_requests"] == 1
        assert isinstance(hb_during["payload"]["oldest_inflight_ms"], int)
        assert hb_during["payload"]["oldest_inflight_ms"] >= 40

        # Release the slow request and verify cleanup + matching correlation_id on the single LLM_CALL.
        release_transport.set()
        req_thread.join(timeout=2.0)
        assert not req_thread.is_alive()
        assert request_errors == []
        assert get_inflight_requests() == []

        hb_after = worker.emit_heartbeat()
        assert hb_after is not None
        assert validate_worker_message(hb_after) == []
        assert hb_after["payload"]["inflight_requests"] == 0
        assert hb_after["payload"]["oldest_inflight_ms"] is None

        worker.shutdown(exit_status=0)
        delivered = _drain_until_run_end(received)

        for msg in delivered:
            assert validate_worker_message(msg) == []

        # REQ-3.4: outbound tracking must NOT emit an extra stored LLM_CALL event (exactly 1 LLM_CALL).
        llm_calls = [m for m in delivered if m["event_type"] == "LLM_CALL"]
        assert len(llm_calls) == 1
        assert llm_calls[0]["correlation_id"] == inflight_corr_id
        assert llm_calls[0]["payload"]["transport"] == "httpx"
        assert llm_calls[0]["payload"]["http_status"] == 200
    finally:
        release_transport.set()
        server.stop()


def test_async_inflight_tracking_tracks_multiple_concurrent_requests_without_blocking():
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        worker = Worker(
            port=port,
            run_id="run-stage6-async-inflight",
            protocol_version="1.1",
            heartbeat_interval=60.0,
        )
        install_httpx_hook(worker)

        async def _scenario() -> None:
            both_entered = asyncio.Event()
            release = asyncio.Event()
            entered_count = 0

            async def async_slow_handler(request: httpx.Request) -> httpx.Response:
                nonlocal entered_count
                entered_count += 1
                if entered_count == 2:
                    both_entered.set()
                await release.wait()
                return httpx.Response(200, json={"ok": True}, request=request)

            async with httpx.AsyncClient(transport=httpx.MockTransport(async_slow_handler)) as client:
                t1 = asyncio.create_task(client.get("https://api.openai.com/v1/models"))
                t2 = asyncio.create_task(client.get("https://openrouter.ai/api/v1/models"))
                await asyncio.wait_for(both_entered.wait(), timeout=2.0)
                await asyncio.sleep(0.03)

                hb = worker.emit_heartbeat()
                assert hb is not None
                assert validate_worker_message(hb) == []
                assert hb["payload"]["inflight_requests"] == 2
                assert hb["payload"]["oldest_inflight_ms"] is not None
                assert hb["payload"]["oldest_inflight_ms"] >= 20

                release.set()
                r1, r2 = await asyncio.gather(t1, t2)
                assert r1.status_code == 200 and r2.status_code == 200

            hb_clear = worker.emit_heartbeat()
            assert hb_clear is not None
            assert hb_clear["payload"]["inflight_requests"] == 0
            assert hb_clear["payload"]["oldest_inflight_ms"] is None

        asyncio.run(_scenario())
        worker.shutdown(exit_status=0)
    finally:
        server.stop()


def test_protocol_v1_0_llm_call_and_heartbeat_outputs_remain_identical():
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        worker_v10 = Worker(
            port=port,
            run_id="run-stage6-v10-strict",
            protocol_version="1.0",
            heartbeat_interval=60.0,
        )
        install_httpx_hook(worker_v10)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, headers={"Retry-After": "9"}, json={}, request=request)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Idempotency-Key": "idem-v10"},
                json={},
            )
            assert resp.status_code == 429

        hb_v10 = worker_v10.emit_heartbeat()
        assert hb_v10 is not None
        assert hb_v10["protocol_version"] == "1.0"
        assert set(hb_v10["payload"].keys()) == {"dropped_count", "queue_depth"}
        assert validate_worker_message(hb_v10) == []

        worker_v10.shutdown(exit_status=0)
        delivered = _drain_until_run_end(received)

        llm_msgs = [m for m in delivered if m["event_type"] == "LLM_CALL"]
        assert len(llm_msgs) == 1
        msg = llm_msgs[0]
        assert msg["protocol_version"] == "1.0"
        assert validate_worker_message(msg) == []
        assert msg["payload"] == {
            "tool_name": None,
            "provider": "openai",
            "arguments": {
                "method": "POST",
                "host": "api.openai.com",
                "path": "/v1/chat/completions",
            },
            "output_sample": "",
            "status": "ERROR",
            "duration_ms": msg["payload"]["duration_ms"],
            "is_transport_detail": False,
        }
    finally:
        server.stop()
