"""Tests for TASK M1-06: direct HTTP request fingerprinting, redacted previews, and safe response sampling."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
import requests

from agent_guardian.bootstrap.context import sdk_request_context, tool_context
from agent_guardian.bootstrap.fingerprint import (
    MAX_FINGERPRINT_BODY_BYTES,
    MAX_REQUEST_PREVIEW_CHARS,
    build_request_preview,
    compute_request_fingerprint,
    extract_response_output_sample,
    is_llm_endpoint_path,
    is_text_or_json_content_type,
)
from agent_guardian.bootstrap.hooks import httpx_hook, requests_hook
from agent_guardian.contract import validate_worker_message


class _RecordingWorker:
    """Minimal worker stub capturing emitted envelopes for v1.0 or v1.1 testing."""

    def __init__(self, protocol_version: str = "1.1") -> None:
        self.run_id = "run-m1-06-test"
        self.protocol_version = protocol_version
        self.events: list[dict[str, Any]] = []
        self._seq = 0
        self._step = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def next_step_id(self) -> str:
        self._step += 1
        return f"step-{self._step}"

    def emit(self, envelope: dict[str, Any]) -> None:
        self.events.append(envelope)


class _LocalTestHTTPHandler(http.server.BaseHTTPRequestHandler):
    """Deterministic local HTTP server for sync httpx, async httpx, and requests tests."""

    timeout = 5.0

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _read_request_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(length) if length > 0 else b""

    def _handle_common(self, method: str) -> None:
        req_body = self._read_request_body()
        path_only = self.path.split("?", 1)[0]

        if path_only == "/stream":
            chunks = [b"chunk-1|", b"chunk-2|", b"chunk-3"]
            total_len = sum(len(c) for c in chunks)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(total_len))
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(chunk)
                self.wfile.flush()
            return

        if path_only == "/binary":
            payload = b"\x89PNG\r\n\x1a\nBINARY_BYTES_12345"
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if path_only == "/text":
            text_body = ("hello-plain-text-" + ("x" * 120)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(text_body)))
            self.end_headers()
            self.wfile.write(text_body)
            return

        if path_only == "/secret-json":
            body = json.dumps(
                {
                    "ok": True,
                    "api_key": "RESP_API_KEY_999",
                    "token": "RESP_TOKEN_888",
                    "note": "visible-result",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        body = json.dumps(
            {
                "method": method,
                "path": self.path,
                "echo_len": len(req_body),
                "items": ["ThinkPad X1", "MacBook Air"],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("X-Echo-Test", "preserved")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._handle_common("GET")

    def do_POST(self) -> None:
        self._handle_common("POST")


@pytest.fixture(scope="module")
def local_http_base_url() -> str:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LocalTestHTTPHandler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@pytest.fixture(autouse=True)
def _clean_http_hooks():
    httpx_hook.uninstall_httpx_hook()
    requests_hook.uninstall_requests_hook()
    yield
    httpx_hook.uninstall_httpx_hook()
    requests_hook.uninstall_requests_hook()


# ---------------------------------------------------------------------------
# Pure unit tests for fingerprint.py
# ---------------------------------------------------------------------------


def test_pure_fingerprint_query_diff_and_reordering() -> None:
    fp_p1 = compute_request_fingerprint("GET", "http://127.0.0.1:9200/search?q=laptops&page=1")
    fp_p2 = compute_request_fingerprint("GET", "http://127.0.0.1:9200/search?q=laptops&page=2")
    fp_p1_reordered = compute_request_fingerprint("GET", "http://127.0.0.1:9200/search?page=1&q=laptops")

    assert len(fp_p1) == 64
    assert fp_p1 != fp_p2
    assert fp_p1 == fp_p1_reordered


def test_pure_fingerprint_caps_body_hash_at_1_mib() -> None:
    prefix = b"a" * MAX_FINGERPRINT_BODY_BYTES
    body_one = prefix + b"DIFF_ONE"
    body_two = prefix + b"DIFF_TWO"
    body_diff_before_cap = (b"a" * (MAX_FINGERPRINT_BODY_BYTES - 1)) + b"b" + b"DIFF_ONE"

    fp_one = compute_request_fingerprint("POST", "http://127.0.0.1:9200/upload", body_one)
    fp_two = compute_request_fingerprint("POST", "http://127.0.0.1:9200/upload", body_two)
    fp_before = compute_request_fingerprint("POST", "http://127.0.0.1:9200/upload", body_diff_before_cap)

    assert fp_one == fp_two
    assert fp_one != fp_before


def test_pure_preview_redacts_secrets_and_caps_at_200_chars() -> None:
    url = "http://127.0.0.1:9200/search?q=laptops&api_key=SECRET123&page=1"
    body = json.dumps(
        {
            "password": "MY_SECRET_PASSWORD",
            "nested": {"access_token": "TOK_ABC_999", "prompt_tokens": 42},
            "z_padding": "z" * 400,
        }
    ).encode("utf-8")

    preview = build_request_preview(url, body)
    assert len(preview) <= MAX_REQUEST_PREVIEW_CHARS
    assert "SECRET123" not in preview
    assert "MY_SECRET_PASSWORD" not in preview
    assert "TOK_ABC_999" not in preview
    assert "api_key=[REDACTED]" in preview
    assert '"password":"[REDACTED]"' in preview
    assert '"prompt_tokens":42' in preview


def test_pure_preview_omits_non_json_body() -> None:
    preview = build_request_preview("http://127.0.0.1:9200/upload?page=1", b"plain non-json body")
    assert preview == "page=1"


def test_pure_llm_endpoint_and_content_type_helpers() -> None:
    assert is_llm_endpoint_path("/v1/chat/completions") is True
    assert is_llm_endpoint_path("/v1/completions/") is True
    assert is_llm_endpoint_path("/v1/responses") is True
    assert is_llm_endpoint_path("/v1/embeddings") is True
    assert is_llm_endpoint_path("/search") is False
    assert is_llm_endpoint_path("/api/chat/completions/history") is False

    assert is_text_or_json_content_type("application/json; charset=utf-8") is True
    assert is_text_or_json_content_type("application/problem+json") is True
    assert is_text_or_json_content_type("text/plain") is True
    assert is_text_or_json_content_type("text/html; charset=utf-8") is True
    assert is_text_or_json_content_type("image/png") is False
    assert is_text_or_json_content_type("application/octet-stream") is False
    assert is_text_or_json_content_type("") is False


def test_extract_response_output_sample_never_touches_unread_stream_getters() -> None:
    class _PoisonStreamResponse:
        headers = {"Content-Type": "application/json"}
        is_stream_consumed = False
        _content_consumed = False

        @property
        def content(self) -> bytes:
            raise AssertionError("Hook must never access .content on unread stream")

        @property
        def text(self) -> str:
            raise AssertionError("Hook must never access .text on unread stream")

    assert extract_response_output_sample(_PoisonStreamResponse(), max_chars=200) == ""


def test_extract_response_output_sample_redacts_oversized_truncated_json() -> None:
    class _BigJsonResponse:
        headers = {"Content-Type": "application/json"}
        is_stream_consumed = True
        _content_consumed = True

        def __init__(self) -> None:
            raw = '{"password":"HUGE_JSON_SECRET","items":"' + ("a" * (MAX_FINGERPRINT_BODY_BYTES + 100)) + '"}'
            self._content = raw.encode("utf-8")

    sample = extract_response_output_sample(_BigJsonResponse(), max_chars=120)
    assert "HUGE_JSON_SECRET" not in sample
    assert '"password":"[REDACTED]"' in sample
    assert len(sample) <= 120


def test_extract_response_output_sample_redacts_unclosed_and_numeric_json_secrets() -> None:
    class _MalformedJsonResponse:
        headers = {"Content-Type": "application/json"}
        is_stream_consumed = True
        _content_consumed = True

        def __init__(self) -> None:
            raw = '{"api_key": 987654321, "password": "UNCLOSED_SECRET_' + ("x" * 600)
            self._content = raw.encode("utf-8")

    sample = extract_response_output_sample(_MalformedJsonResponse(), max_chars=120)
    assert "987654321" not in sample
    assert "UNCLOSED_SECRET" not in sample
    assert '"api_key": "[REDACTED]"' in sample
    assert '"password": "[REDACTED]"' in sample


# ---------------------------------------------------------------------------
# End-to-end hook tests across sync httpx, async httpx, and requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("client_kind", ["httpx_sync", "httpx_async", "requests"])
def test_query_diff_and_param_order_across_clients(local_http_base_url: str, client_kind: str) -> None:
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    urls = [
        f"{local_http_base_url}/search?q=laptops&page=1",
        f"{local_http_base_url}/search?page=1&q=laptops",
        f"{local_http_base_url}/search?q=laptops&page=2",
    ]

    if client_kind == "httpx_sync":
        with httpx.Client(timeout=5.0) as client:
            responses = [client.get(u) for u in urls]
            assert all(r.status_code == 200 and r.json()["items"] == ["ThinkPad X1", "MacBook Air"] for r in responses)
    elif client_kind == "httpx_async":
        async def _run() -> None:
            async with httpx.AsyncClient(timeout=5.0) as client:
                responses = [await client.get(u) for u in urls]
                assert all(
                    r.status_code == 200 and r.json()["items"] == ["ThinkPad X1", "MacBook Air"]
                    for r in responses
                )

        asyncio.run(_run())
    else:
        with requests.Session() as sess:
            responses = [sess.get(u, timeout=5.0) for u in urls]
            assert all(r.status_code == 200 and r.json()["items"] == ["ThinkPad X1", "MacBook Air"] for r in responses)

    assert len(worker.events) == 3
    for ev in worker.events:
        assert validate_worker_message(ev) == []

    args_list = [ev["payload"]["arguments"] for ev in worker.events]
    assert args_list[0]["request_fingerprint"] == args_list[1]["request_fingerprint"]
    assert args_list[0]["request_fingerprint"] != args_list[2]["request_fingerprint"]
    assert args_list[0]["request_preview"] == "page=1&q=laptops"
    assert args_list[1]["request_preview"] == "page=1&q=laptops"
    assert args_list[2]["request_preview"] == "page=2&q=laptops"


@pytest.mark.parametrize("client_kind", ["httpx_sync", "httpx_async", "requests"])
def test_secrets_never_appear_in_event_across_clients(local_http_base_url: str, client_kind: str) -> None:
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    url = f"{local_http_base_url}/secret-json?api_key=SECRET123&q=laptops"
    body = {"password": "MY_SECRET_PASSWORD_777", "query": "laptops", "token": "BODY_TOK_456"}
    headers = {
        "Authorization": "Bearer HEADER_BEARER_SECRET",
        "Cookie": "session_id=COOKIE_SECRET_VALUE",
        "X-Api-Key": "HEADER_API_KEY_SECRET",
    }

    if client_kind == "httpx_sync":
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(url, json=body, headers=headers)
            assert resp.status_code == 200
            assert resp.json()["api_key"] == "RESP_API_KEY_999"  # Agent response is unchanged!
    elif client_kind == "httpx_async":
        async def _run() -> None:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(url, json=body, headers=headers)
                assert resp.status_code == 200
                assert resp.json()["api_key"] == "RESP_API_KEY_999"

        asyncio.run(_run())
    else:
        with requests.Session() as sess:
            resp = sess.post(url, json=body, headers=headers, timeout=5.0)
            assert resp.status_code == 200
            assert resp.json()["api_key"] == "RESP_API_KEY_999"

    assert len(worker.events) == 1
    ev = worker.events[0]
    assert validate_worker_message(ev) == []

    serialized = json.dumps(ev)
    for forbidden in (
        "SECRET123",
        "MY_SECRET_PASSWORD_777",
        "BODY_TOK_456",
        "HEADER_BEARER_SECRET",
        "COOKIE_SECRET_VALUE",
        "HEADER_API_KEY_SECRET",
        "RESP_API_KEY_999",
        "RESP_TOKEN_888",
    ):
        assert forbidden not in serialized

    preview = ev["payload"]["arguments"]["request_preview"]
    assert "api_key=[REDACTED]" in preview
    assert '"password":"[REDACTED]"' in preview
    assert "visible-result" in ev["payload"]["output_sample"]


@pytest.mark.parametrize("client_kind", ["httpx_sync", "httpx_async", "requests"])
def test_streaming_response_not_consumed_by_hook(local_http_base_url: str, client_kind: str) -> None:
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    url = f"{local_http_base_url}/stream?topic=news"

    if client_kind == "httpx_sync":
        with httpx.Client(timeout=5.0) as client:
            with client.stream("GET", url) as resp:
                assert resp.is_stream_consumed is False
                collected = b"".join(resp.iter_bytes())
        assert collected == b"chunk-1|chunk-2|chunk-3"
    elif client_kind == "httpx_async":
        async def _run() -> bytes:
            chunks: list[bytes] = []
            async with httpx.AsyncClient(timeout=5.0) as client:
                async with client.stream("GET", url) as resp:
                    assert resp.is_stream_consumed is False
                    async for chunk in resp.aiter_bytes():
                        chunks.append(chunk)
            return b"".join(chunks)

        assert asyncio.run(_run()) == b"chunk-1|chunk-2|chunk-3"
    else:
        with requests.Session() as sess:
            with sess.get(url, stream=True, timeout=5.0) as resp:
                assert resp._content_consumed is False
                collected = b"".join(resp.iter_content(chunk_size=4))
        assert collected == b"chunk-1|chunk-2|chunk-3"

    assert len(worker.events) == 1
    ev = worker.events[0]
    assert validate_worker_message(ev) == []
    assert ev["payload"]["output_sample"] == ""
    assert "request_fingerprint" in ev["payload"]["arguments"]
    assert ev["payload"]["arguments"]["request_preview"] == "topic=news"


@pytest.mark.parametrize("client_kind", ["httpx_sync", "httpx_async", "requests"])
@pytest.mark.parametrize(
    "endpoint",
    ["/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/embeddings"],
)
def test_ai_model_endpoints_do_not_get_fingerprint_preview_or_sample(
    local_http_base_url: str,
    client_kind: str,
    endpoint: str,
) -> None:
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    url = f"{local_http_base_url}{endpoint}?api-version=2025"
    payload = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}

    if client_kind == "httpx_sync":
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(url, json=payload)
            assert resp.status_code == 200
    elif client_kind == "httpx_async":
        async def _run() -> None:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(url, json=payload)
                assert resp.status_code == 200

        asyncio.run(_run())
    else:
        with requests.Session() as sess:
            resp = sess.post(url, json=payload, timeout=5.0)
            assert resp.status_code == 200

    assert len(worker.events) == 1
    ev = worker.events[0]
    assert validate_worker_message(ev) == []
    args = ev["payload"]["arguments"]
    assert set(args.keys()) == {"method", "host", "path"}
    assert "request_fingerprint" not in args
    assert "request_preview" not in args
    assert ev["payload"]["output_sample"] == ""


@pytest.mark.parametrize("client_kind", ["httpx_sync", "httpx_async", "requests"])
def test_non_canonical_http_calls_do_not_get_fingerprint_or_sample(
    local_http_base_url: str,
    client_kind: str,
) -> None:
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    url = f"{local_http_base_url}/search?q=nested&page=1"

    with tool_context("corr-tool-1", "step-tool-1", tool_name="web_search", operation_class="READ_ONLY"):
        if client_kind == "httpx_sync":
            with httpx.Client(timeout=5.0) as client:
                assert client.get(url).status_code == 200
        elif client_kind == "httpx_async":
            async def _run_tool() -> None:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    assert (await client.get(url)).status_code == 200

            asyncio.run(_run_tool())
        else:
            with requests.Session() as sess:
                assert sess.get(url, timeout=5.0).status_code == 200

    with sdk_request_context("corr-sdk-1", "step-sdk-1"):
        if client_kind == "httpx_sync":
            with httpx.Client(timeout=5.0) as client:
                assert client.get(url).status_code == 200
        elif client_kind == "httpx_async":
            async def _run_sdk() -> None:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    assert (await client.get(url)).status_code == 200

            asyncio.run(_run_sdk())
        else:
            with requests.Session() as sess:
                assert sess.get(url, timeout=5.0).status_code == 200

    assert len(worker.events) == 2
    for ev in worker.events:
        assert validate_worker_message(ev) == []
        assert ev["payload"]["canonical_owner"] is False
        assert set(ev["payload"]["arguments"].keys()) == {"method", "host", "path"}
        assert ev["payload"]["output_sample"] == ""


@pytest.mark.parametrize("client_kind", ["httpx_sync", "httpx_async", "requests"])
def test_v1_0_messages_are_byte_identical_to_before(local_http_base_url: str, client_kind: str) -> None:
    worker = _RecordingWorker(protocol_version="1.0")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    url = f"{local_http_base_url}/search?q=laptops&page=1"
    if client_kind == "httpx_sync":
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url)
            assert resp.status_code == 200
    elif client_kind == "httpx_async":
        async def _run() -> None:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url)
                assert resp.status_code == 200

        asyncio.run(_run())
    else:
        with requests.Session() as sess:
            resp = sess.get(url, timeout=5.0)
            assert resp.status_code == 200

    assert len(worker.events) == 1
    ev = worker.events[0]
    assert validate_worker_message(ev) == []

    host_port = local_http_base_url.removeprefix("http://")
    expected_payload = {
        "tool_name": None,
        "provider": "local",
        "arguments": {
            "method": "GET",
            "host": host_port,
            "path": "/search",
        },
        "output_sample": "",
        "status": "SUCCESS",
        "duration_ms": ev["payload"]["duration_ms"],
        "is_transport_detail": False,
    }
    actual_bytes = json.dumps(ev["payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_bytes = json.dumps(expected_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert actual_bytes == expected_bytes


@pytest.mark.parametrize("client_kind", ["httpx_sync", "httpx_async", "requests"])
def test_response_unchanged_and_output_sample_content_type_and_limit(
    local_http_base_url: str,
    client_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARDIAN_MAX_OUTPUT_CHARS", "32")
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    text_url = f"{local_http_base_url}/text"
    bin_url = f"{local_http_base_url}/binary"
    expected_text = "hello-plain-text-" + ("x" * 120)
    expected_bin = b"\x89PNG\r\n\x1a\nBINARY_BYTES_12345"

    if client_kind == "httpx_sync":
        with httpx.Client(timeout=5.0) as client:
            r_text = client.get(text_url)
            r_bin = client.get(bin_url)
            assert r_text.text == expected_text
            assert r_bin.content == expected_bin
    elif client_kind == "httpx_async":
        async def _run() -> None:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r_text = await client.get(text_url)
                r_bin = await client.get(bin_url)
                assert r_text.text == expected_text
                assert r_bin.content == expected_bin

        asyncio.run(_run())
    else:
        with requests.Session() as sess:
            r_text = sess.get(text_url, timeout=5.0)
            r_bin = sess.get(bin_url, timeout=5.0)
            assert r_text.text == expected_text
            assert r_bin.content == expected_bin

    assert len(worker.events) == 2
    ev_text, ev_bin = worker.events
    assert ev_text["payload"]["output_sample"] == expected_text[:32]
    assert len(ev_text["payload"]["output_sample"]) == 32
    assert ev_bin["payload"]["output_sample"] == ""


def test_explicit_max_output_chars_argument_is_honored(local_http_base_url: str) -> None:
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker, max_output_chars=20)
    requests_hook.install_requests_hook(worker, max_output_chars=20)

    text_url = f"{local_http_base_url}/text"
    expected_text = "hello-plain-text-" + ("x" * 120)

    with httpx.Client(timeout=5.0) as client:
        assert client.get(text_url).text == expected_text
    with requests.Session() as sess:
        assert sess.get(text_url, timeout=5.0).text == expected_text

    assert len(worker.events) == 2
    for ev in worker.events:
        assert ev["payload"]["output_sample"] == expected_text[:20]


def test_fingerprinting_error_falls_back_to_base_event(
    local_http_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _RecordingWorker(protocol_version="1.1")
    httpx_hook.install_httpx_hook(worker)
    requests_hook.install_requests_hook(worker)

    def _boom(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("simulated fingerprint error")

    monkeypatch.setattr(httpx_hook, "compute_request_fingerprint", _boom)
    monkeypatch.setattr(requests_hook, "compute_request_fingerprint", _boom)

    url = f"{local_http_base_url}/search?q=fallback&page=1"
    with httpx.Client(timeout=5.0) as client:
        assert client.get(url).status_code == 200
    with requests.Session() as sess:
        assert sess.get(url, timeout=5.0).status_code == 200

    assert len(worker.events) == 2
    for ev in worker.events:
        assert validate_worker_message(ev) == []
        assert set(ev["payload"]["arguments"].keys()) == {"method", "host", "path"}
        assert ev["payload"]["output_sample"] == ""


def test_v1_1_http_web_example_file_valid_and_matches_fingerprint() -> None:
    example_path = (
        Path(__file__).resolve().parents[2]
        / "contract"
        / "examples"
        / "v1_1"
        / "llm_call_http_web.json"
    )
    msg = json.loads(example_path.read_text(encoding="utf-8"))
    assert validate_worker_message(msg) == []

    args = msg["payload"]["arguments"]
    expected_fp = compute_request_fingerprint(
        args["method"],
        f"http://{args['host']}{args['path']}?page=1&q=laptops",
        None,
    )
    assert args["request_fingerprint"] == expected_fp
    assert args["request_preview"] == "page=1&q=laptops"
    assert len(args["request_preview"]) <= MAX_REQUEST_PREVIEW_CHARS
    assert msg["payload"]["output_sample"] != ""
