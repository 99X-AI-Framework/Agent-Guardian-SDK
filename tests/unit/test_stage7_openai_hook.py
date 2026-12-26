"""Stage 7 unit and integration tests: OpenAI SDK hook, canonical ownership, and deduplication matrix.

SRS references: REQ-2.1, REQ-2.2, REQ-2.3, REQ-2.4, REQ-2.5, REQ-2.6, REQ-3.4, REQ-4.1, REQ-4.2, SRS 4.3.
"""

from __future__ import annotations

import asyncio
import builtins
import io
import json
import sys
import threading
import time
from typing import Any

import httpx
from openai import AsyncOpenAI, OpenAI, RateLimitError
import pytest
import requests
from requests.adapters import HTTPAdapter

from agent_guardian.bootstrap.context import (
    OWNER_HTTP,
    OWNER_SDK,
    OWNER_TOOL,
    get_current_owner,
    in_sdk_context,
    in_tool_context,
    is_canonical_owner,
    sdk_request_context,
    tool_context,
)
from agent_guardian.bootstrap.hook_report import (
    HOOK_STATE_ACTIVE,
    HOOK_STATE_SKIPPED,
    HOOK_STATE_UNSUPPORTED,
)
from agent_guardian.bootstrap.hooks.httpx_hook import (
    install_httpx_hook,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    install_langchain_hook,
    uninstall_langchain_hook,
)
from agent_guardian.bootstrap.hooks.openai_hook import (
    SUPPORTED_OPENAI_RANGE,
    install_openai_hook,
    install_openai_hook_bool,
    is_supported_openai_version,
    uninstall_openai_hook,
)
from agent_guardian.bootstrap.hooks.requests_hook import (
    install_requests_hook,
    uninstall_requests_hook,
)
from agent_guardian.contract import validate_worker_message
from demo.fake_llm_server.server import create_server as create_llm_server


class _StubStage7Worker:
    """Minimal worker stub for testing SDK, HTTP, and tool hooks together."""

    def __init__(self, *, protocol_version: str = "1.1", run_id: str = "run-stage7-test") -> None:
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


class _CannedRequestsAdapter(HTTPAdapter):
    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        resp = requests.Response()
        resp.status_code = 200
        resp.url = request.url or ""
        resp.request = request
        resp.raw = io.BytesIO(b'{"ok":true}')
        resp._content = b'{"ok":true}'
        return resp


@pytest.fixture(autouse=True)
def _clean_all_hooks():
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()
    uninstall_langchain_hook()
    yield
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()
    uninstall_langchain_hook()


@pytest.fixture()
def fake_openai_server():
    server = create_llm_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.03)
    try:
        port = server.server_address[1]
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_openai_sync_completion_emits_one_canonical_and_one_transport_detail(fake_openai_server: str):
    worker = _StubStage7Worker(protocol_version="1.1")
    install_httpx_hook(worker)
    # 3 consecutive installs -> idempotent (must emit only 1 SDK event)
    s1 = install_openai_hook(worker, max_output_chars=18)
    s2 = install_openai_hook(worker, max_output_chars=18)
    s3 = install_openai_hook(worker, max_output_chars=18)
    assert s1.state == HOOK_STATE_ACTIVE and s2.state == HOOK_STATE_ACTIVE and s3.state == HOOK_STATE_ACTIVE
    assert install_openai_hook_bool(worker, max_output_chars=18) is True

    secret_api_key = "sk-stage7-secret-key-0123456789abcdef"
    secret_idem_key = "idem-openai-secret-987"
    long_prompt = "CONFIDENTIAL_BODY_MARKER " * 30

    client = OpenAI(api_key=secret_api_key, base_url=fake_openai_server, max_retries=0)
    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful planner."},
                {"role": "user", "content": long_prompt},
            ],
            temperature=0.25,
            max_tokens=128,
            extra_headers={"Idempotency-Key": secret_idem_key},
        )
    finally:
        client.close()

    assert completion.choices[0].message.content == "I will search for the answer."

    assert len(worker.messages) == 2
    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    canonical_events = [m for m in worker.messages if m["payload"].get("canonical_owner") is True]
    transport_events = [m for m in worker.messages if m["payload"]["is_transport_detail"] is True]
    assert len(canonical_events) == 1
    assert len(transport_events) == 1

    sdk_msg = canonical_events[0]
    http_msg = transport_events[0]

    # Same step_id, HTTP transport detail linked directly to SDK correlation_id
    assert sdk_msg["step_id"] == "step-1"
    assert http_msg["step_id"] == "step-1"
    assert sdk_msg["parent_correlation_id"] is None
    assert http_msg["parent_correlation_id"] == sdk_msg["correlation_id"]

    sdk_payload = sdk_msg["payload"]
    assert sdk_payload["provider"] == "sdk:openai"
    assert sdk_payload["transport"] == "sdk"
    assert sdk_payload["model"] == "gpt-4o-mini"
    assert sdk_payload["canonical_owner"] is True
    assert sdk_payload["is_transport_detail"] is False
    assert sdk_payload["status"] == "SUCCESS"
    assert sdk_payload["http_status"] == 200
    assert sdk_payload["error_class"] is None
    assert sdk_payload["idempotency_key_present"] is True
    assert sdk_payload["token_usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 8,
        "total_tokens": 18,
    }
    # Truncated to Stage 1B max_output_chars=18
    assert sdk_payload["output_sample"] == "I will search for "
    assert len(sdk_payload["output_sample"]) == 18

    # Prompt privacy: hash + bounded preview only, never raw messages list or full prompt text
    sdk_args = sdk_payload["arguments"]
    assert "messages" not in sdk_args
    assert sdk_args["endpoint"] == "chat.completions.create"
    assert sdk_args["messages_count"] == 2
    assert sdk_args["temperature"] == 0.25
    assert sdk_args["max_tokens"] == 128
    assert len(sdk_args["prompt_hash"]) == 64
    assert len(sdk_args["prompt_preview"]) <= 120

    http_payload = http_msg["payload"]
    assert http_payload["transport"] == "httpx"
    assert http_payload["canonical_owner"] is False
    assert http_payload["is_transport_detail"] is True
    assert http_payload["http_status"] == 200

    serialized = json.dumps(worker.messages)
    assert secret_api_key not in serialized
    assert secret_idem_key not in serialized
    assert long_prompt not in serialized


def test_openai_async_completion_emits_one_canonical_and_one_transport_detail_without_blocking(
    fake_openai_server: str,
):
    worker = _StubStage7Worker(protocol_version="1.1")
    install_httpx_hook(worker)
    install_openai_hook(worker)

    ticks = 0

    async def _run() -> None:
        nonlocal ticks
        stop = asyncio.Event()

        async def _ticker() -> None:
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0.005)

        ticker_task = asyncio.create_task(_ticker())
        try:
            async with AsyncOpenAI(
                api_key="sk-stage7-async-secret-key",
                base_url=fake_openai_server,
                max_retries=0,
            ) as client:
                completion = await client.chat.completions.create(
                    model="openai/gpt-4o-mini",
                    messages=[{"role": "user", "content": "Async hello"}],
                )
                assert completion.choices[0].message.content == "I will search for the answer."
        finally:
            stop.set()
            await ticker_task

    asyncio.run(_run())
    assert ticks >= 1

    assert len(worker.messages) == 2
    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    canonical = [m for m in worker.messages if m["payload"].get("canonical_owner") is True]
    transport = [m for m in worker.messages if m["payload"]["is_transport_detail"] is True]
    assert len(canonical) == 1
    assert len(transport) == 1
    assert canonical[0]["payload"]["provider"] == "sdk:openai"
    assert canonical[0]["payload"]["model"] == "openai/gpt-4o-mini"
    assert transport[0]["parent_correlation_id"] == canonical[0]["correlation_id"]
    assert transport[0]["payload"]["canonical_owner"] is False


def test_openai_rate_limit_error_fake_fault_429_records_canonical_429_error(
    fake_openai_server: str,
    monkeypatch,
):
    monkeypatch.setenv("FAKE_FAULT", "429")
    worker = _StubStage7Worker(protocol_version="1.1")
    install_httpx_hook(worker)
    install_openai_hook(worker)

    client = OpenAI(api_key="sk-stage7-429-key", base_url=fake_openai_server, max_retries=0)
    try:
        with pytest.raises(RateLimitError) as exc_info:
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Trigger 429"}],
            )
        assert exc_info.value.status_code == 429
    finally:
        client.close()

    assert len(worker.messages) == 2
    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    canonical = [m for m in worker.messages if m["payload"].get("canonical_owner") is True]
    transport = [m for m in worker.messages if m["payload"]["is_transport_detail"] is True]
    assert len(canonical) == 1
    assert len(transport) == 1

    sdk_err = canonical[0]["payload"]
    assert sdk_err["provider"] == "sdk:openai"
    assert sdk_err["transport"] == "sdk"
    assert sdk_err["status"] == "ERROR"
    assert sdk_err["http_status"] == 429
    assert sdk_err["error_class"] == "RateLimitError"
    assert sdk_err["retry_after"] == "1"
    assert sdk_err["model"] == "gpt-4o-mini"

    http_err = transport[0]["payload"]
    assert http_err["transport"] == "httpx"
    assert http_err["canonical_owner"] is False
    assert http_err["is_transport_detail"] is True
    assert http_err["http_status"] == 429
    assert transport[0]["parent_correlation_id"] == canonical[0]["correlation_id"]


def test_openai_inside_langchain_tool_nests_sdk_under_tool_and_http_under_sdk(fake_openai_server: str):
    from langchain_core.tools import tool

    worker = _StubStage7Worker(protocol_version="1.1")
    install_langchain_hook(worker)
    install_openai_hook(worker)
    install_httpx_hook(worker)

    @tool
    def summarize_with_llm(topic: str) -> str:
        """Call OpenAI chat completions inside a LangChain tool."""
        with OpenAI(api_key="sk-tool-nested", base_url=fake_openai_server, max_retries=0) as client:
            res = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": f"Summarize {topic}"}],
            )
            return res.choices[0].message.content or ""

    result = summarize_with_llm.invoke({"topic": "supervision"})
    assert result == "I will search for the answer."

    # Under protocol v1.1: TOOL_START + nested HTTPX LLM_CALL + canonical SDK LLM_CALL + TOOL_EXECUTION
    assert len(worker.messages) == 4
    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    tool_start_msg = next(m for m in worker.messages if m["event_type"] == "TOOL_START")
    tool_msg = next(m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION")
    assert tool_start_msg["correlation_id"] == tool_msg["correlation_id"]
    sdk_msg = next(
        m for m in worker.messages if m["event_type"] == "LLM_CALL" and m["payload"].get("transport") == "sdk"
    )
    http_msg = next(
        m for m in worker.messages if m["event_type"] == "LLM_CALL" and m["payload"].get("transport") == "httpx"
    )

    # All 3 belong to logical step-1 with unbroken tree: tool -> sdk -> httpx
    assert tool_msg["step_id"] == "step-1"
    assert sdk_msg["step_id"] == "step-1"
    assert http_msg["step_id"] == "step-1"

    assert tool_msg["parent_correlation_id"] is None
    assert sdk_msg["parent_correlation_id"] == tool_msg["correlation_id"]
    assert http_msg["parent_correlation_id"] == sdk_msg["correlation_id"]

    assert tool_msg["payload"]["is_transport_detail"] is False
    assert sdk_msg["payload"]["canonical_owner"] is True
    assert sdk_msg["payload"]["is_transport_detail"] is False
    assert http_msg["payload"]["canonical_owner"] is False
    assert http_msg["payload"]["is_transport_detail"] is True


def test_ownership_and_deduplication_matrix_across_sdk_httpx_requests_and_tools(fake_openai_server: str):
    from langchain_core.tools import tool

    # Part A: ContextVar helper invariants (REQ-2.2, REQ-2.4)
    assert is_canonical_owner() is True
    assert is_canonical_owner(OWNER_HTTP) is True
    assert is_canonical_owner(OWNER_SDK) is True
    assert is_canonical_owner(OWNER_TOOL) is True
    assert get_current_owner() is None

    with tool_context("11111111-1111-4111-8111-111111111111", "step-1"):
        assert in_tool_context() is True
        assert in_sdk_context() is False
        assert get_current_owner() == OWNER_TOOL
        assert is_canonical_owner() is False
        assert is_canonical_owner(OWNER_HTTP) is False
        assert is_canonical_owner(OWNER_SDK) is True

        with sdk_request_context("22222222-2222-4222-8222-222222222222", "step-1"):
            assert in_tool_context() is True
            assert in_sdk_context() is True
            assert get_current_owner() == OWNER_SDK
            assert is_canonical_owner() is False
            assert is_canonical_owner(OWNER_HTTP) is False
            assert is_canonical_owner(OWNER_SDK) is False

        assert get_current_owner() == OWNER_TOOL
        assert in_sdk_context() is False

    assert get_current_owner() is None
    assert is_canonical_owner() is True

    # Part B: End-to-end hook matrix across all 5 call patterns
    worker = _StubStage7Worker(protocol_version="1.1")
    install_httpx_hook(worker)
    install_requests_hook(worker)
    install_openai_hook(worker)
    install_langchain_hook(worker)

    # 1. Direct httpx (no SDK) -> canonical owner
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}, request=req))) as hc:
        hc.post("https://openrouter.ai/api/v1/chat/completions", json={})

    # 2. Direct requests (no SDK) -> canonical owner
    with requests.Session() as rs:
        rs.mount("https://", _CannedRequestsAdapter())
        rs.post("https://api.openai.com/v1/chat/completions", json={})

    # 3. requests nested inside an active SDK owner -> transport detail (canonical_owner=False)
    sdk_corr = "33333333-3333-4333-8333-333333333333"
    with sdk_request_context(sdk_corr, "step-99"):
        with requests.Session() as rs_nested:
            rs_nested.mount("https://", _CannedRequestsAdapter())
            rs_nested.post("https://api.openai.com/v1/chat/completions", json={})

    # 4. OpenAI SDK -> httpx -> 1 canonical + 1 transport detail
    with OpenAI(api_key="sk-matrix", base_url=fake_openai_server, max_retries=0) as oc:
        oc.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])

    # 5. LangChain Tool -> direct requests -> 1 TOOL_EXECUTION + 1 transport detail
    @tool
    def fetch_direct_requests(q: str) -> str:
        """Fetch using requests inside a tool."""
        with requests.Session() as s:
            s.mount("http://", _CannedRequestsAdapter())
            return s.get("http://127.0.0.1:9200/search", params={"q": q}).text

    fetch_direct_requests.invoke({"q": "matrix"})

    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    # Check each pattern in order
    direct_httpx = worker.messages[0]
    assert direct_httpx["step_id"] == "step-1"
    assert direct_httpx["payload"]["transport"] == "httpx"
    assert direct_httpx["payload"]["canonical_owner"] is True
    assert direct_httpx["payload"]["is_transport_detail"] is False

    direct_requests = worker.messages[1]
    assert direct_requests["step_id"] == "step-2"
    assert direct_requests["payload"]["transport"] == "requests"
    assert direct_requests["payload"]["canonical_owner"] is True
    assert direct_requests["payload"]["is_transport_detail"] is False

    sdk_nested_requests = worker.messages[2]
    assert sdk_nested_requests["step_id"] == "step-99"
    assert sdk_nested_requests["parent_correlation_id"] == sdk_corr
    assert sdk_nested_requests["payload"]["transport"] == "requests"
    assert sdk_nested_requests["payload"]["canonical_owner"] is False
    assert sdk_nested_requests["payload"]["is_transport_detail"] is True

    # Messages 3 & 4 come from OpenAI SDK -> httpx (step-3): httpx finishes first, then SDK
    step3_msgs = [m for m in worker.messages if m["step_id"] == "step-3"]
    assert len(step3_msgs) == 2
    assert sum(1 for m in step3_msgs if m["payload"]["canonical_owner"] is True) == 1
    assert sum(1 for m in step3_msgs if m["payload"]["is_transport_detail"] is True) == 1

    # Messages from Tool -> requests (step-4): TOOL_START + nested requests LLM_CALL + TOOL_EXECUTION
    step4_msgs = [m for m in worker.messages if m["step_id"] == "step-4"]
    assert len(step4_msgs) == 3
    step4_tool = next(m for m in step4_msgs if m["event_type"] == "TOOL_EXECUTION")
    step4_req = next(m for m in step4_msgs if m["event_type"] == "LLM_CALL")
    assert step4_tool["payload"]["is_transport_detail"] is False
    assert step4_req["payload"]["canonical_owner"] is False
    assert step4_req["payload"]["is_transport_detail"] is True
    assert step4_req["parent_correlation_id"] == step4_tool["correlation_id"]


def test_openai_unsupported_version_and_v1_0_fall_back_cleanly_to_httpx(
    fake_openai_server: str,
    monkeypatch,
):
    import agent_guardian.bootstrap.hooks.openai_hook as openai_hook_mod

    assert is_supported_openai_version("1.0.0") is True
    assert is_supported_openai_version("2.4.1") is True
    assert is_supported_openai_version("3.19.2") is True
    assert is_supported_openai_version("0.28.1") is False
    assert is_supported_openai_version("4.0.0") is False
    assert is_supported_openai_version(None) is False

    # 1. Unsupported version -> UNSUPPORTED_VERSION status and unpatched fallback to HTTP hook
    monkeypatch.setattr(openai_hook_mod, "detect_package_version", lambda *_a, **_kw: "0.28.1")
    worker_fallback = _StubStage7Worker(protocol_version="1.1")
    install_httpx_hook(worker_fallback)
    unsup_status = install_openai_hook(worker_fallback)

    assert unsup_status.state == HOOK_STATE_UNSUPPORTED
    assert SUPPORTED_OPENAI_RANGE in (unsup_status.reason or "")

    with OpenAI(api_key="sk-fallback", base_url=fake_openai_server, max_retries=0) as client:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Fallback test"}],
        )
        assert resp.choices[0].message.content == "I will search for the answer."

    # Exactly 1 event emitted — httpx acts as sole canonical owner!
    assert len(worker_fallback.messages) == 1
    fallback_msg = worker_fallback.messages[0]
    assert validate_worker_message(fallback_msg) == []
    assert fallback_msg["payload"]["transport"] == "httpx"
    assert fallback_msg["payload"]["canonical_owner"] is True
    assert fallback_msg["payload"]["is_transport_detail"] is False

    # 2. Missing openai package -> SKIPPED_NOT_INSTALLED
    uninstall_openai_hook()
    uninstall_httpx_hook()
    real_import = builtins.__import__

    def _block_openai(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "openai" or name.startswith("openai."):
            raise ModuleNotFoundError("No module named 'openai'", name="openai")
        return real_import(name, *args, **kwargs)

    saved_openai = sys.modules.pop("openai", None)
    try:
        monkeypatch.setattr(builtins, "__import__", _block_openai)
        skipped_status = install_openai_hook(worker_fallback)
        assert skipped_status.state == HOOK_STATE_SKIPPED
    finally:
        if saved_openai is not None:
            sys.modules["openai"] = saved_openai
        monkeypatch.setattr(builtins, "__import__", real_import)

    # 3. Protocol 1.0 worker with active openai_hook -> passes through so httpx emits valid v1.0 LLM_CALL
    monkeypatch.undo()
    worker_v10 = _StubStage7Worker(protocol_version="1.0")
    install_httpx_hook(worker_v10)
    active_status = install_openai_hook(worker_v10)
    assert active_status.state == HOOK_STATE_ACTIVE

    with OpenAI(api_key="sk-v10", base_url=fake_openai_server, max_retries=0) as client_v10:
        client_v10.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Protocol 1.0 test"}],
        )

    assert len(worker_v10.messages) == 1
    v10_msg = worker_v10.messages[0]
    assert v10_msg["protocol_version"] == "1.0"
    assert validate_worker_message(v10_msg) == []
    assert "canonical_owner" not in v10_msg["payload"]
