"""Unit tests for Agent Guardian in-process interception hooks."""

from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest

from agent_guardian.bootstrap.context import tool_context
from agent_guardian.bootstrap.hooks.httpx_hook import (
    infer_provider,
    install_httpx_hook,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    install_langchain_hook,
    run_spike_i03,
    uninstall_langchain_hook,
)
from agent_guardian.contract import validate_worker_message


class _StubWorker:
    """Minimal worker stub for testing hooks in isolation."""

    def __init__(self, run_id: str = "run-hook-test") -> None:
        self.run_id = run_id
        self.messages: list[dict] = []
        self._seq = 0
        self._step = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def next_step_id(self) -> str:
        self._step += 1
        return f"step-{self._step}"

    def emit(self, message: dict) -> None:
        self.messages.append(message)


@pytest.fixture(autouse=True)
def _clean_httpx_hook():
    uninstall_httpx_hook()
    uninstall_langchain_hook()
    yield
    uninstall_httpx_hook()
    uninstall_langchain_hook()


def _mock_transport(status_code: int = 200, exc: Exception | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if exc is not None:
            raise exc
        return httpx.Response(status_code, json={"ok": True}, request=request)

    return httpx.MockTransport(handler)


def test_infer_provider_mappings():
    assert infer_provider("openrouter.ai") == "openrouter"
    assert infer_provider("api.openrouter.ai") == "openrouter"
    assert infer_provider("api.openai.com") == "openai"
    assert infer_provider("127.0.0.1") == "local"
    assert infer_provider("localhost") == "local"
    assert infer_provider("example.com") == "httpx"


def test_httpx_sync_top_level_llm_call_and_idempotency():
    worker = _StubWorker()
    # Install multiple times to verify idempotency (no duplicate wrappers).
    install_httpx_hook(worker)
    install_httpx_hook(worker)
    install_httpx_hook(worker)

    with httpx.Client(transport=_mock_transport(200)) as client:
        resp = client.post("https://openrouter.ai/api/v1/chat/completions", json={"model": "gpt-4o-mini"})
        assert resp.status_code == 200

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    assert msg["event_type"] == "LLM_CALL"
    assert msg["step_id"] == "step-1"
    assert msg["parent_correlation_id"] is None
    assert msg["payload"]["tool_name"] is None
    assert msg["payload"]["provider"] == "openrouter"
    assert msg["payload"]["arguments"] == {
        "method": "POST",
        "host": "openrouter.ai",
        "path": "/api/v1/chat/completions",
    }
    assert msg["payload"]["output_sample"] == ""
    assert msg["payload"]["status"] == "SUCCESS"
    assert msg["payload"]["is_transport_detail"] is False


def test_httpx_async_client_interception():
    worker = _StubWorker()
    install_httpx_hook(worker)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=_mock_transport(200)) as client:
            resp = await client.post("https://api.openai.com/v1/chat/completions", json={})
            assert resp.status_code == 200

    asyncio.run(_run())

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    assert msg["payload"]["provider"] == "openai"
    assert msg["payload"]["status"] == "SUCCESS"
    assert msg["payload"]["is_transport_detail"] is False


@pytest.mark.parametrize("status_code", [401, 404, 500, 503])
def test_httpx_4xx_5xx_recorded_as_error(status_code: int):
    worker = _StubWorker()
    install_httpx_hook(worker)

    with httpx.Client(transport=_mock_transport(status_code)) as client:
        resp = client.get("http://127.0.0.1:9100/v1/models")
        assert resp.status_code == status_code

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    assert msg["payload"]["provider"] == "local"
    assert msg["payload"]["status"] == "ERROR"


def test_httpx_exception_emits_error_and_reraises_unchanged():
    worker = _StubWorker()
    install_httpx_hook(worker)
    boom = httpx.ConnectError("connection refused")

    with httpx.Client(transport=_mock_transport(exc=boom)) as client:
        with pytest.raises(httpx.ConnectError) as exc_info:
            client.get("http://127.0.0.1:9200/search?q=test")
        assert exc_info.value is boom

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    assert msg["payload"]["status"] == "ERROR"
    assert msg["payload"]["arguments"] == {
        "method": "GET",
        "host": "127.0.0.1",
        "path": "/search",
    }


def test_httpx_inside_tool_context_sets_transport_detail_and_parent():
    worker = _StubWorker()
    install_httpx_hook(worker)
    parent_corr = str(uuid.uuid4())

    with tool_context(parent_corr, "step-4"):
        with httpx.Client(transport=_mock_transport(200)) as client:
            resp = client.get("http://127.0.0.1:9200/search?q=guardian")
            assert resp.status_code == 200

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    assert msg["step_id"] == "step-4"
    assert msg["parent_correlation_id"] == parent_corr
    assert msg["correlation_id"] != parent_corr
    assert msg["payload"]["is_transport_detail"] is True
    assert msg["payload"]["provider"] == "local"


def test_httpx_telemetry_failure_never_crashes_agent(capsys):
    def broken_emitter(_msg: dict) -> None:
        raise RuntimeError("broken sender")

    install_httpx_hook(broken_emitter)

    with httpx.Client(transport=_mock_transport(200)) as client:
        resp = client.get("https://example.com/data")
        assert resp.status_code == 200

    captured = capsys.readouterr()
    assert "[Agent Guardian Warning]" in captured.err


def test_spike_i03_and_langchain_tool_hook_idempotency():
    from langchain_core.tools import tool

    spike = run_spike_i03()
    assert spike["using_basetool_invoke_patch_fallback"] is True

    worker = _StubWorker()
    install_langchain_hook(worker)
    install_langchain_hook(worker)

    @tool
    def multiply(a: int, b: int) -> str:
        """Multiply two integers."""
        return str(a * b)

    # Invoked directly with no config argument, matching demo_agent.py and loop_agent.py
    result = multiply.invoke({"a": 6, "b": 7})
    assert result == "42"

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    assert msg["event_type"] == "TOOL_EXECUTION"
    assert msg["step_id"] == "step-1"
    assert msg["parent_correlation_id"] is None
    assert msg["payload"]["tool_name"] == "multiply"
    assert msg["payload"]["provider"] == "langchain"
    assert msg["payload"]["arguments"] == {"a": 6, "b": 7}
    assert msg["payload"]["output_sample"] == "42"
    assert msg["payload"]["status"] == "SUCCESS"
    assert msg["payload"]["is_transport_detail"] is False


def test_langchain_tool_with_nested_httpx_propagates_tool_context():
    from langchain_core.tools import tool

    worker = _StubWorker()
    install_httpx_hook(worker)
    install_langchain_hook(worker)

    @tool
    def search_database(query: str, api_key: str) -> str:
        """Search the local dummy API via httpx."""
        with httpx.Client(transport=_mock_transport(200)) as client:
            response = client.get("http://127.0.0.1:9200/search", params={"q": query})
            return response.text

    output = search_database.invoke({"query": "agent guardian", "api_key": "sk-secret"})
    assert "ok" in output

    assert len(worker.messages) == 2
    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    transport_msg = next(m for m in worker.messages if m["event_type"] == "LLM_CALL")
    tool_msg = next(m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION")

    # Both the tool and its nested HTTP call must share the parent tool's step_id
    assert tool_msg["step_id"] == "step-1"
    assert transport_msg["step_id"] == "step-1"

    # The nested HTTP call must link parent_correlation_id to the tool's correlation_id
    assert tool_msg["parent_correlation_id"] is None
    assert transport_msg["parent_correlation_id"] == tool_msg["correlation_id"]
    assert transport_msg["payload"]["is_transport_detail"] is True
    assert tool_msg["payload"]["is_transport_detail"] is False


def test_langchain_async_tool_and_error_reraises_unchanged():
    from langchain_core.tools import tool

    worker = _StubWorker()
    install_httpx_hook(worker)
    install_langchain_hook(worker)

    @tool
    async def async_fetch(query: str) -> str:
        """Async tool making an async httpx call."""
        async with httpx.AsyncClient(transport=_mock_transport(200)) as client:
            resp = await client.get("http://127.0.0.1:9200/search", params={"q": query})
            return resp.text

    @tool
    def failing_tool(x: str) -> str:
        """Always fails with ValueError."""
        raise ValueError(f"bad input: {x}")

    asyncio.run(async_fetch.ainvoke({"query": "async-test"}))
    assert len(worker.messages) == 2
    async_transport = next(m for m in worker.messages if m["event_type"] == "LLM_CALL")
    async_tool = next(m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION")
    assert validate_worker_message(async_transport) == []
    assert validate_worker_message(async_tool) == []
    assert async_transport["parent_correlation_id"] == async_tool["correlation_id"]
    assert async_transport["step_id"] == async_tool["step_id"] == "step-1"

    with pytest.raises(ValueError, match="bad input: boom"):
        failing_tool.invoke({"x": "boom"})

    assert len(worker.messages) == 3
    err_msg = worker.messages[-1]
    assert validate_worker_message(err_msg) == []
    assert err_msg["event_type"] == "TOOL_EXECUTION"
    assert err_msg["step_id"] == "step-2"
    assert err_msg["payload"]["status"] == "ERROR"
    assert "ValueError" in err_msg["payload"]["output_sample"]

