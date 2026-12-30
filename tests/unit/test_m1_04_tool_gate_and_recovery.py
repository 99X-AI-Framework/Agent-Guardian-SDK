"""TASK M1-04 tests: tool-gate STEER, policy tool_classes, approval_timeout_sec, and tool-nested HTTP recovery."""

from __future__ import annotations

import asyncio
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import time
from typing import Any

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from openai import AsyncOpenAI, OpenAI
import pytest
import requests
from requests.adapters import HTTPAdapter

from agent_guardian.bootstrap.directive_client import (
    DirectiveClient,
    GuardianToolRejected,
    MAX_STEER_MESSAGE_CHARS,
    OP_CLASS_IDEMPOTENT,
    OP_CLASS_NON_IDEMPOTENT,
    OP_CLASS_READ_ONLY,
    OP_CLASS_UNKNOWN,
)
from agent_guardian.bootstrap.hooks.httpx_hook import (
    install_httpx_hook,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    _resolve_tool_operation_class,
    install_langchain_hook,
    uninstall_langchain_hook,
)
from agent_guardian.bootstrap.hooks.langgraph_adapter import (
    install_langgraph_adapter,
    uninstall_langgraph_adapter,
)
from agent_guardian.bootstrap.hooks.openai_hook import (
    install_openai_hook,
    uninstall_openai_hook,
)
from agent_guardian.bootstrap.hooks.requests_hook import (
    install_requests_hook,
    uninstall_requests_hook,
)
from agent_guardian.cli.launcher import generate_run_token
from agent_guardian.contract import validate_worker_message
from tests.fakes.fake_supervisor import FakeSupervisor, make_directive_frame


class _StubWorker:
    """In-memory v1.1 worker stub with flush counters and a real DirectiveClient."""

    protocol_version = "1.1"

    def __init__(self, directive_client: DirectiveClient, run_id: str = "run-m1-04") -> None:
        self.run_id = run_id
        self.directive_client = directive_client
        self.messages: list[dict[str, Any]] = []
        self.sync_flush_calls = 0
        self.async_flush_calls = 0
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

    def flush_telemetry_sync(self, timeout: float = 0.5) -> bool:
        self.sync_flush_calls += 1
        return True

    async def flush_telemetry_async(self, timeout: float = 0.5) -> bool:
        self.async_flush_calls += 1
        return True


class _FakeOpenAIServer:
    """Minimal local OpenAI-compatible HTTP server for SDK-inside-tool tests."""

    def __init__(self, responses: list[tuple[int, dict[str, Any], dict[str, str]]]) -> None:
        self._responses = list(responses)
        self._lock = threading.Lock()
        self.call_count = 0
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                with outer._lock:
                    outer.call_count += 1
                    if outer._responses:
                        status, body_obj, extra_hdrs = outer._responses.pop(0)
                    else:
                        status = int(HTTPStatus.OK)
                        body_obj = outer.completion_body("Fallback OK")
                        extra_hdrs = {}
                encoded = json.dumps(body_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                for hk, hv in extra_hdrs.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, _fmt: str, *_args: object) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @staticmethod
    def completion_body(text: str = "Recovered answer") -> dict[str, Any]:
        return {
            "id": "chatcmpl-m1-04",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def __enter__(self) -> _FakeOpenAIServer:
        self._thread.start()
        time.sleep(0.01)
        return self

    def __exit__(self, *_exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


@pytest.fixture(autouse=True)
def _clean_m1_04_hooks():
    uninstall_langgraph_adapter()
    uninstall_langchain_hook()
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()
    yield
    uninstall_langgraph_adapter()
    uninstall_langchain_hook()
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()


def test_hello_ack_validates_tool_classes_and_approval_timeout_and_ignores_bad_values():
    token = generate_run_token()

    # 1. Valid tool_classes (mixed with bad entries) + valid approval_timeout_sec
    raw_classes = {
        "read_docs": "READ_ONLY",
        "put_item": "IDEMPOTENT",
        "charge_card": "NON_IDEMPOTENT",
        "mystery": "UNKNOWN",
        "bad_value": "DELETE_EVERYTHING",
        "bad_type": 123,
        "": "READ_ONLY",
    }
    with FakeSupervisor(
        expected_token=token,
        tool_classes=raw_classes,
        approval_timeout_sec=120,
    ) as fake_sup:
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-val", token=token, default_timeout=15.0)
        try:
            assert dc.handshake_sync() == "1.1"
            assert dc.get_tool_classes_snapshot() == {
                "read_docs": OP_CLASS_READ_ONLY,
                "put_item": OP_CLASS_IDEMPOTENT,
                "charge_card": OP_CLASS_NON_IDEMPOTENT,
                "mystery": OP_CLASS_UNKNOWN,
            }
            assert dc.get_approval_timeout_sec() == 120.0
        finally:
            dc.close()

    # 2. Bad tool_classes container + out-of-range/non-numeric approval_timeout_sec ignored
    for bad_timeout in (0, 0.5, -5, 3601, "60", True, None):
        with FakeSupervisor(
            expected_token=token,
            tool_classes=["not", "a", "dict"],
            approval_timeout_sec=bad_timeout,
        ) as fake_sup:
            dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-bad", token=token, default_timeout=12.0)
            try:
                assert dc.handshake_sync() == "1.1"
                assert dc.tool_classes is None
                assert dc.get_approval_timeout_sec() == 12.0
            finally:
                dc.close()


def test_resolve_tool_operation_class_policy_overrides_metadata_and_defaults_unlisted_to_unknown():
    @tool
    def lookup_user(user_id: str) -> str:
        """Read-only tool with local metadata."""
        return user_id

    lookup_user.metadata = {"operation_class": "READ_ONLY"}

    # Without policy tool_classes -> keeps existing behavior
    assert _resolve_tool_operation_class(lookup_user, {}, None) == OP_CLASS_READ_ONLY
    assert (
        _resolve_tool_operation_class(
            lookup_user,
            {"operation_class": "IDEMPOTENT"},
            {"metadata": {"operation_class": "NON_IDEMPOTENT"}},
        )
        == OP_CLASS_NON_IDEMPOTENT
    )

    # With policy tool_classes -> policy wins over everything else
    policy = {"lookup_user": OP_CLASS_NON_IDEMPOTENT}
    assert (
        _resolve_tool_operation_class(
            lookup_user,
            {"operation_class": "READ_ONLY"},
            {"metadata": {"operation_class": "READ_ONLY"}},
            tool_classes=policy,
        )
        == OP_CLASS_NON_IDEMPOTENT
    )

    # Unlisted tool when policy tool_classes was received -> UNKNOWN
    assert (
        _resolve_tool_operation_class(
            lookup_user,
            {"operation_class": "READ_ONLY"},
            {"metadata": {"operation_class": "READ_ONLY"}},
            tool_classes={"other_tool": OP_CLASS_READ_ONLY},
        )
        == OP_CLASS_UNKNOWN
    )


def test_steer_at_tool_gate_never_executes_tool_across_direct_toolnode_and_async():
    token = generate_run_token()
    counter = {"sync": 0, "async": 0}

    with FakeSupervisor(
        expected_token=token,
        gated_tools=["send_wire", "async_send_wire"],
    ) as fake_sup:
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-steer", token=token)
        worker = _StubWorker(dc)
        install_langchain_hook(worker)
        install_langgraph_adapter(worker)

        @tool
        def send_wire(amount: int) -> str:
            """Dangerous wire transfer."""
            counter["sync"] += 1
            return f"wired:{amount}"

        @tool
        async def async_send_wire(amount: int) -> str:
            """Dangerous async wire transfer."""
            await asyncio.sleep(0.005)
            counter["async"] += 1
            return f"async-wired:{amount}"

        try:
            # 1. Direct sync invoke -> receives prefixed string, counter stays 0, TOOL_EXECUTION is ERROR
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="STEER",
                    correlation_id=req["correlation_id"],
                    parameters={"message": "Ask the user for confirmation before wiring money."},
                )
            )
            direct_res = send_wire.invoke({"amount": 5000})
            assert counter["sync"] == 0
            assert direct_res == "[Agent Guardian] Ask the user for confirmation before wiring money."

            # 2. Direct sync invoke with >4096 char steering text -> capped at 4096 chars
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="STEER",
                    correlation_id=req["correlation_id"],
                    parameters={"message": "Z" * 5000},
                )
            )
            long_res = send_wire.invoke({"amount": 100})
            assert counter["sync"] == 0
            assert isinstance(long_res, str)
            assert long_res.startswith("[Agent Guardian] ")
            assert len(long_res) == MAX_STEER_MESSAGE_CHARS

            # 3. LangGraph ToolNode call -> returns ToolMessage with matching tool_call_id and name
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="STEER",
                    correlation_id=req["correlation_id"],
                    parameters={"message": "Use preview_wire instead."},
                )
            )
            graph = StateGraph(MessagesState)
            graph.add_node("tools", ToolNode([send_wire], handle_tool_errors=False))
            graph.add_edge(START, "tools")
            graph.add_edge("tools", END)
            compiled = graph.compile()
            ai_call = AIMessage(
                content="",
                tool_calls=[
                    {"name": "send_wire", "args": {"amount": 250}, "id": "call-steer-42", "type": "tool_call"}
                ],
            )
            out_state = compiled.invoke({"messages": [ai_call]})
            assert counter["sync"] == 0
            tool_msg = out_state["messages"][-1]
            assert isinstance(tool_msg, ToolMessage)
            assert tool_msg.tool_call_id == "call-steer-42"
            assert tool_msg.name == "send_wire"
            assert tool_msg.content == "[Agent Guardian] Use preview_wire instead."

            # 4. Async direct ainvoke AND async ToolNode ainvoke -> counter stays 0
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="STEER",
                    correlation_id=req["correlation_id"],
                    parameters={"message": "Do not wire asynchronously."},
                )
            )
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="STEER",
                    correlation_id=req["correlation_id"],
                    parameters={"message": "Async ToolNode steered."},
                )
            )

            async def _run_async() -> tuple[Any, Any]:
                res_direct = await async_send_wire.ainvoke({"amount": 900})
                agraph = StateGraph(MessagesState)
                agraph.add_node("tools", ToolNode([async_send_wire], handle_tool_errors=False))
                agraph.add_edge(START, "tools")
                agraph.add_edge("tools", END)
                acompiled = agraph.compile()
                a_call = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "async_send_wire",
                            "args": {"amount": 900},
                            "id": "call-asteer-99",
                            "type": "tool_call",
                        }
                    ],
                )
                a_state = await acompiled.ainvoke({"messages": [a_call]})
                return res_direct, a_state["messages"][-1]

            async_direct, async_node_msg = asyncio.run(_run_async())
            assert counter["async"] == 0
            assert async_direct == "[Agent Guardian] Do not wire asynchronously."
            assert isinstance(async_node_msg, ToolMessage)
            assert async_node_msg.tool_call_id == "call-asteer-99"
            assert async_node_msg.name == "async_send_wire"
            assert async_node_msg.content == "[Agent Guardian] Async ToolNode steered."

            # 5. Every steered TOOL_EXECUTION event has status ERROR and output_sample starting with '[Agent Guardian]'
            tool_exec_events = [m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION"]
            assert len(tool_exec_events) == 5
            for ev in tool_exec_events:
                assert validate_worker_message(ev) == []
                assert ev["payload"]["status"] == "ERROR"
                assert ev["payload"]["output_sample"].startswith("[Agent Guardian]")
        finally:
            dc.close()


def test_gate_actions_reject_abort_terminate_block_and_approve_resume_run_once():
    token = generate_run_token()
    counter = {"calls": 0}

    with FakeSupervisor(expected_token=token, gated_tools=["guarded_action"]) as fake_sup:
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-actions", token=token)
        worker = _StubWorker(dc)
        install_langchain_hook(worker)

        @tool
        def guarded_action(label: str) -> str:
            """Guarded side-effecting tool."""
            counter["calls"] += 1
            return f"ran:{label}"

        try:
            for block_action in ("REJECT", "ABORT", "TERMINATE"):
                fake_sup.enqueue_reply(
                    lambda req, act=block_action: make_directive_frame(
                        action=act,
                        correlation_id=req["correlation_id"],
                    )
                )
                with pytest.raises(GuardianToolRejected) as exc_info:
                    guarded_action.invoke({"label": block_action})
                assert exc_info.value.action == block_action
                assert counter["calls"] == 0

            # Malformed STEER (empty message) also fails closed without executing
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="STEER",
                    correlation_id=req["correlation_id"],
                    parameters={"message": "   "},
                )
            )
            with pytest.raises(GuardianToolRejected):
                guarded_action.invoke({"label": "bad-steer"})
            assert counter["calls"] == 0

            # APPROVE runs once
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"])
            )
            assert guarded_action.invoke({"label": "ok-1"}) == "ran:ok-1"
            assert counter["calls"] == 1

            # RESUME runs once
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(action="RESUME", correlation_id=req["correlation_id"])
            )
            assert guarded_action.invoke({"label": "ok-2"}) == "ran:ok-2"
            assert counter["calls"] == 2
        finally:
            dc.close()


def test_approve_after_2_seconds_succeeds_with_approval_timeout_5_and_directive_timeout_1():
    token = generate_run_token()
    counter = {"calls": 0}

    with FakeSupervisor(
        expected_token=token,
        gated_tools=["slow_approval_tool"],
        approval_timeout_sec=5,
    ) as fake_sup:
        # Directive timeout is 1s, while approval_timeout_sec from HELLO_ACK is 5s.
        dc = DirectiveClient(
            port=fake_sup.port,
            run_id="run-m104-long-approval",
            token=token,
            default_timeout=1.0,
        )
        worker = _StubWorker(dc)
        install_langchain_hook(worker)

        @tool
        def slow_approval_tool(item: str) -> str:
            """Tool waiting on human approval."""
            counter["calls"] += 1
            return f"approved:{item}"

        try:
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"]),
                delay_sec=2.0,
            )
            t0 = time.monotonic()
            out = slow_approval_tool.invoke({"item": "invoice-7"})
            elapsed = time.monotonic() - t0
            assert out == "approved:invoice-7"
            assert counter["calls"] == 1
            assert elapsed >= 1.8

            # Non-gate request still uses the 1s directive timeout (not the 5s approval timeout)
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(action="RETRY", correlation_id=req["correlation_id"]),
                delay_sec=2.5,
            )
            t1 = time.monotonic()
            non_gate = dc.request_directive_sync(
                {"kind": "protocol_recovery", "operation_class": OP_CLASS_READ_ONLY}
            )
            non_gate_elapsed = time.monotonic() - t1
            assert non_gate is not None and non_gate.is_fallback is True
            assert non_gate_elapsed < 2.0
        finally:
            dc.close()


def test_unlisted_tool_is_unknown_and_blocked_while_read_only_tool_runs_when_supervisor_disappears():
    token = generate_run_token()
    counter = {"unlisted": 0, "readonly": 0, "async_unlisted": 0, "async_readonly": 0}

    with FakeSupervisor(
        expected_token=token,
        gated_tools=["*"],
        tool_classes={
            "read_catalog": OP_CLASS_READ_ONLY,
            "async_read_catalog": OP_CLASS_READ_ONLY,
        },
    ) as fake_sup:
        dc = DirectiveClient(
            port=fake_sup.port,
            run_id="run-m104-loss",
            token=token,
            default_timeout=0.3,
            connect_timeout=0.2,
            max_retries=0,
        )
        worker = _StubWorker(dc)
        install_langchain_hook(worker)

        @tool
        def unlisted_tool(x: str) -> str:
            """Not present in Supervisor tool_classes; even local metadata cannot override policy."""
            counter["unlisted"] += 1
            return f"unlisted:{x}"

        unlisted_tool.metadata = {"operation_class": "READ_ONLY"}

        @tool
        def read_catalog(query: str) -> str:
            """Policy-declared READ_ONLY tool."""
            counter["readonly"] += 1
            return f"catalog:{query}"

        @tool
        async def async_unlisted_tool(x: str) -> str:
            """Async unlisted tool."""
            counter["async_unlisted"] += 1
            return f"async-unlisted:{x}"

        @tool
        async def async_read_catalog(query: str) -> str:
            """Async policy-declared READ_ONLY tool."""
            counter["async_readonly"] += 1
            return f"async-catalog:{query}"

        # Perform initial handshake so worker receives gated_tools=['*'] and tool_classes
        assert dc.handshake_sync() == "1.1"
        # Now kill the Supervisor completely!
        fake_sup.stop()

        try:
            # 1. Sync unlisted tool -> resolved to UNKNOWN -> blocked (fail-closed)
            with pytest.raises(GuardianToolRejected) as exc_info:
                unlisted_tool.invoke({"x": "item-1"})
            assert counter["unlisted"] == 0
            assert "fail-closed" in str(exc_info.value)

            # 2. Sync READ_ONLY tool -> fail-open -> still runs!
            assert read_catalog.invoke({"query": "books"}) == "catalog:books"
            assert counter["readonly"] == 1

            # 3. Async parity: unlisted blocked, READ_ONLY runs
            async def _run_async() -> str:
                with pytest.raises(GuardianToolRejected):
                    await async_unlisted_tool.ainvoke({"x": "item-1"})
                return await async_read_catalog.ainvoke({"query": "music"})

            assert asyncio.run(_run_async()) == "async-catalog:music"
            assert counter["async_unlisted"] == 0
            assert counter["async_readonly"] == 1
        finally:
            dc.close()


def test_wildcard_gating_skips_telemetry_flush_for_read_only_tools_only():
    token = generate_run_token()
    with FakeSupervisor(
        expected_token=token,
        gated_tools=["*"],
        tool_classes={
            "read_tool": OP_CLASS_READ_ONLY,
            "write_tool": OP_CLASS_NON_IDEMPOTENT,
            "async_read_tool": OP_CLASS_READ_ONLY,
            "async_write_tool": OP_CLASS_NON_IDEMPOTENT,
        },
    ) as fake_sup:
        fake_sup.set_handler(
            lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"])
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-flush", token=token)
        worker = _StubWorker(dc)
        install_langchain_hook(worker)

        @tool
        def read_tool(k: str) -> str:
            """Read tool."""
            return f"r:{k}"

        @tool
        def write_tool(k: str) -> str:
            """Write tool."""
            return f"w:{k}"

        @tool
        async def async_read_tool(k: str) -> str:
            """Async read tool."""
            return f"ar:{k}"

        @tool
        async def async_write_tool(k: str) -> str:
            """Async write tool."""
            return f"aw:{k}"

        try:
            assert read_tool.invoke({"k": "1"}) == "r:1"
            assert worker.sync_flush_calls == 0

            assert write_tool.invoke({"k": "2"}) == "w:2"
            assert worker.sync_flush_calls == 1

            async def _run_async() -> None:
                assert await async_read_tool.ainvoke({"k": "3"}) == "ar:3"
                assert worker.async_flush_calls == 0
                assert await async_write_tool.ainvoke({"k": "4"}) == "aw:4"
                assert worker.async_flush_calls == 1

            asyncio.run(_run_async())
        finally:
            dc.close()


def test_other_asyncio_task_keeps_running_while_gate_request_waits():
    token = generate_run_token()
    counter = {"calls": 0}

    with FakeSupervisor(
        expected_token=token,
        gated_tools=["slow_async_gate_tool"],
        approval_timeout_sec=5,
    ) as fake_sup:
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"]),
            delay_sec=0.35,
        )
        dc = DirectiveClient(
            port=fake_sup.port,
            run_id="run-m104-async-nonblock",
            token=token,
            default_timeout=0.15,
        )
        worker = _StubWorker(dc)
        install_langchain_hook(worker)

        @tool
        async def slow_async_gate_tool(x: str) -> str:
            """Async gated tool."""
            counter["calls"] += 1
            return f"done:{x}"

        async def _run() -> tuple[str, int]:
            ticks = 0
            stop = asyncio.Event()

            async def _background_task() -> None:
                nonlocal ticks
                while not stop.is_set():
                    ticks += 1
                    await asyncio.sleep(0.01)

            bg = asyncio.create_task(_background_task())
            try:
                res = await slow_async_gate_tool.ainvoke({"x": "ok"})
                return res, ticks
            finally:
                stop.set()
                await bg

        try:
            result, total_ticks = asyncio.run(_run())
            assert result == "done:ok"
            assert counter["calls"] == 1
            assert total_ticks >= 10
        finally:
            dc.close()


def test_read_only_tool_http_503_twice_then_200_retries_across_httpx_async_httpx_and_requests():
    token = generate_run_token()

    with FakeSupervisor(
        expected_token=token,
        gated_tools=[],
        tool_classes={
            "fetch_with_httpx": OP_CLASS_READ_ONLY,
            "fetch_with_async_httpx": OP_CLASS_READ_ONLY,
            "fetch_with_requests": OP_CLASS_READ_ONLY,
        },
    ) as fake_sup:
        fake_sup.set_handler(
            lambda req: make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 5},
            )
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-http-retry", token=token)
        worker = _StubWorker(dc)
        install_langchain_hook(worker)
        install_httpx_hook(worker)
        install_requests_hook(worker)

        # 1. Sync httpx inside a READ_ONLY tool: 503 -> 503 -> 200
        httpx_calls = 0

        def _sync_httpx_handler(req: httpx.Request) -> httpx.Response:
            nonlocal httpx_calls
            httpx_calls += 1
            if httpx_calls <= 2:
                return httpx.Response(503, text="unavailable", request=req)
            return httpx.Response(200, json={"answer": "httpx-ok"}, request=req)

        @tool
        def fetch_with_httpx(city: str) -> str:
            """Sync httpx READ_ONLY tool."""
            with httpx.Client(transport=httpx.MockTransport(_sync_httpx_handler)) as client:
                resp = client.get(f"https://weather.example/api?city={city}")
                return str(resp.json()["answer"])

        # 2. Async httpx inside a READ_ONLY tool: 503 -> 503 -> 200
        async_httpx_calls = 0

        async def _async_httpx_handler(req: httpx.Request) -> httpx.Response:
            nonlocal async_httpx_calls
            async_httpx_calls += 1
            if async_httpx_calls <= 2:
                return httpx.Response(503, text="unavailable", request=req)
            return httpx.Response(200, json={"answer": "async-httpx-ok"}, request=req)

        @tool
        async def fetch_with_async_httpx(city: str) -> str:
            """Async httpx READ_ONLY tool."""
            async with httpx.AsyncClient(transport=httpx.MockTransport(_async_httpx_handler)) as client:
                resp = await client.get(f"https://weather.example/api?city={city}")
                return str(resp.json()["answer"])

        # 3. Sync requests inside a READ_ONLY tool: 503 -> 503 -> 200
        requests_calls = 0

        class _FlakyAdapter(HTTPAdapter):
            def send(self, request: requests.PreparedRequest, **_kw: Any) -> requests.Response:
                nonlocal requests_calls
                requests_calls += 1
                resp = requests.Response()
                resp.url = request.url or ""
                resp.request = request
                if requests_calls <= 2:
                    resp.status_code = 503
                    body = b'{"error":"unavailable"}'
                else:
                    resp.status_code = 200
                    body = b'{"answer":"requests-ok"}'
                resp.raw = io.BytesIO(body)
                resp._content = body
                return resp

        @tool
        def fetch_with_requests(city: str) -> str:
            """Sync requests READ_ONLY tool."""
            with requests.Session() as sess:
                sess.mount("https://", _FlakyAdapter())
                resp = sess.get(f"https://weather.example/api?city={city}")
                return str(resp.json()["answer"])

        try:
            # Run 1: sync httpx
            assert fetch_with_httpx.invoke({"city": "Paris"}) == "httpx-ok"
            assert httpx_calls == 3
            httpx_reqs = [
                r for r in fake_sup.requests if r["payload"]["operation_context"].get("tool_name") == "fetch_with_httpx"
            ]
            assert len(httpx_reqs) == 2
            for req in httpx_reqs:
                assert req["payload"]["kind"] == "protocol_recovery"
                assert req["operation_class"] == OP_CLASS_READ_ONLY
                assert req["payload"]["http_status"] == 503
                assert req["payload"]["operation_context"]["tool_name"] == "fetch_with_httpx"
                assert req["payload"]["operation_context"]["operation_id"]

            # Run 2: async httpx
            assert asyncio.run(fetch_with_async_httpx.ainvoke({"city": "Tokyo"})) == "async-httpx-ok"
            assert async_httpx_calls == 3
            ahttpx_reqs = [
                r
                for r in fake_sup.requests
                if r["payload"]["operation_context"].get("tool_name") == "fetch_with_async_httpx"
            ]
            assert len(ahttpx_reqs) == 2
            for req in ahttpx_reqs:
                assert req["payload"]["kind"] == "protocol_recovery"
                assert req["operation_class"] == OP_CLASS_READ_ONLY
                assert req["payload"]["operation_context"]["operation_id"]

            # Run 3: sync requests
            assert fetch_with_requests.invoke({"city": "Cairo"}) == "requests-ok"
            assert requests_calls == 3
            req_reqs = [
                r
                for r in fake_sup.requests
                if r["payload"]["operation_context"].get("tool_name") == "fetch_with_requests"
            ]
            assert len(req_reqs) == 2
            for req in req_reqs:
                assert req["payload"]["kind"] == "protocol_recovery"
                assert req["operation_class"] == OP_CLASS_READ_ONLY
                assert req["payload"]["transport"] == "requests"
                assert req["payload"]["operation_context"]["operation_id"]

            # Verify HTTP telemetry events remain transport details (is_transport_detail=True, canonical_owner=False)
            llm_events = [m for m in worker.messages if m["event_type"] == "LLM_CALL"]
            assert len(llm_events) == 3
            for ev in llm_events:
                assert validate_worker_message(ev) == []
                assert ev["payload"]["is_transport_detail"] is True
                assert ev["payload"]["canonical_owner"] is False
        finally:
            dc.close()


def test_non_idempotent_tool_timeout_never_retries_even_when_supervisor_answers_retry():
    token = generate_run_token()

    with FakeSupervisor(
        expected_token=token,
        gated_tools=[],
        tool_classes={
            "charge_httpx": OP_CLASS_NON_IDEMPOTENT,
            "charge_async_httpx": OP_CLASS_NON_IDEMPOTENT,
            "charge_requests": OP_CLASS_NON_IDEMPOTENT,
            "read_fallback_refused": OP_CLASS_READ_ONLY,
        },
    ) as fake_sup:
        fake_sup.set_handler(
            lambda req: make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 5},
            )
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-safety-belt", token=token)
        worker = _StubWorker(dc)
        install_langchain_hook(worker)
        install_httpx_hook(worker)
        install_requests_hook(worker)

        # 1. Sync httpx timeout in NON_IDEMPOTENT tool -> exactly 1 HTTP call
        httpx_calls = 0

        def _timeout_httpx(req: httpx.Request) -> httpx.Response:
            nonlocal httpx_calls
            httpx_calls += 1
            raise httpx.ReadTimeout("payment gateway timed out", request=req)

        @tool
        def charge_httpx(amount: int) -> str:
            """Non-idempotent payment tool via httpx."""
            with httpx.Client(transport=httpx.MockTransport(_timeout_httpx)) as client:
                client.post("https://payments.example/charge", json={"amount": amount})
            return "charged"

        # 2. Async httpx timeout in NON_IDEMPOTENT tool -> exactly 1 HTTP call
        async_httpx_calls = 0

        async def _timeout_async_httpx(req: httpx.Request) -> httpx.Response:
            nonlocal async_httpx_calls
            async_httpx_calls += 1
            raise httpx.ReadTimeout("async payment gateway timed out", request=req)

        @tool
        async def charge_async_httpx(amount: int) -> str:
            """Non-idempotent async payment tool via httpx."""
            async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_async_httpx)) as client:
                await client.post("https://payments.example/charge", json={"amount": amount})
            return "charged"

        # 3. Sync requests timeout in NON_IDEMPOTENT tool -> exactly 1 HTTP call
        requests_calls = 0

        class _TimeoutAdapter(HTTPAdapter):
            def send(self, request: requests.PreparedRequest, **_kw: Any) -> requests.Response:
                nonlocal requests_calls
                requests_calls += 1
                raise requests.exceptions.ReadTimeout("requests payment timed out")

        @tool
        def charge_requests(amount: int) -> str:
            """Non-idempotent payment tool via requests."""
            with requests.Session() as sess:
                sess.mount("https://", _TimeoutAdapter())
                sess.post("https://payments.example/charge", json={"amount": amount})
            return "charged"

        # 4. FALLBACK_MODEL is never applied to a tool-nested HTTP call even when READ_ONLY
        fallback_calls = 0

        def _503_httpx(req: httpx.Request) -> httpx.Response:
            nonlocal fallback_calls
            fallback_calls += 1
            return httpx.Response(503, json={"err": "down"}, request=req)

        @tool
        def read_fallback_refused(q: str) -> int:
            """Read-only tool whose HTTP call must ignore FALLBACK_MODEL."""
            with httpx.Client(transport=httpx.MockTransport(_503_httpx)) as client:
                resp = client.post("https://api.example/search", json={"model": "gpt-4o-mini", "q": q})
                return resp.status_code

        try:
            with pytest.raises(httpx.ReadTimeout):
                charge_httpx.invoke({"amount": 100})
            assert httpx_calls == 1

            with pytest.raises(httpx.ReadTimeout):
                asyncio.run(charge_async_httpx.ainvoke({"amount": 100}))
            assert async_httpx_calls == 1

            with pytest.raises(requests.exceptions.ReadTimeout):
                charge_requests.invoke({"amount": 100})
            assert requests_calls == 1

            # Verify Supervisor received NON_IDEMPOTENT questions with tool_name & operation_id
            assert len(fake_sup.requests) == 3
            for req in fake_sup.requests:
                assert req["operation_class"] == OP_CLASS_NON_IDEMPOTENT
                assert req["payload"]["operation_context"]["tool_name"] in {
                    "charge_httpx",
                    "charge_async_httpx",
                    "charge_requests",
                }
                assert req["payload"]["operation_context"]["operation_id"]

            # FALLBACK_MODEL inside a READ_ONLY tool -> never retried/rewritten, returns original 503
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="FALLBACK_MODEL",
                    correlation_id=req["correlation_id"],
                    parameters={"model": "gpt-4o"},
                )
            )
            assert read_fallback_refused.invoke({"q": "test"}) == 503
            assert fallback_calls == 1
        finally:
            dc.close()


def test_openai_call_inside_tool_asks_only_from_sdk_hook_never_http_hook():
    token = generate_run_token()
    responses = [
        (503, {"error": {"message": "service unavailable"}}, {}),
        (200, _FakeOpenAIServer.completion_body("SDK recovered inside tool"), {}),
        (503, {"error": {"message": "service unavailable async"}}, {}),
        (200, _FakeOpenAIServer.completion_body("Async SDK recovered inside tool"), {}),
    ]

    with _FakeOpenAIServer(responses) as srv, FakeSupervisor(
        expected_token=token,
        gated_tools=[],
        tool_classes={
            "summarize_with_llm": OP_CLASS_READ_ONLY,
            "async_summarize_with_llm": OP_CLASS_READ_ONLY,
        },
    ) as fake_sup:
        fake_sup.set_handler(
            lambda req: make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 5},
            )
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m104-sdk-in-tool", token=token)
        worker = _StubWorker(dc)
        install_langchain_hook(worker)
        install_httpx_hook(worker)
        install_openai_hook(worker)

        @tool
        def summarize_with_llm(text: str) -> str:
            """Tool that internally invokes OpenAI SDK (which uses httpx underneath)."""
            with OpenAI(api_key="test-dummy-key", base_url=srv.base_url, max_retries=0) as client:
                comp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": text}],
                )
            return str(comp.choices[0].message.content)

        @tool
        async def async_summarize_with_llm(text: str) -> str:
            """Async tool that internally invokes AsyncOpenAI SDK (which uses httpx underneath)."""
            async with AsyncOpenAI(api_key="test-dummy-key", base_url=srv.base_url, max_retries=0) as client:
                comp = await client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": text}],
                )
            return str(comp.choices[0].message.content)

        try:
            answer = summarize_with_llm.invoke({"text": "Summarize this."})
            assert answer == "SDK recovered inside tool"

            async_answer = asyncio.run(async_summarize_with_llm.ainvoke({"text": "Summarize async."}))
            assert async_answer == "Async SDK recovered inside tool"
            assert srv.call_count == 4

            # Exactly TWO protocol_recovery questions (1 sync + 1 async), BOTH from the SDK hook — never httpx!
            assert len(fake_sup.requests) == 2
            for req in fake_sup.requests:
                assert req["payload"]["kind"] == "protocol_recovery"
                assert req["payload"]["transport"] == "sdk"
                assert req["payload"]["provider"] == "sdk:openai"
        finally:
            dc.close()
