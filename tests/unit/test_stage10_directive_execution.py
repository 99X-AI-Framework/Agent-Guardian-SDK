"""Stage 10 unit and integration tests: hook directive execution, pre-tool gating, and no-directive invariance.

SRS references: REQ-2.4, REQ-2.5, REQ-2.6, REQ-3.3, REQ-5.11, REQ-7.1..REQ-7.4, REQ-8.6, SRS 3.2.2, SRS 4.4, SRS 5.2.
"""

from __future__ import annotations

import asyncio
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import queue
import threading
import time
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from openai import AsyncOpenAI, OpenAI, RateLimitError
import pytest
import requests
from requests.adapters import HTTPAdapter

from agent_guardian.bootstrap.directive_client import (
    DirectiveClient,
    GuardianToolRejected,
)
from agent_guardian.bootstrap.hooks.httpx_hook import (
    install_httpx_hook,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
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
from agent_guardian.bootstrap.worker import Worker
from agent_guardian.cli.launcher import generate_run_token
from agent_guardian.contract import validate_worker_message
from agent_guardian.supervisor.tcp_server import IngestServer
from tests.fakes.fake_supervisor import FakeSupervisor, make_directive_frame


class _ProgrammableLLMServer:
    """Loopback HTTP server recording raw request bytes/headers and serving a programmed sequence of responses."""

    def __init__(self, responses: list[tuple[int, dict[str, Any], dict[str, str]]]) -> None:
        self._responses = list(responses)
        self._lock = threading.Lock()
        self.raw_bodies: list[bytes] = []
        self.parsed_bodies: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.paths_seen: list[str] = []

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                with outer._lock:
                    outer.raw_bodies.append(raw)
                    outer.paths_seen.append(self.path)
                    outer.headers_seen.append({k.lower(): v for k, v in self.headers.items()})
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                    except Exception:
                        parsed = {}
                    outer.parsed_bodies.append(parsed)
                    if outer._responses:
                        status, body_obj, extra_hdrs = outer._responses.pop(0)
                    else:
                        status = int(HTTPStatus.OK)
                        body_obj = outer._completion_body(parsed.get("model") or "gpt-4o-mini")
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
    def _completion_body(model: str, text: str = "Recovered answer.") -> dict[str, Any]:
        return {
            "id": "chatcmpl-stage10",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
        }

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def __enter__(self) -> _ProgrammableLLMServer:
        self._thread.start()
        time.sleep(0.02)
        return self

    def __exit__(self, *_exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class _DirectiveStubWorker:
    """In-memory v1.1 worker stub attached to a real DirectiveClient talking to FakeSupervisor."""

    protocol_version = "1.1"

    def __init__(self, directive_client: DirectiveClient, run_id: str = "run-stage10-stub") -> None:
        self.run_id = run_id
        self.directive_client = directive_client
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


@pytest.fixture(autouse=True)
def _clean_stage10_hooks():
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


def test_429_retry_directive_succeeds_with_exactly_one_extra_request_and_nested_httpx_never_asks():
    token = generate_run_token()
    responses = [
        (429, {"error": {"message": "rate limit"}}, {"Retry-After": "1"}),
        (200, _ProgrammableLLMServer._completion_body("gpt-4o-mini", "Success after retry!"), {}),
    ]

    with _ProgrammableLLMServer(responses) as llm_srv, FakeSupervisor(expected_token=token) as fake_sup:
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 25},
            )
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-s10-retry", token=token)
        worker = _DirectiveStubWorker(dc)
        try:
            # Install BOTH openai_hook AND httpx_hook to verify nested httpx NEVER sends a DIRECTIVE_REQUEST
            install_httpx_hook(worker)
            install_openai_hook(worker)

            with OpenAI(api_key="sk-s10-retry", base_url=llm_srv.base_url, max_retries=0) as client:
                comp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": "Hello retry"}],
                )

            assert comp.choices[0].message.content == "Success after retry!"
            # Exactly 2 HTTP requests total: 1 initial 429 + 1 directive-driven retry (REQ-2.4)
            assert len(llm_srv.raw_bodies) == 2
            assert llm_srv.raw_bodies[0] == llm_srv.raw_bodies[1]

            # FakeSupervisor received ONLY 1 DIRECTIVE_REQUEST, from canonical SDK owner (never from httpx)
            assert len(fake_sup.requests) == 1
            assert fake_sup.requests[0]["payload"]["transport"] == "sdk"
            assert fake_sup.requests[0]["payload"]["http_status"] == 429
            assert fake_sup.requests[0]["payload"]["retry_after"] == "1"

            for msg in worker.messages:
                assert validate_worker_message(msg) == []
            canonical_msgs = [m for m in worker.messages if m["payload"].get("canonical_owner") is True]
            assert len(canonical_msgs) == 1
            assert canonical_msgs[0]["payload"]["status"] == "SUCCESS"
        finally:
            dc.close()


def test_fallback_model_changes_only_model_field_and_refuses_cross_provider(capsys):
    token = generate_run_token()

    # Part 1: Same-provider FALLBACK_MODEL changes ONLY 'model'
    responses_ok = [
        (503, {"error": {"message": "model overloaded"}}, {}),
        (200, _ProgrammableLLMServer._completion_body("gpt-4o", "Fallback succeeded!"), {}),
    ]
    with _ProgrammableLLMServer(responses_ok) as llm_srv, FakeSupervisor(expected_token=token) as fake_sup:
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(
                action="FALLBACK_MODEL",
                correlation_id=req["correlation_id"],
                parameters={"model": "gpt-4o"},
            )
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-s10-fallback", token=token)
        worker = _DirectiveStubWorker(dc)
        try:
            install_httpx_hook(worker)
            install_openai_hook(worker)

            with OpenAI(api_key="sk-s10-fb", base_url=llm_srv.base_url, max_retries=0) as client:
                comp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": "Check fallback"}],
                    temperature=0.3,
                    max_tokens=64,
                    top_p=0.9,
                    extra_headers={"X-Trace-Check": "unchanged-header"},
                )

            assert comp.choices[0].message.content == "Fallback succeeded!"
            assert len(llm_srv.parsed_bodies) == 2
            first_body, second_body = llm_srv.parsed_bodies
            assert first_body["model"] == "gpt-4o-mini"
            assert second_body["model"] == "gpt-4o"

            # Every single key other than 'model' and the endpoint path/headers must be identical
            assert {k: v for k, v in first_body.items() if k != "model"} == {
                k: v for k, v in second_body.items() if k != "model"
            }
            assert llm_srv.paths_seen == ["/v1/chat/completions", "/v1/chat/completions"]
            assert llm_srv.headers_seen[0]["x-trace-check"] == "unchanged-header"
            assert llm_srv.headers_seen[1]["x-trace-check"] == "unchanged-header"
        finally:
            dc.close()

    # Part 2: Cross-provider / cross-endpoint FALLBACK_MODEL directives are refused and logged (REQ-7.3)
    cross_provider_params = [
        {"model": "claude-3-5-sonnet", "provider": "anthropic"},
        {"model": "gpt-4o", "base_url": "https://api.other-provider.example/v1"},
        {"model": "anthropic/claude-3-5-sonnet"},
    ]
    for bad_params in cross_provider_params:
        responses_429 = [(429, {"error": {"message": "rate limit"}}, {"Retry-After": "1"})]
        with _ProgrammableLLMServer(responses_429) as llm_srv, FakeSupervisor(expected_token=token) as fake_sup:
            fake_sup.enqueue_reply(
                lambda req, p=bad_params: make_directive_frame(
                    action="FALLBACK_MODEL",
                    correlation_id=req["correlation_id"],
                    parameters=p,
                )
            )
            dc = DirectiveClient(port=fake_sup.port, run_id="run-s10-refuse", token=token)
            worker = _DirectiveStubWorker(dc)
            try:
                install_openai_hook(worker)
                with OpenAI(api_key="sk-s10-refuse", base_url=llm_srv.base_url, max_retries=0) as client:
                    with pytest.raises(RateLimitError):
                        client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[{"role": "user", "content": "Cross provider test"}],
                        )
                # Zero re-issues occurred on refused cross-provider directive
                assert len(llm_srv.parsed_bodies) == 1
            finally:
                dc.close()

    err_log = capsys.readouterr().err
    assert "REQ-7.3" in err_log


def test_steer_appends_exactly_one_advisory_message_without_mutating_caller_list():
    token = generate_run_token()
    responses = [
        (429, {"error": {"message": "rate limit"}}, {"Retry-After": "1"}),
        (200, _ProgrammableLLMServer._completion_body("gpt-4o-mini", "Steered output."), {}),
    ]
    advisory = "Do not repeat the failing query; summarize available facts."
    caller_messages = [{"role": "user", "content": "Run search"}]

    with _ProgrammableLLMServer(responses) as llm_srv, FakeSupervisor(expected_token=token) as fake_sup:
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(
                action="STEER",
                correlation_id=req["correlation_id"],
                parameters={"message": advisory, "role": "system"},
            )
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-s10-steer", token=token)
        worker = _DirectiveStubWorker(dc)
        try:
            install_openai_hook(worker)
            with OpenAI(api_key="sk-s10-steer", base_url=llm_srv.base_url, max_retries=0) as client:
                comp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=caller_messages,
                )

            assert comp.choices[0].message.content == "Steered output."
            assert len(caller_messages) == 1  # Caller's original list not mutated in-place
            assert len(llm_srv.parsed_bodies) == 2
            assert len(llm_srv.parsed_bodies[0]["messages"]) == 1
            assert len(llm_srv.parsed_bodies[1]["messages"]) == 2
            assert llm_srv.parsed_bodies[1]["messages"][0] == {"role": "user", "content": "Run search"}
            assert llm_srv.parsed_bodies[1]["messages"][1] == {"role": "system", "content": advisory}
        finally:
            dc.close()


def test_direct_httpx_and_requests_canonical_owners_execute_retry_when_no_sdk_active():
    token = generate_run_token()
    with FakeSupervisor(expected_token=token) as fake_sup:
        # 1. Direct httpx 429 -> RETRY -> 200
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 10},
            )
        )
        # 2. Direct requests 503 -> RETRY -> 200
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 10},
            )
        )

        dc = DirectiveClient(port=fake_sup.port, run_id="run-s10-http-direct", token=token)
        worker = _DirectiveStubWorker(dc)
        try:
            install_httpx_hook(worker)
            install_requests_hook(worker)

            httpx_attempts = 0

            def httpx_handler(req: httpx.Request) -> httpx.Response:
                nonlocal httpx_attempts
                httpx_attempts += 1
                if httpx_attempts == 1:
                    return httpx.Response(429, headers={"Retry-After": "1"}, json={"err": 1}, request=req)
                return httpx.Response(200, json={"ok": True}, request=req)

            with httpx.Client(transport=httpx.MockTransport(httpx_handler)) as hc:
                hr = hc.post("https://api.openai.com/v1/chat/completions", json={"model": "gpt-4o-mini"})
                assert hr.status_code == 200
            assert httpx_attempts == 2

            req_attempts = 0

            class _SeqAdapter(HTTPAdapter):
                def send(self, request: requests.PreparedRequest, **_kw: Any) -> requests.Response:
                    nonlocal req_attempts
                    req_attempts += 1
                    resp = requests.Response()
                    resp.status_code = 503 if req_attempts == 1 else 200
                    resp.url = request.url or ""
                    resp.request = request
                    body = b'{"ok":true}'
                    resp.raw = io.BytesIO(body)
                    resp._content = body
                    return resp

            with requests.Session() as rs:
                rs.mount("https://", _SeqAdapter())
                rr = rs.post("https://openrouter.ai/api/v1/chat/completions", json={"model": "openai/gpt-4o-mini"})
                assert rr.status_code == 200
            assert req_attempts == 2
        finally:
            dc.close()


def test_gated_tool_approved_runs_once_with_flushed_tool_start_and_rejected_or_timed_out_never_runs():
    token = generate_run_token()
    received_telemetry: queue.Queue[bytes] = queue.Queue(maxsize=200)
    ingest = IngestServer(0, received_telemetry)
    ingest.start()

    side_effects = {"transfer": 0, "delete": 0, "read": 0}
    flushed_before_body_ran = False

    try:
        with FakeSupervisor(
            expected_token=token,
            gated_tools=["transfer_funds", "delete_table"],
        ) as fake_sup:
            worker = Worker(
                port=ingest.server_address[1],
                run_id="run-s10-tool-gate",
                protocol_version="1.1",
                run_token=token,
                directive_port=fake_sup.port,
                directive_timeout=0.12,
            )
            worker.start()
            install_langchain_hook(worker)
            install_langgraph_adapter(worker)

            @tool
            def read_balance(account: str) -> str:
                """Ungated read-only tool."""
                side_effects["read"] += 1
                return f"balance:{account}:100"

            @tool
            def transfer_funds(amount: int) -> str:
                """Gated mutating tool."""
                nonlocal flushed_before_body_ran
                # REQ-5.11: verify TOOL_START frame ALREADY arrived at IngestServer over TCP before side effect!
                deadline = time.monotonic() + 0.3
                frames_so_far: list[dict[str, Any]] = []
                while time.monotonic() < deadline:
                    while not received_telemetry.empty():
                        frames_so_far.append(json.loads(received_telemetry.get_nowait().decode("utf-8")))
                    if any(
                        m.get("event_type") == "TOOL_START"
                        and m.get("payload", {}).get("tool_name") == "transfer_funds"
                        for m in frames_so_far
                    ):
                        flushed_before_body_ran = True
                        break
                    time.sleep(0.005)
                side_effects["transfer"] += 1
                return f"transferred:{amount}"

            @tool
            def delete_table(table: str) -> str:
                """Gated non-idempotent tool whose directive times out."""
                side_effects["delete"] += 1
                return f"deleted:{table}"

            try:
                # 1. Ungated tool -> runs without sending any tool_gate DIRECTIVE_REQUEST
                assert read_balance.invoke({"account": "acc-1"}) == "balance:acc-1:100"
                assert side_effects["read"] == 1
                assert len(fake_sup.requests) == 0

                # 2. Gated tool APPROVED -> TOOL_START flushed before execution, runs ONCE
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"])
                )
                assert transfer_funds.invoke({"amount": 50}) == "transferred:50"
                assert side_effects["transfer"] == 1
                assert flushed_before_body_ran is True
                assert len(fake_sup.requests) == 1
                assert fake_sup.requests[0]["payload"]["kind"] == "tool_gate"
                assert fake_sup.requests[0]["payload"]["tool_name"] == "transfer_funds"

                # 3. Gated tool REJECTED -> raises GuardianToolRejected, side-effect counter stays unchanged (1 -> still 1; 0 new runs!)
                side_effects["transfer"] = 0
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(
                        action="REJECT",
                        correlation_id=req["correlation_id"],
                        parameters={"reason": "operator denied transfer"},
                    )
                )
                with pytest.raises(GuardianToolRejected) as rej_info:
                    transfer_funds.invoke({"amount": 9999})
                assert side_effects["transfer"] == 0
                assert "transfer_funds" in str(rej_info.value)
                assert "REJECT" in str(rej_info.value)

                # 4. Gated tool inside LangGraph ToolNode when REJECTED -> surfaces error cleanly, side_effects stays 0
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(
                        action="REJECT",
                        correlation_id=req["correlation_id"],
                        parameters={"reason": "policy blocked"},
                    )
                )
                g_default = StateGraph(MessagesState)
                g_default.add_node("tools", ToolNode([transfer_funds]))
                g_default.add_edge(START, "tools")
                g_default.add_edge("tools", END)
                cg_default = g_default.compile()
                ai_call = AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "transfer_funds", "args": {"amount": 500}, "id": "tc-rej", "type": "tool_call"}
                    ],
                )
                with pytest.raises(GuardianToolRejected):
                    cg_default.invoke({"messages": [ai_call]})
                assert side_effects["transfer"] == 0

                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(
                        action="REJECT",
                        correlation_id=req["correlation_id"],
                        parameters={"reason": "policy blocked"},
                    )
                )
                g_handled = StateGraph(MessagesState)
                g_handled.add_node("tools", ToolNode([transfer_funds], handle_tool_errors=True))
                g_handled.add_edge(START, "tools")
                g_handled.add_edge("tools", END)
                cg_handled = g_handled.compile()
                graph_out = cg_handled.invoke({"messages": [ai_call]})
                tool_msg = graph_out["messages"][-1]
                assert side_effects["transfer"] == 0
                assert getattr(tool_msg, "status", None) == "error"
                assert "blocked by Agent Guardian" in str(tool_msg.content)

                # 5. Timeout on gated non-idempotent tool -> fail-closed (blocked, side_effects["delete"] stays 0)
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"]),
                    delay_sec=0.8,
                )
                t0 = time.monotonic()
                with pytest.raises(GuardianToolRejected) as to_info:
                    delete_table.invoke({"table": "users"})
                elapsed = time.monotonic() - t0
                assert side_effects["delete"] == 0
                assert elapsed < 0.5
                assert "fail-closed" in str(to_info.value)
            finally:
                worker.shutdown(exit_status=0)
    finally:
        ingest.stop()


def test_async_retry_and_gated_tool_keep_event_loop_responsive():
    token = generate_run_token()
    responses = [
        (429, {"error": {"message": "rate limit"}}, {"Retry-After": "1"}),
        (200, _ProgrammableLLMServer._completion_body("gpt-4o-mini", "Async retry ok"), {}),
    ]

    with _ProgrammableLLMServer(responses) as llm_srv, FakeSupervisor(
        expected_token=token,
        gated_tools=["async_send_webhook"],
    ) as fake_sup:
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 80},
            ),
            delay_sec=0.06,
        )
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"]),
            delay_sec=0.08,
        )
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(action="ABORT", correlation_id=req["correlation_id"]),
            delay_sec=0.04,
        )

        dc = DirectiveClient(port=fake_sup.port, run_id="run-s10-async", token=token)
        worker = _DirectiveStubWorker(dc)
        install_httpx_hook(worker)
        install_openai_hook(worker)
        install_langchain_hook(worker)

        webhook_runs = 0

        @tool
        async def async_send_webhook(payload: str) -> str:
            """Async gated mutating tool."""
            nonlocal webhook_runs
            await asyncio.sleep(0.01)
            webhook_runs += 1
            return f"sent:{payload}"

        async def _run_async_suite() -> int:
            ticks = 0
            stop = asyncio.Event()

            async def _ticker() -> None:
                nonlocal ticks
                while not stop.is_set():
                    ticks += 1
                    await asyncio.sleep(0.01)

            ticker_task = asyncio.create_task(_ticker())
            try:
                async with AsyncOpenAI(
                    api_key="sk-s10-async",
                    base_url=llm_srv.base_url,
                    max_retries=0,
                ) as aclient:
                    comp = await aclient.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": "Async retry"}],
                    )
                    assert comp.choices[0].message.content == "Async retry ok"

                approved_out = await async_send_webhook.ainvoke({"payload": "event-1"})
                assert approved_out == "sent:event-1"
                assert webhook_runs == 1

                with pytest.raises(GuardianToolRejected):
                    await async_send_webhook.ainvoke({"payload": "event-2"})
                assert webhook_runs == 1
                return ticks
            finally:
                stop.set()
                await ticker_task
                dc.close()

        total_ticks = asyncio.run(_run_async_suite())
        assert total_ticks >= 8
        assert len(llm_srv.raw_bodies) == 2


def test_no_directive_path_preserves_byte_identical_requests_and_exact_response_objects():
    # 1. httpx: exact request bytes and exact response object identity ('is')
    httpx_seen_raw: list[bytes] = []
    canned_httpx_resp: list[httpx.Response] = []

    def httpx_transport_fn(req: httpx.Request) -> httpx.Response:
        httpx_seen_raw.append(req.content)
        resp = httpx.Response(200, content=b'{"exact":1}', request=req)
        canned_httpx_resp.append(resp)
        return resp

    payload_obj = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "byte check"}]}
    with httpx.Client(transport=httpx.MockTransport(httpx_transport_fn)) as c_unhooked:
        r_unhooked = c_unhooked.post("https://api.openai.com/v1/chat/completions", json=payload_obj)
    assert r_unhooked is canned_httpx_resp[0]

    stub_worker = _DirectiveStubWorker(DirectiveClient(port=19999, enabled=False))
    install_httpx_hook(stub_worker)
    with httpx.Client(transport=httpx.MockTransport(httpx_transport_fn)) as c_hooked:
        r_hooked = c_hooked.post("https://api.openai.com/v1/chat/completions", json=payload_obj)
    assert r_hooked is canned_httpx_resp[1]
    assert httpx_seen_raw[0] == httpx_seen_raw[1]

    # 2. requests: exact request body bytes and exact response object identity ('is')
    req_seen_raw: list[bytes] = []
    canned_req_resp: list[requests.Response] = []

    class _IdentityAdapter(HTTPAdapter):
        def send(self, request: requests.PreparedRequest, **_kw: Any) -> requests.Response:
            body_bytes = request.body if isinstance(request.body, bytes) else str(request.body or "").encode("utf-8")
            req_seen_raw.append(body_bytes)
            resp = requests.Response()
            resp.status_code = 200
            resp.url = request.url or ""
            resp.request = request
            resp.raw = io.BytesIO(b'{"exact":2}')
            resp._content = b'{"exact":2}'
            canned_req_resp.append(resp)
            return resp

    uninstall_requests_hook()
    with requests.Session() as s_unhooked:
        s_unhooked.mount("https://", _IdentityAdapter())
        rr_unhooked = s_unhooked.post("https://openrouter.ai/api/v1/chat/completions", json=payload_obj)
    assert rr_unhooked is canned_req_resp[0]

    install_requests_hook(stub_worker)
    with requests.Session() as s_hooked:
        s_hooked.mount("https://", _IdentityAdapter())
        rr_hooked = s_hooked.post("https://openrouter.ai/api/v1/chat/completions", json=payload_obj)
    assert rr_hooked is canned_req_resp[1]
    assert req_seen_raw[0] == req_seen_raw[1]

    # 3. OpenAI SDK: byte-identical wire HTTP body unhooked vs hooked when no directive is issued
    uninstall_openai_hook()
    uninstall_httpx_hook()
    with _ProgrammableLLMServer([]) as srv:
        with OpenAI(api_key="sk-byte-check", base_url=srv.base_url, max_retries=0) as oc_unhooked:
            c1 = oc_unhooked.chat.completions.create(model="gpt-4o-mini", messages=payload_obj["messages"])
        install_httpx_hook(stub_worker)
        install_openai_hook(stub_worker)
        with OpenAI(api_key="sk-byte-check", base_url=srv.base_url, max_retries=0) as oc_hooked:
            c2 = oc_hooked.chat.completions.create(model="gpt-4o-mini", messages=payload_obj["messages"])
        assert srv.raw_bodies[0] == srv.raw_bodies[1]
        assert c1.model_dump() == c2.model_dump()

    # 4. BaseTool: exact returned object identity ('is')
    sentinel_result = {"tool_output": [1, 2, 3]}

    @tool
    def identity_tool(x: int) -> dict[str, Any]:
        """Return sentinel dict."""
        return sentinel_result

    uninstall_langchain_hook()
    res_unhooked = identity_tool.invoke({"x": 1})
    install_langchain_hook(stub_worker)
    res_hooked = identity_tool.invoke({"x": 1})
    assert res_unhooked is sentinel_result
    assert res_hooked is sentinel_result
