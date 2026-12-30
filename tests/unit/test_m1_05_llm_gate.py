"""TASK M1-05 tests: pre-call advisory llm_gate checks, steering, abort, and byte-identity."""

from __future__ import annotations

import asyncio
from http.server import ThreadingHTTPServer
import json
import threading
import time
from typing import Any

import httpx
from openai import AsyncOpenAI, OpenAI
import pytest
import requests

from agent_guardian.bootstrap.directive_client import (
    DirectiveClient,
    GuardianRunAborted,
    OP_CLASS_READ_ONLY,
    STEER_MESSAGE_PREFIX,
)
from agent_guardian.bootstrap.hooks.httpx_hook import (
    install_httpx_hook,
    uninstall_httpx_hook,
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
from demo.fake_llm_server.server import FakeLLMHandler, LOOPBACK_HOST
from tests.fakes.fake_supervisor import FakeSupervisor, make_directive_frame


class _StubWorker:
    """In-memory v1.1 worker stub attached to a real DirectiveClient."""

    protocol_version = "1.1"

    def __init__(self, directive_client: DirectiveClient, run_id: str = "run-m1-05") -> None:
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


class _RecordingFakeLLMServer:
    """Loopback server extending demo/fake_llm_server.FakeLLMHandler to record raw HTTP bodies."""

    def __init__(self, *, fault_429_count: int = 0) -> None:
        self._lock = threading.Lock()
        self._remaining_429 = int(fault_429_count)
        self.raw_bodies: list[bytes] = []
        self.parsed_bodies: list[dict[str, Any]] = []
        self.paths: list[str] = []

        outer = self

        class _RecordingHandler(FakeLLMHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                with outer._lock:
                    outer.raw_bodies.append(raw)
                    outer.paths.append(self.path)
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                    except Exception:
                        parsed = {}
                    outer.parsed_bodies.append(parsed)
                    should_429 = outer._remaining_429 > 0
                    if should_429:
                        outer._remaining_429 -= 1

                if self.path != "/v1/chat/completions":
                    self._json(200, {"ok": True, "path": self.path})
                    return
                if should_429:
                    self._json(429, {"error": "simulated rate limit"}, {"Retry-After": "1"})
                    return
                self._json(
                    200,
                    {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "model": parsed.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "I will search for the answer."},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                    },
                )

            def log_message(self, _fmt: str, *_args: object) -> None:
                pass

        self._httpd = ThreadingHTTPServer((LOOPBACK_HOST, 0), _RecordingHandler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://{LOOPBACK_HOST}:{self._httpd.server_address[1]}/v1"

    @property
    def completions_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def __enter__(self) -> _RecordingFakeLLMServer:
        self._thread.start()
        time.sleep(0.01)
        return self

    def __exit__(self, *_exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


@pytest.fixture(autouse=True)
def _clean_m1_05_hooks():
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()
    yield
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()


def test_hello_ack_parses_check_llm_calls_flag_with_false_default():
    token = generate_run_token()

    with FakeSupervisor(expected_token=token) as sup_default:
        dc = DirectiveClient(port=sup_default.port, run_id="run-m105-def", token=token)
        try:
            assert dc.handshake_sync() == "1.1"
            assert dc.check_llm_calls is False
            assert dc.should_check_llm_calls() is False
        finally:
            dc.close()

    with FakeSupervisor(expected_token=token, check_llm_calls=True) as sup_true:
        dc = DirectiveClient(port=sup_true.port, run_id="run-m105-true", token=token)
        try:
            assert dc.handshake_sync() == "1.1"
            assert dc.check_llm_calls is True
            assert dc.should_check_llm_calls() is True
        finally:
            dc.close()

    for bad_val in (False, "true", 1, ["yes"]):
        with FakeSupervisor(expected_token=token, check_llm_calls=bad_val) as sup_bad:
            dc = DirectiveClient(port=sup_bad.port, run_id="run-m105-bad", token=token)
            try:
                assert dc.handshake_sync() == "1.1"
                assert dc.check_llm_calls is False
            finally:
                dc.close()


def test_check_llm_calls_false_sends_no_request_and_keeps_byte_identical_body_sync_and_async():
    token = generate_run_token()
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello unwatched parity check"}],
        "temperature": 0.2,
        "max_tokens": 32,
    }

    with _RecordingFakeLLMServer() as llm_srv:
        # 1. Capture unwatched baseline bytes for OpenAI sync, OpenAI async, httpx sync, httpx async, requests
        with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
            oc.chat.completions.create(**payload)
        unwatched_openai_sync = llm_srv.raw_bodies[-1]

        async def _unwatched_async() -> tuple[bytes, bytes]:
            async with AsyncOpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as aoc:
                await aoc.chat.completions.create(**payload)
            b_openai = llm_srv.raw_bodies[-1]
            async with httpx.AsyncClient() as ahc:
                await ahc.post(llm_srv.completions_url, json=payload)
            b_httpx = llm_srv.raw_bodies[-1]
            return b_openai, b_httpx

        unwatched_openai_async, unwatched_httpx_async = asyncio.run(_unwatched_async())

        with httpx.Client() as hc:
            hc.post(llm_srv.completions_url, json=payload)
        unwatched_httpx_sync = llm_srv.raw_bodies[-1]

        with requests.Session() as rs:
            rs.post(llm_srv.completions_url, json=payload)
        unwatched_requests = llm_srv.raw_bodies[-1]

        # 2. Now watch with check_llm_calls=False across all transports
        with FakeSupervisor(expected_token=token, check_llm_calls=False) as fake_sup:
            dc = DirectiveClient(port=fake_sup.port, run_id="run-m105-off", token=token)
            worker = _StubWorker(dc)
            install_httpx_hook(worker)
            install_openai_hook(worker)
            install_requests_hook(worker)
            try:
                with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
                    oc.chat.completions.create(**payload)
                assert llm_srv.raw_bodies[-1] == unwatched_openai_sync

                async def _watched_async() -> tuple[bytes, bytes]:
                    async with AsyncOpenAI(
                        api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0
                    ) as aoc:
                        await aoc.chat.completions.create(**payload)
                    b_openai = llm_srv.raw_bodies[-1]
                    async with httpx.AsyncClient() as ahc:
                        await ahc.post(llm_srv.completions_url, json=payload)
                    b_httpx = llm_srv.raw_bodies[-1]
                    return b_openai, b_httpx

                w_openai_async, w_httpx_async = asyncio.run(_watched_async())
                assert w_openai_async == unwatched_openai_async
                assert w_httpx_async == unwatched_httpx_async

                with httpx.Client() as hc:
                    hc.post(llm_srv.completions_url, json=payload)
                assert llm_srv.raw_bodies[-1] == unwatched_httpx_sync

                with requests.Session() as rs:
                    rs.post(llm_srv.completions_url, json=payload)
                assert llm_srv.raw_bodies[-1] == unwatched_requests

                assert len(fake_sup.requests) == 0
            finally:
                dc.close()


def test_continue_observe_only_approve_keep_body_byte_identical_and_never_send_prompt_text():
    token = generate_run_token()
    unique_prompt = "UNIQUE_PRIVATE_PROMPT_TEXT_88421"
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": unique_prompt}],
        "temperature": 0.4,
        "max_tokens": 48,
    }

    with _RecordingFakeLLMServer() as llm_srv:
        # Unwatched baselines
        with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
            oc.chat.completions.create(**payload)
        base_openai = llm_srv.raw_bodies[-1]

        with httpx.Client() as hc:
            hc.post(llm_srv.completions_url, json=payload)
        base_httpx = llm_srv.raw_bodies[-1]

        with requests.Session() as rs:
            rs.post(llm_srv.completions_url, json=payload)
        base_requests = llm_srv.raw_bodies[-1]

        with FakeSupervisor(expected_token=token, check_llm_calls=True) as fake_sup:
            dc = DirectiveClient(port=fake_sup.port, run_id="run-m105-continue", token=token)
            worker = _StubWorker(dc)
            install_httpx_hook(worker)
            install_openai_hook(worker)
            install_requests_hook(worker)

            try:
                # 1. OpenAI sync: CONTINUE, OBSERVE_ONLY, APPROVE
                for action in ("CONTINUE", "OBSERVE_ONLY", "APPROVE"):
                    fake_sup.enqueue_reply(
                        lambda req, act=action: make_directive_frame(
                            action=act,
                            correlation_id=req["correlation_id"],
                        )
                    )
                    with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
                        oc.chat.completions.create(**payload)
                    assert llm_srv.raw_bodies[-1] == base_openai

                # 2. OpenAI async: CONTINUE
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(action="CONTINUE", correlation_id=req["correlation_id"])
                )

                async def _async_checks() -> None:
                    async with AsyncOpenAI(
                        api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0
                    ) as aoc:
                        await aoc.chat.completions.create(**payload)
                    assert llm_srv.raw_bodies[-1] == base_openai

                    # 3. Direct async httpx: CONTINUE
                    fake_sup.enqueue_reply(
                        lambda req: make_directive_frame(action="CONTINUE", correlation_id=req["correlation_id"])
                    )
                    async with httpx.AsyncClient() as ahc:
                        await ahc.post(llm_srv.completions_url, json=payload)
                    assert llm_srv.raw_bodies[-1] == base_httpx

                asyncio.run(_async_checks())

                # 4. Direct sync httpx: OBSERVE_ONLY
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(action="OBSERVE_ONLY", correlation_id=req["correlation_id"])
                )
                with httpx.Client() as hc:
                    hc.post(llm_srv.completions_url, json=payload)
                assert llm_srv.raw_bodies[-1] == base_httpx

                # 5. Direct requests: APPROVE
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"])
                )
                with requests.Session() as rs:
                    rs.post(llm_srv.completions_url, json=payload)
                assert llm_srv.raw_bodies[-1] == base_requests

                # 6. Non-/chat/completions HTTP call must NOT ask llm_gate
                with httpx.Client() as hc:
                    hc.post(f"{llm_srv.base_url}/embeddings", json={"model": "text-embedding-3-small", "input": "hi"})
                with requests.Session() as rs:
                    rs.post(f"{llm_srv.base_url}/embeddings", json={"model": "text-embedding-3-small", "input": "hi"})

                # Verify exactly 7 llm_gate requests (none for nested httpx or /embeddings), and ZERO prompt text
                assert len(fake_sup.requests) == 7
                for req in fake_sup.requests:
                    serialized = json.dumps(req)
                    assert unique_prompt not in serialized
                    assert req["operation_class"] == OP_CLASS_READ_ONLY
                    assert req["payload"]["kind"] == "llm_gate"
                    assert req["payload"]["model"] == "gpt-4o-mini"
                    assert req["payload"]["provider"] in {"sdk:openai", "local"}
                    assert req["payload"]["transport"] in {"sdk", "httpx", "requests"}
                    op_ctx = req["payload"]["operation_context"]
                    assert "step_id" in op_ctx
                    assert "parent_correlation_id" in op_ctx
                    assert "node_name" in op_ctx
                    assert "graph_run_id" in op_ctx
            finally:
                dc.close()


def test_steer_appends_exactly_one_prefixed_message_and_preserves_other_fields_sync_and_async():
    token = generate_run_token()
    guidance = "Stop repeating the search and summarize what you already know."
    expected_msg = {"role": "system", "content": f"{STEER_MESSAGE_PREFIX}{guidance}"}

    def _make_payload() -> dict[str, Any]:
        return {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Original question"}],
            "temperature": 0.3,
            "max_tokens": 64,
            "top_p": 0.9,
        }

    with _RecordingFakeLLMServer() as llm_srv, FakeSupervisor(
        expected_token=token,
        check_llm_calls=True,
    ) as fake_sup:
        fake_sup.set_handler(
            lambda req: make_directive_frame(
                action="STEER",
                correlation_id=req["correlation_id"],
                parameters={"message": guidance, "role": "system"},
            )
        )
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m105-steer", token=token)
        worker = _StubWorker(dc)
        install_httpx_hook(worker)
        install_openai_hook(worker)
        install_requests_hook(worker)

        try:
            # 1. Sync OpenAI
            p_sync = _make_payload()
            with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
                oc.chat.completions.create(**p_sync)
            assert len(p_sync["messages"]) == 1  # Caller list not mutated
            body_sync = llm_srv.parsed_bodies[-1]
            assert body_sync["messages"] == [{"role": "user", "content": "Original question"}, expected_msg]
            assert {k: v for k, v in body_sync.items() if k != "messages"} == {
                k: v for k, v in p_sync.items() if k != "messages"
            }

            # 2. Async OpenAI + Async httpx
            async def _run_async() -> tuple[dict[str, Any], dict[str, Any]]:
                p_ao = _make_payload()
                async with AsyncOpenAI(
                    api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0
                ) as aoc:
                    await aoc.chat.completions.create(**p_ao)
                assert len(p_ao["messages"]) == 1
                b_ao = llm_srv.parsed_bodies[-1]

                p_ah = _make_payload()
                async with httpx.AsyncClient() as ahc:
                    await ahc.post(llm_srv.completions_url, json=p_ah)
                b_ah = llm_srv.parsed_bodies[-1]
                return b_ao, b_ah

            body_ao, body_ah = asyncio.run(_run_async())
            ref = _make_payload()
            for parsed in (body_ao, body_ah):
                assert parsed["messages"] == [{"role": "user", "content": "Original question"}, expected_msg]
                assert {k: v for k, v in parsed.items() if k != "messages"} == {
                    k: v for k, v in ref.items() if k != "messages"
                }

            # 3. Direct sync httpx
            p_sh = _make_payload()
            with httpx.Client() as hc:
                hc.post(llm_srv.completions_url, json=p_sh)
            body_sh = llm_srv.parsed_bodies[-1]
            assert body_sh["messages"] == [{"role": "user", "content": "Original question"}, expected_msg]
            assert {k: v for k, v in body_sh.items() if k != "messages"} == {
                k: v for k, v in p_sh.items() if k != "messages"
            }

            # 4. Direct requests
            p_req = _make_payload()
            with requests.Session() as rs:
                rs.post(llm_srv.completions_url, json=p_req)
            body_req = llm_srv.parsed_bodies[-1]
            assert body_req["messages"] == [{"role": "user", "content": "Original question"}, expected_msg]
            assert {k: v for k, v in body_req.items() if k != "messages"} == {
                k: v for k, v in p_req.items() if k != "messages"
            }

            # Exactly 5 llm_gate requests (nested httpx under OpenAI never asked)
            assert len(fake_sup.requests) == 5
        finally:
            dc.close()


def test_abort_terminate_raise_guardian_run_aborted_and_unknown_action_warns_and_continues(capsys):
    token = generate_run_token()
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Abort or unknown check"}],
    }

    with _RecordingFakeLLMServer() as llm_srv, FakeSupervisor(
        expected_token=token,
        check_llm_calls=True,
    ) as fake_sup:
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m105-abort", token=token)
        worker = _StubWorker(dc)
        install_httpx_hook(worker)
        install_openai_hook(worker)
        install_requests_hook(worker)

        try:
            # 1. Sync OpenAI ABORT -> GuardianRunAborted, 0 HTTP calls sent
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="ABORT",
                    correlation_id=req["correlation_id"],
                    parameters={"reason": "operator stopped run"},
                )
            )
            with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
                with pytest.raises(GuardianRunAborted) as abort_info:
                    oc.chat.completions.create(**payload)
            assert abort_info.value.action == "ABORT"
            assert "operator stopped run" in str(abort_info.value)
            assert len(llm_srv.raw_bodies) == 0

            # 2. Async OpenAI TERMINATE -> GuardianRunAborted, 0 HTTP calls sent
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(
                    action="TERMINATE",
                    correlation_id=req["correlation_id"],
                    parameters={"reason": "budget exceeded"},
                )
            )

            async def _async_abort() -> None:
                async with AsyncOpenAI(
                    api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0
                ) as aoc:
                    with pytest.raises(GuardianRunAborted) as term_info:
                        await aoc.chat.completions.create(**payload)
                    assert term_info.value.action == "TERMINATE"

                # 3. Direct async httpx ABORT -> GuardianRunAborted, 0 HTTP calls sent
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(action="ABORT", correlation_id=req["correlation_id"])
                )
                async with httpx.AsyncClient() as ahc:
                    with pytest.raises(GuardianRunAborted):
                        await ahc.post(llm_srv.completions_url, json=payload)

            asyncio.run(_async_abort())
            assert len(llm_srv.raw_bodies) == 0

            # 4. Direct sync httpx TERMINATE & requests ABORT -> GuardianRunAborted, 0 HTTP calls sent
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(action="TERMINATE", correlation_id=req["correlation_id"])
            )
            with httpx.Client() as hc:
                with pytest.raises(GuardianRunAborted):
                    hc.post(llm_srv.completions_url, json=payload)

            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(action="ABORT", correlation_id=req["correlation_id"])
            )
            with requests.Session() as rs:
                with pytest.raises(GuardianRunAborted):
                    rs.post(llm_srv.completions_url, json=payload)
            assert len(llm_srv.raw_bodies) == 0

            # 5. Unsupported action (e.g. RETRY on llm_gate) -> logs one warning and continues unchanged
            fake_sup.enqueue_reply(
                lambda req: make_directive_frame(action="RETRY", correlation_id=req["correlation_id"])
            )
            capsys.readouterr()
            with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
                comp = oc.chat.completions.create(**payload)
            assert comp.choices[0].message.content == "I will search for the answer."
            assert len(llm_srv.raw_bodies) == 1
            assert llm_srv.parsed_bodies[0]["messages"] == payload["messages"]
            err_out = capsys.readouterr().err
            assert "Ignoring unsupported llm_gate directive action 'RETRY'" in err_out

            for msg in worker.messages:
                assert validate_worker_message(msg) == []
        finally:
            dc.close()


def test_supervisor_silent_on_llm_gate_continues_unchanged_within_2_seconds_sync_and_async():
    token = generate_run_token()
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Timeout advisory check"}],
    }

    with _RecordingFakeLLMServer() as llm_srv, FakeSupervisor(
        expected_token=token,
        check_llm_calls=True,
    ) as fake_sup:
        # Supervisor accepts HELLO, then NEVER answers llm_gate (returns None).
        fake_sup.set_handler(lambda _req: None)
        # Even with default_timeout=30s and supervisor_loss_policy='terminate', llm_gate MUST wait <=2s and continue!
        dc = DirectiveClient(
            port=fake_sup.port,
            run_id="run-m105-timeout",
            token=token,
            default_timeout=30.0,
            supervisor_loss_policy="terminate",
        )
        worker = _StubWorker(dc)
        install_httpx_hook(worker)
        install_openai_hook(worker)

        try:
            # 1. Sync OpenAI: waits <= ~2s and continues unchanged
            t0 = time.monotonic()
            with OpenAI(api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0) as oc:
                comp = oc.chat.completions.create(**payload)
            sync_elapsed = time.monotonic() - t0
            assert comp.choices[0].message.content == "I will search for the answer."
            assert llm_srv.parsed_bodies[-1]["messages"] == payload["messages"]
            assert sync_elapsed <= 2.6

            # 2. Async OpenAI: waits <= ~2s without blocking another asyncio task, continues unchanged
            async def _async_timeout() -> tuple[float, int]:
                ticks = 0
                stop = asyncio.Event()

                async def _ticker() -> None:
                    nonlocal ticks
                    while not stop.is_set():
                        ticks += 1
                        await asyncio.sleep(0.02)

                task = asyncio.create_task(_ticker())
                start = time.monotonic()
                try:
                    async with AsyncOpenAI(
                        api_key="test-dummy-key", base_url=llm_srv.base_url, max_retries=0
                    ) as aoc:
                        acomp = await aoc.chat.completions.create(**payload)
                    assert acomp.choices[0].message.content == "I will search for the answer."
                    return time.monotonic() - start, ticks
                finally:
                    stop.set()
                    await task

            async_elapsed, total_ticks = asyncio.run(_async_timeout())
            assert llm_srv.parsed_bodies[-1]["messages"] == payload["messages"]
            assert async_elapsed <= 2.6
            assert total_ticks >= 20
        finally:
            dc.close()


def test_nested_httpx_never_asks_twice_and_retry_after_429_does_not_reask_llm_gate_sync_and_async():
    token = generate_run_token()
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Retry once check"}],
    }

    with _RecordingFakeLLMServer(fault_429_count=1) as sync_srv, _RecordingFakeLLMServer(
        fault_429_count=1
    ) as async_srv, FakeSupervisor(expected_token=token, check_llm_calls=True) as fake_sup:
        def _handler(req: dict[str, Any]) -> dict[str, Any]:
            if req["payload"]["kind"] == "llm_gate":
                return make_directive_frame(action="CONTINUE", correlation_id=req["correlation_id"])
            return make_directive_frame(
                action="RETRY",
                correlation_id=req["correlation_id"],
                parameters={"delay_ms": 5},
            )

        fake_sup.set_handler(_handler)
        dc = DirectiveClient(port=fake_sup.port, run_id="run-m105-once", token=token)
        worker = _StubWorker(dc)
        install_httpx_hook(worker)
        install_openai_hook(worker)

        try:
            # 1. Sync OpenAI: 429 on first attempt -> protocol_recovery RETRY -> 200 on second attempt
            with OpenAI(api_key="test-dummy-key", base_url=sync_srv.base_url, max_retries=0) as oc:
                comp = oc.chat.completions.create(**payload)
            assert comp.choices[0].message.content == "I will search for the answer."
            assert len(sync_srv.raw_bodies) == 2

            # 2. Async OpenAI: 429 on first attempt -> protocol_recovery RETRY -> 200 on second attempt
            async def _run_async() -> str:
                async with AsyncOpenAI(
                    api_key="test-dummy-key", base_url=async_srv.base_url, max_retries=0
                ) as aoc:
                    acomp = await aoc.chat.completions.create(**payload)
                return str(acomp.choices[0].message.content)

            assert asyncio.run(_run_async()) == "I will search for the answer."
            assert len(async_srv.raw_bodies) == 2

            # Verify: exactly 2 llm_gate requests total (1 sync + 1 async), BOTH from SDK hook (never httpx),
            # and never re-asked on retry!
            llm_gate_reqs = [r for r in fake_sup.requests if r["payload"]["kind"] == "llm_gate"]
            recovery_reqs = [r for r in fake_sup.requests if r["payload"]["kind"] == "protocol_recovery"]
            assert len(llm_gate_reqs) == 2
            assert len(recovery_reqs) == 2
            for req in llm_gate_reqs:
                assert req["payload"]["transport"] == "sdk"
                assert req["payload"]["provider"] == "sdk:openai"
        finally:
            dc.close()
