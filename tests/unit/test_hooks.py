"""Unit tests for Agent Guardian in-process interception hooks."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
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
    DEFAULT_MAX_OUTPUT_CHARS,
    install_langchain_hook,
    parse_max_output_chars,
    run_spike_i03,
    uninstall_langchain_hook,
)
from agent_guardian.bootstrap.worker import Worker
from agent_guardian.cli.launcher import (
    _resolve_agent_command,
    build_agent_env,
    launch_agent,
)
from agent_guardian.cli.main import main as cli_main
from agent_guardian.contract import validate_worker_message
from agent_guardian.supervisor.tcp_server import IngestServer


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
    assert infer_provider("127.0.0.1:9100") == "local"
    assert infer_provider("localhost") == "local"
    assert infer_provider("localhost:9200") == "local"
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
        "host": "127.0.0.1:9200",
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


def test_worker_build_envelope_and_monotonic_counters():
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        worker = Worker(port=port, run_id="run-worker-unit")

        env_start = worker.build_envelope("RUN_START", {})
        env_hb = worker.build_envelope("HEARTBEAT", {"dropped_count": 0, "queue_depth": 0})
        env_llm = worker.build_envelope(
            "LLM_CALL",
            {
                "tool_name": None,
                "provider": "openai",
                "arguments": {"method": "POST", "host": "api.openai.com", "path": "/v1/chat/completions"},
                "output_sample": "",
                "status": "SUCCESS",
                "duration_ms": 12,
                "is_transport_detail": False,
            },
        )
        env_end = worker.build_envelope("RUN_END", {"exit_status": 0})

        for env in (env_start, env_hb, env_llm, env_end):
            assert validate_worker_message(env) == []

        assert [env_start["seq"], env_hb["seq"], env_llm["seq"], env_end["seq"]] == [1, 2, 3, 4]
        assert env_start["step_id"] == "step-0"
        assert env_hb["step_id"] == "step-0"
        assert env_llm["step_id"] == "step-1"
        assert env_end["step_id"] == "step-0"
        worker.shutdown()
    finally:
        server.stop()


def test_worker_full_lifecycle_with_hooks_and_idempotent_shutdown():
    from langchain_core.tools import tool

    received: queue.Queue[bytes] = queue.Queue(maxsize=1000)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        worker = Worker(port=port, run_id="run-lifecycle-001", heartbeat_interval=0.05)
        worker.start()
        worker.start()  # Idempotent start: must not emit duplicate RUN_START

        install_httpx_hook(worker)
        install_langchain_hook(worker)

        # 1. Top-level LLM call -> step-1
        with httpx.Client(transport=_mock_transport(200)) as client:
            client.post("https://openrouter.ai/api/v1/chat/completions", json={})

        # 2. Tool call with nested HTTP transport detail -> both step-2
        @tool
        def search_database(query: str) -> str:
            """Search local API."""
            with httpx.Client(transport=_mock_transport(200)) as client:
                return client.get("http://127.0.0.1:9200/search", params={"q": query}).text

        search_database.invoke({"query": "guardian"})

        # Allow at least one heartbeat to fire
        time.sleep(0.12)

        # Idempotent shutdown: second call must not emit a second RUN_END
        worker.shutdown(exit_status=0)
        worker.shutdown(exit_status=0)

        deadline = time.monotonic() + 2.0
        messages: list[dict] = []
        while time.monotonic() < deadline:
            while not received.empty():
                messages.append(json.loads(received.get_nowait().decode("utf-8")))
            if messages and messages[-1]["event_type"] == "RUN_END":
                break
            time.sleep(0.01)

        assert len(messages) >= 5
        for msg in messages:
            assert validate_worker_message(msg) == []
            assert msg["run_id"] == "run-lifecycle-001"

        # Sequence numbers must be strictly 1..N
        assert [m["seq"] for m in messages] == list(range(1, len(messages) + 1))

        # Exactly one RUN_START at the beginning and one RUN_END at the end
        assert messages[0]["event_type"] == "RUN_START"
        assert messages[0]["step_id"] == "step-0"
        assert [m["event_type"] for m in messages].count("RUN_START") == 1
        assert messages[-1]["event_type"] == "RUN_END"
        assert messages[-1]["step_id"] == "step-0"
        assert messages[-1]["payload"] == {"exit_status": 0}
        assert [m["event_type"] for m in messages].count("RUN_END") == 1

        # At least one HEARTBEAT with step-0
        heartbeats = [m for m in messages if m["event_type"] == "HEARTBEAT"]
        assert len(heartbeats) >= 1
        assert all(hb["step_id"] == "step-0" for hb in heartbeats)

        # Top-level LLM call (step-1) + nested transport & tool (step-2)
        llm_calls = [m for m in messages if m["event_type"] == "LLM_CALL"]
        tool_calls = [m for m in messages if m["event_type"] == "TOOL_EXECUTION"]
        assert len(llm_calls) == 2
        assert len(tool_calls) == 1

        top_llm = next(m for m in llm_calls if not m["payload"]["is_transport_detail"])
        nested_http = next(m for m in llm_calls if m["payload"]["is_transport_detail"])
        tool_exec = tool_calls[0]

        assert top_llm["step_id"] == "step-1"
        assert tool_exec["step_id"] == "step-2"
        assert nested_http["step_id"] == "step-2"
        assert nested_http["parent_correlation_id"] == tool_exec["correlation_id"]
    finally:
        server.stop()


def test_sitecustomize_zero_code_injection_and_env_pop():
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        inject_dir = str(Path(__file__).resolve().parents[2] / "src" / "agent_guardian" / "bootstrap" / "inject")
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{inject_dir}{os.pathsep}{existing_py}" if existing_py else inject_dir
        env["GUARDIAN_PORT"] = str(port)
        env["GUARDIAN_RUN_ID"] = "run-sitecustomize-001"

        # Subprocess code has ZERO agent_guardian imports and spawns its own child python process
        code = (
            "import os, subprocess, sys; "
            "assert 'GUARDIAN_PORT' not in os.environ; "
            "assert 'GUARDIAN_RUN_ID' not in os.environ; "
            "res = subprocess.run([sys.executable, '-c', 'print(\"child-ok\")'], capture_output=True, text=True); "
            "assert res.returncode == 0"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, f"stderr: {proc.stderr}"

        deadline = time.monotonic() + 2.0
        messages: list[dict] = []
        while time.monotonic() < deadline:
            while not received.empty():
                messages.append(json.loads(received.get_nowait().decode("utf-8")))
            if messages and messages[-1]["event_type"] == "RUN_END":
                break
            time.sleep(0.01)

        assert [m["event_type"] for m in messages] == ["RUN_START", "RUN_END"]
        assert messages[-1]["payload"] == {"exit_status": 0}
        for msg in messages:
            assert validate_worker_message(msg) == []
            assert msg["run_id"] == "run-sitecustomize-001"
    finally:
        server.stop()


def test_cli_launcher_end_to_end_and_exit_code_propagation(tmp_path: Path):
    import sqlite3

    db_file = tmp_path / "guardian_test.db"
    agent_code = (
        "from langchain_core.tools import tool\n"
        "@tool\n"
        "def echo_tool(msg: str) -> str:\n"
        "    '''Echo msg.'''\n"
        "    return msg\n"
        "assert echo_tool.invoke({'msg': 'hello'}) == 'hello'\n"
    )
    exit_code = cli_main(["run", "--db", str(db_file), "--", "python", "-c", agent_code])
    assert exit_code == 0
    assert db_file.exists()

    with sqlite3.connect(db_file) as conn:
        runs = conn.execute("SELECT run_id, started_at, ended_at FROM runs").fetchall()
        events = conn.execute("SELECT event_type, tool_name, status FROM events").fetchall()

    assert len(runs) == 1
    assert runs[0][1] is not None
    assert runs[0][2] is not None
    assert ("TOOL_EXECUTION", "echo_tool", "SUCCESS") in events

    # Non-zero agent exit code must be returned unchanged
    nonzero_code = cli_main(["run", "--db", str(db_file), "--", "python", "-c", "raise SystemExit(7)"])
    assert nonzero_code == 7


def test_cli_launcher_fail_open_when_supervisor_unready(tmp_path: Path, capsys):
    db_file = tmp_path / "fail_open.db"

    def hung_spawner(_db: Path) -> subprocess.Popen[str]:
        # Spawn a child process that sleeps without printing GUARDIAN_READY
        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    rc = launch_agent(
        ["python", "-c", "print('agent-still-ran')"],
        db_path=db_file,
        connect_timeout=0.25,
        supervisor_spawner=hung_spawner,
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "[Agent Guardian] Coverage: UNAVAILABLE" in captured.err
    assert "timed out" in captured.err
    assert "Launching agent unsupervised (fail-open)." in captured.err


def test_cli_launcher_fail_open_reports_early_supervisor_exit_cause(tmp_path: Path, capsys):
    db_file = tmp_path / "fail_open_early.db"

    def crashing_spawner(_db: Path) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, "-c", "raise SystemExit(2)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    rc = launch_agent(
        ["python", "-c", "print('agent-still-ran')"],
        db_path=db_file,
        connect_timeout=2.0,
        supervisor_spawner=crashing_spawner,
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "[Agent Guardian] Coverage: UNAVAILABLE" in captured.err
    assert "exited early with exit code 2" in captured.err


def test_worker_env_var_fallback_and_validation(monkeypatch):
    monkeypatch.setenv("GUARDIAN_PORT", "19876")
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-from-env")
    worker = Worker()
    assert worker.port == 19876
    assert worker.run_id == "run-from-env"
    assert worker.connect_timeout == 5.0
    assert worker.sender.connect_timeout == 5.0

    monkeypatch.setenv("GUARDIAN_CONNECT_TIMEOUT_SEC", "3.5")
    worker_custom = Worker()
    assert worker_custom.connect_timeout == 3.5
    assert worker_custom.sender.connect_timeout == 3.5

    monkeypatch.setenv("GUARDIAN_CONNECT_TIMEOUT_SEC", "-2")
    worker_invalid = Worker()
    assert worker_invalid.connect_timeout == 5.0
    assert worker_invalid.sender.connect_timeout == 5.0

    monkeypatch.delenv("GUARDIAN_PORT", raising=False)
    with pytest.raises(ValueError, match="GUARDIAN_PORT"):
        Worker()


def test_build_agent_env_propagates_and_clears_connect_timeout():
    default_env = build_agent_env(port=19100, run_id="run-env-default", base_env={})
    assert default_env["GUARDIAN_CONNECT_TIMEOUT_SEC"] == "5.0"

    custom_env = build_agent_env(
        port=19100,
        run_id="run-env-custom",
        base_env={},
        connect_timeout=2.75,
    )
    assert custom_env["GUARDIAN_CONNECT_TIMEOUT_SEC"] == "2.75"

    unsupervised_env = build_agent_env(
        port=None,
        run_id=None,
        base_env={"GUARDIAN_CONNECT_TIMEOUT_SEC": "2.75", "GUARDIAN_PORT": "19100"},
    )
    assert "GUARDIAN_CONNECT_TIMEOUT_SEC" not in unsupervised_env
    assert "GUARDIAN_PORT" not in unsupervised_env


@pytest.mark.parametrize(
    ("raw_timeout", "expected_timeout"),
    [
        ("2.75", 2.75),
        ("0", 5.0),
        ("-3.5", 5.0),
        ("not-a-float", 5.0),
    ],
)
def test_sitecustomize_parses_and_pops_connect_timeout_env(raw_timeout: str, expected_timeout: float):
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        inject_dir = str(Path(__file__).resolve().parents[2] / "src" / "agent_guardian" / "bootstrap" / "inject")
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{inject_dir}{os.pathsep}{existing_py}" if existing_py else inject_dir
        env["GUARDIAN_PORT"] = str(port)
        env["GUARDIAN_RUN_ID"] = "run-timeout-env"
        env["GUARDIAN_CONNECT_TIMEOUT_SEC"] = raw_timeout

        code = (
            "import os, sitecustomize; "
            "assert 'GUARDIAN_CONNECT_TIMEOUT_SEC' not in os.environ; "
            f"assert sitecustomize._ACTIVE_WORKER.sender.connect_timeout == {expected_timeout!r}"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, f"stderr: {proc.stderr}"
    finally:
        server.stop()


def test_cli_launcher_passes_connect_timeout_to_child_worker(tmp_path: Path):
    db_file = tmp_path / "timeout_prop.db"
    marker_file = tmp_path / "worker_timeout.txt"
    agent_code = (
        "import os, pathlib, sitecustomize\n"
        "assert 'GUARDIAN_CONNECT_TIMEOUT_SEC' not in os.environ\n"
        f"pathlib.Path({str(marker_file)!r}).write_text(str(sitecustomize._ACTIVE_WORKER.sender.connect_timeout))\n"
    )
    rc = cli_main(
        [
            "run",
            "--db",
            str(db_file),
            "--connect-timeout",
            "3.25",
            "--",
            "python",
            "-c",
            agent_code,
        ]
    )
    assert rc == 0
    assert float(marker_file.read_text()) == 3.25


@pytest.mark.parametrize(
    "bad_bound",
    [None, 0, -1, -250, "", "  ", "abc", "12.5", "nan", True, False],
)
def test_parse_max_output_chars_invalid_falls_back_to_500(bad_bound):
    assert DEFAULT_MAX_OUTPUT_CHARS == 500
    assert parse_max_output_chars(bad_bound) == 500


def test_langchain_hook_output_sample_default_500_and_custom_bound():
    from langchain_core.tools import tool

    @tool
    def verbose_tool(char: str) -> str:
        """Return a 1200-char string."""
        return char * 1200

    @tool
    async def async_verbose_tool(char: str) -> str:
        """Return a 1200-char string asynchronously."""
        return char * 1200

    @tool
    def verbose_error_tool() -> str:
        """Raise a long error message."""
        raise RuntimeError("E" * 600)

    # 1. Default bound stays 500
    worker_default = _StubWorker()
    install_langchain_hook(worker_default)
    verbose_tool.invoke({"char": "x"})
    assert len(worker_default.messages) == 1
    assert validate_worker_message(worker_default.messages[0]) == []
    assert worker_default.messages[0]["payload"]["output_sample"] == "x" * 500

    # 2. Custom bound (including idempotent re-install update) applies to sync, async, and errors
    worker_custom = _StubWorker()
    install_langchain_hook(worker_custom, max_output_chars=42)
    verbose_tool.invoke({"char": "y"})
    asyncio.run(async_verbose_tool.ainvoke({"char": "z"}))
    with pytest.raises(RuntimeError):
        verbose_error_tool.invoke({})

    assert len(worker_custom.messages) == 3
    for msg in worker_custom.messages:
        assert validate_worker_message(msg) == []
    assert worker_custom.messages[0]["payload"]["output_sample"] == "y" * 42
    assert worker_custom.messages[1]["payload"]["output_sample"] == "z" * 42
    assert len(worker_custom.messages[2]["payload"]["output_sample"]) == 42
    assert worker_custom.messages[2]["payload"]["output_sample"].startswith("RuntimeError: E")

    # 3. Invalid bound passed to install_langchain_hook falls back to 500
    worker_fallback = _StubWorker()
    install_langchain_hook(worker_fallback, max_output_chars="invalid")
    verbose_tool.invoke({"char": "w"})
    assert len(worker_fallback.messages[0]["payload"]["output_sample"]) == 500


def test_build_agent_env_propagates_and_clears_max_output_chars():
    default_env = build_agent_env(port=19100, run_id="run-max-default", base_env={})
    assert default_env["GUARDIAN_MAX_OUTPUT_CHARS"] == "500"

    custom_env = build_agent_env(
        port=19100,
        run_id="run-max-custom",
        base_env={},
        max_output_chars=128,
    )
    assert custom_env["GUARDIAN_MAX_OUTPUT_CHARS"] == "128"

    preserved_env = build_agent_env(
        port=19100,
        run_id="run-max-preserved",
        base_env={"GUARDIAN_MAX_OUTPUT_CHARS": "96"},
    )
    assert preserved_env["GUARDIAN_MAX_OUTPUT_CHARS"] == "96"

    unsupervised_env = build_agent_env(
        port=None,
        run_id=None,
        base_env={"GUARDIAN_MAX_OUTPUT_CHARS": "128", "GUARDIAN_PORT": "19100"},
    )
    assert "GUARDIAN_MAX_OUTPUT_CHARS" not in unsupervised_env


@pytest.mark.parametrize(
    ("raw_max_chars", "expected_len"),
    [
        ("64", 64),
        ("0", 500),
        ("-20", 500),
        ("not-an-int", 500),
    ],
)
def test_sitecustomize_parses_and_pops_max_output_chars_env(raw_max_chars: str, expected_len: int):
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        inject_dir = str(Path(__file__).resolve().parents[2] / "src" / "agent_guardian" / "bootstrap" / "inject")
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{inject_dir}{os.pathsep}{existing_py}" if existing_py else inject_dir
        env["GUARDIAN_PORT"] = str(port)
        env["GUARDIAN_RUN_ID"] = "run-max-chars-env"
        env["GUARDIAN_MAX_OUTPUT_CHARS"] = raw_max_chars

        code = (
            "import os\n"
            "from langchain_core.tools import tool\n"
            "assert 'GUARDIAN_MAX_OUTPUT_CHARS' not in os.environ\n"
            "@tool\n"
            "def big_tool(n: int) -> str:\n"
            "    '''Return n chars.'''\n"
            "    return 'a' * n\n"
            "big_tool.invoke({'n': 800})\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, f"stderr: {proc.stderr}"

        deadline = time.monotonic() + 2.0
        messages: list[dict] = []
        while time.monotonic() < deadline:
            while not received.empty():
                messages.append(json.loads(received.get_nowait().decode("utf-8")))
            if messages and messages[-1]["event_type"] == "RUN_END":
                break
            time.sleep(0.01)

        tool_msgs = [m for m in messages if m["event_type"] == "TOOL_EXECUTION"]
        assert len(tool_msgs) == 1
        assert validate_worker_message(tool_msgs[0]) == []
        assert tool_msgs[0]["payload"]["output_sample"] == "a" * expected_len
    finally:
        server.stop()


def test_sitecustomize_chains_to_preexisting_user_sitecustomize(tmp_path: Path):
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        user_site_dir = tmp_path / "user_venv_site"
        user_site_dir.mkdir(parents=True, exist_ok=True)
        marker_file = tmp_path / "user_sitecustomize_marker.txt"

        user_sitecustomize = user_site_dir / "sitecustomize.py"
        user_sitecustomize.write_text(
            "import pathlib, sys\n"
            "USER_SITE_RAN = True\n"
            f"pathlib.Path({str(marker_file)!r}).write_text(f'{{__name__}}:{{sys.modules[\"sitecustomize\"] is sys.modules[__name__]}}')\n",
            encoding="utf-8",
        )

        inject_dir = str(Path(__file__).resolve().parents[2] / "src" / "agent_guardian" / "bootstrap" / "inject")
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        parts = [inject_dir, str(user_site_dir)]
        if existing_py:
            parts.append(existing_py)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env["GUARDIAN_PORT"] = str(port)
        env["GUARDIAN_RUN_ID"] = "run-sitecustomize-chain-001"

        code = (
            "import sitecustomize; "
            "assert getattr(sitecustomize, 'USER_SITE_RAN', False) is True"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, f"stderr: {proc.stderr}"

        # (b) User's sitecustomize ran under the name 'sitecustomize' and wrote its marker file
        assert marker_file.exists()
        assert marker_file.read_text(encoding="utf-8") == "sitecustomize:True"

        # (a) Guardian bootstrap also ran and delivered valid lifecycle telemetry
        deadline = time.monotonic() + 2.0
        messages: list[dict] = []
        while time.monotonic() < deadline:
            while not received.empty():
                messages.append(json.loads(received.get_nowait().decode("utf-8")))
            if messages and messages[-1]["event_type"] == "RUN_END":
                break
            time.sleep(0.01)

        assert [m["event_type"] for m in messages] == ["RUN_START", "RUN_END"]
        for msg in messages:
            assert validate_worker_message(msg) == []
            assert msg["run_id"] == "run-sitecustomize-chain-001"
    finally:
        server.stop()


def test_sitecustomize_chained_exception_logs_warning_and_never_crashes(tmp_path: Path):
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        broken_site_dir = tmp_path / "broken_user_site"
        broken_site_dir.mkdir(parents=True, exist_ok=True)
        (broken_site_dir / "sitecustomize.py").write_text(
            "raise RuntimeError('broken user sitecustomize')\n",
            encoding="utf-8",
        )

        inject_dir = str(Path(__file__).resolve().parents[2] / "src" / "agent_guardian" / "bootstrap" / "inject")
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        parts = [inject_dir, str(broken_site_dir)]
        if existing_py:
            parts.append(existing_py)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env["GUARDIAN_PORT"] = str(port)
        env["GUARDIAN_RUN_ID"] = "run-sitecustomize-broken-001"

        proc = subprocess.run(
            [sys.executable, "-c", "print('agent-ran-fine')"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode == 0
        assert "agent-ran-fine" in proc.stdout
        assert "[Agent Guardian Warning]" in proc.stderr
        assert "broken user sitecustomize" in proc.stderr

        deadline = time.monotonic() + 2.0
        messages: list[dict] = []
        while time.monotonic() < deadline:
            while not received.empty():
                messages.append(json.loads(received.get_nowait().decode("utf-8")))
            if messages and messages[-1]["event_type"] == "RUN_END":
                break
            time.sleep(0.01)

        assert [m["event_type"] for m in messages] == ["RUN_START", "RUN_END"]
    finally:
        server.stop()


def test_resolve_agent_command_resolvable_python_passes_unchanged(monkeypatch, capsys):
    monkeypatch.setattr("agent_guardian.cli.launcher.shutil.which", lambda name: f"/fake/venv/bin/{name}")

    cmd = _resolve_agent_command(["python", "my_agent.py", "--prompt", "hello world", "--flag='x'"])
    assert cmd == ["/fake/venv/bin/python", "my_agent.py", "--prompt", "hello world", "--flag='x'"]
    assert capsys.readouterr().err == ""

    cmd_with_sep = _resolve_agent_command(["--", "python3", "-m", "my_pkg", "--ui"])
    assert cmd_with_sep == ["/fake/venv/bin/python3", "-m", "my_pkg", "--ui"]
    assert capsys.readouterr().err == ""


def test_launcher_starts_venv_python_when_first_on_path(tmp_path: Path, monkeypatch) -> None:
    """Launching bare 'python' through launch_agent must run the venv Python first on PATH."""
    import venv

    venv_dir = tmp_path / "demo_venv"
    venv.create(venv_dir, with_pip=False)
    venv_bin = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    assert venv_bin.is_dir()

    monkeypatch.setenv("PATH", f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    output_file = tmp_path / "child_prefix.txt"
    db_file = tmp_path / "venv_launch.db"
    code = (
        "import pathlib, sys; "
        f"pathlib.Path({str(output_file)!r}).write_text(sys.prefix, encoding='utf-8')"
    )

    rc = launch_agent(["python", "-c", code], db_path=db_file, connect_timeout=3.0)
    assert rc == 0

    child_prefix = Path(output_file.read_text(encoding="utf-8").strip())
    assert os.path.samefile(child_prefix, venv_dir)


def test_resolve_agent_command_unresolvable_python_substituted_with_notice(monkeypatch, capsys):
    monkeypatch.setattr("agent_guardian.cli.launcher.shutil.which", lambda _name: None)

    cmd = _resolve_agent_command(["python", "my_agent.py", "--arg", "two words"])
    assert cmd == [sys.executable, "my_agent.py", "--arg", "two words"]
    captured = capsys.readouterr()
    assert captured.err.strip() == f"[Agent Guardian] 'python' not found on PATH; using {sys.executable}"


def test_resolve_agent_command_non_python_commands_untouched(monkeypatch, capsys):
    monkeypatch.setattr("agent_guardian.cli.launcher.shutil.which", lambda _name: None)

    uv_cmd = _resolve_agent_command(["uv", "run", "python", "my_agent.py", "--opt", "a b"])
    assert uv_cmd == ["uv", "run", "python", "my_agent.py", "--opt", "a b"]

    custom_cmd = _resolve_agent_command(["--", "my-custom-binary", "--config", "path with spaces.yaml"])
    assert custom_cmd == ["my-custom-binary", "--config", "path with spaces.yaml"]
    assert capsys.readouterr().err == ""


def test_hooks_skip_gracefully_when_optional_libraries_missing(monkeypatch, capsys):
    import builtins

    real_import = builtins.__import__

    def _blocked_import(name: str, *args, **kwargs):
        if name in {"httpx", "langchain_core", "langchain_core.tools"} or name.startswith("langchain_core."):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    uninstall_httpx_hook()
    uninstall_langchain_hook()
    monkeypatch.delitem(sys.modules, "httpx", raising=False)
    monkeypatch.delitem(sys.modules, "langchain_core", raising=False)
    monkeypatch.delitem(sys.modules, "langchain_core.tools", raising=False)
    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    worker = _StubWorker()
    httpx_status = install_httpx_hook(worker)
    lc_status = install_langchain_hook(worker)
    assert not httpx_status and httpx_status.state == "SKIPPED_NOT_INSTALLED"
    assert not lc_status and lc_status.state == "SKIPPED_NOT_INSTALLED"

    err = capsys.readouterr().err
    assert "[Agent Guardian Warning]" in err
    assert "skipping HTTPX hook" in err
    assert "skipping LangChain tool hook" in err


def _pid_is_alive(pid: int) -> bool:
    """Cross-platform check for whether an OS process PID is still running."""
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000
        wait_timeout = 0x00000102
        handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, int(pid))
        if not handle:
            return False
        try:
            return ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_stage_1e_exit_status_stored_for_system_exit_uncaught_and_normal(tmp_path: Path, monkeypatch):
    import sqlite3

    db_file = tmp_path / "exit_status_e2e.db"

    # (1) agent "raise SystemExit(7)" -> RUN_END payload {"exit_status": 7} stored and CLI returns 7
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-exit-7")
    rc_seven = cli_main(["run", "--db", str(db_file), "--", "python", "-c", "raise SystemExit(7)"])
    assert rc_seven == 7

    # (2) uncaught exception -> exit_status 1 stored and CLI returns 1
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-exit-uncaught")
    rc_uncaught = cli_main(
        ["run", "--db", str(db_file), "--", "python", "-c", "raise RuntimeError('unhandled boom')"]
    )
    assert rc_uncaught == 1

    # (3) normal end (including caught SystemExit before normal finish) -> exit_status 0 stored
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-exit-normal")
    normal_script = (
        "try:\n"
        "    raise SystemExit(9)\n"
        "except SystemExit:\n"
        "    pass\n"
        "x = 2 + 2\n"
    )
    rc_normal = cli_main(["run", "--db", str(db_file), "--", "python", "-c", normal_script])
    assert rc_normal == 0

    with sqlite3.connect(db_file) as conn:
        rows = {
            run_id: (exit_status, ended_at)
            for run_id, exit_status, ended_at in conn.execute(
                "SELECT run_id, exit_status, ended_at FROM runs"
            ).fetchall()
        }

    assert rows["run-exit-7"][0] == 7 and rows["run-exit-7"][1] is not None
    assert rows["run-exit-uncaught"][0] == 1 and rows["run-exit-uncaught"][1] is not None
    assert rows["run-exit-normal"][0] == 0 and rows["run-exit-normal"][1] is not None


@pytest.mark.parametrize(
    ("snippet", "expected_rc", "expected_payload_code"),
    [
        ("raise SystemExit(7)", 7, 7),
        ("import sys; sys.exit(None)", 0, 0),
        ("import sys; sys.exit('fatal text')", 1, 1),
        ("raise ValueError('uncaught')", 1, 1),
        ("x = 1", 0, 0),
    ],
)
def test_stage_1e_run_end_wire_payload_exit_status(
    snippet: str,
    expected_rc: int,
    expected_payload_code: int,
):
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        inject_dir = str(Path(__file__).resolve().parents[2] / "src" / "agent_guardian" / "bootstrap" / "inject")
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{inject_dir}{os.pathsep}{existing_py}" if existing_py else inject_dir
        env["GUARDIAN_PORT"] = str(port)
        env["GUARDIAN_RUN_ID"] = "run-wire-exit"

        proc = subprocess.run([sys.executable, "-c", snippet], env=env, capture_output=True, text=True, timeout=10)
        assert proc.returncode == expected_rc

        deadline = time.monotonic() + 2.0
        messages: list[dict] = []
        while time.monotonic() < deadline:
            while not received.empty():
                messages.append(json.loads(received.get_nowait().decode("utf-8")))
            if messages and messages[-1]["event_type"] == "RUN_END":
                break
            time.sleep(0.01)

        assert [m["event_type"] for m in messages] == ["RUN_START", "RUN_END"]
        assert messages[-1]["payload"] == {"exit_status": expected_payload_code}
        assert validate_worker_message(messages[-1]) == []
    finally:
        server.stop()


def test_launcher_interrupt_terminates_sleeping_agent_and_supervisor_within_bound(tmp_path: Path):
    db_file = tmp_path / "interrupt_test.db"
    child_pid_file = tmp_path / "child.pid"
    sup_pid_file = tmp_path / "supervisor.pid"
    src_dir = str(Path(__file__).resolve().parents[2] / "src")

    sleeping_agent = tmp_path / "sleeping_agent.py"
    sleeping_agent.write_text(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    launcher_driver = tmp_path / "run_launcher_interrupt.py"
    launcher_driver.write_text(
        "import pathlib, signal, sys, threading, time\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "from agent_guardian.cli.launcher import _spawn_supervisor_default, launch_agent\n"
        f"child_pf = pathlib.Path({str(child_pid_file)!r})\n"
        f"sup_pf = pathlib.Path({str(sup_pid_file)!r})\n"
        "def recording_spawner(db_path):\n"
        "    proc = _spawn_supervisor_default(db_path)\n"
        "    sup_pf.write_text(str(proc.pid), encoding='utf-8')\n"
        "    return proc\n"
        "def trigger_ctrl_c():\n"
        "    deadline = time.monotonic() + 8.0\n"
        "    while time.monotonic() < deadline:\n"
        "        if child_pf.exists() and sup_pf.exists():\n"
        "            time.sleep(0.1)\n"
        "            signal.raise_signal(signal.SIGINT)\n"
        "            return\n"
        "        time.sleep(0.02)\n"
        "threading.Thread(target=trigger_ctrl_c, daemon=True).start()\n"
        "rc = launch_agent(\n"
        f"    [sys.executable, {str(sleeping_agent)!r}],\n"
        f"    db_path={str(db_file)!r},\n"
        "    terminate_timeout=2.0,\n"
        "    supervisor_spawner=recording_spawner,\n"
        ")\n"
        "raise SystemExit(rc)\n",
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(launcher_driver)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait until both child and Supervisor PIDs are recorded, then measure bounded shutdown time.
        wait_start = time.monotonic()
        while not (child_pid_file.exists() and sup_pid_file.exists()):
            assert time.monotonic() - wait_start < 8.0, "Timed out waiting for child and Supervisor startup"
            assert proc.poll() is None, f"Launcher exited prematurely: {proc.stderr.read() if proc.stderr else ''}"
            time.sleep(0.02)

        interrupt_clock = time.monotonic()
        rc = proc.wait(timeout=5.0)
        shutdown_elapsed = time.monotonic() - interrupt_clock
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=1.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    assert rc == 130
    assert shutdown_elapsed < 5.0

    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    sup_pid = int(sup_pid_file.read_text(encoding="utf-8").strip())

    # Allow brief OS process-table reap check within remaining bound
    reap_deadline = interrupt_clock + 5.0
    while (_pid_is_alive(child_pid) or _pid_is_alive(sup_pid)) and time.monotonic() < reap_deadline:
        time.sleep(0.05)

    assert not _pid_is_alive(child_pid), f"Child agent PID {child_pid} still alive after Ctrl+C"
    assert not _pid_is_alive(sup_pid), f"Supervisor PID {sup_pid} still alive after Ctrl+C"


def test_launcher_sigterm_forwards_and_cleans_up(tmp_path: Path):
    import signal

    db_file = tmp_path / "sigterm_test.db"
    child_pid_file = tmp_path / "sigterm_child.pid"
    sup_pid_file = tmp_path / "sigterm_sup.pid"
    src_dir = str(Path(__file__).resolve().parents[2] / "src")

    sleeping_agent = tmp_path / "sigterm_sleeping_agent.py"
    sleeping_agent.write_text(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    launcher_driver = tmp_path / "run_launcher_sigterm.py"
    launcher_driver.write_text(
        "import pathlib, signal, sys, threading, time\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "from agent_guardian.cli.launcher import _spawn_supervisor_default, launch_agent\n"
        f"child_pf = pathlib.Path({str(child_pid_file)!r})\n"
        f"sup_pf = pathlib.Path({str(sup_pid_file)!r})\n"
        "def recording_spawner(db_path):\n"
        "    proc = _spawn_supervisor_default(db_path)\n"
        "    sup_pf.write_text(str(proc.pid), encoding='utf-8')\n"
        "    return proc\n"
        "def trigger_sigterm():\n"
        "    deadline = time.monotonic() + 8.0\n"
        "    while time.monotonic() < deadline:\n"
        "        if child_pf.exists() and sup_pf.exists():\n"
        "            time.sleep(0.1)\n"
        "            signal.raise_signal(signal.SIGTERM)\n"
        "            return\n"
        "        time.sleep(0.02)\n"
        "threading.Thread(target=trigger_sigterm, daemon=True).start()\n"
        "rc = launch_agent(\n"
        f"    [sys.executable, {str(sleeping_agent)!r}],\n"
        f"    db_path={str(db_file)!r},\n"
        "    terminate_timeout=2.0,\n"
        "    supervisor_spawner=recording_spawner,\n"
        ")\n"
        "raise SystemExit(rc)\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [sys.executable, str(launcher_driver)],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert completed.returncode == 128 + int(signal.SIGTERM)
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    sup_pid = int(sup_pid_file.read_text(encoding="utf-8").strip())
    assert not _pid_is_alive(child_pid)
    assert not _pid_is_alive(sup_pid)


def test_launcher_ctrl_c_preserves_child_own_exit_code_when_already_exited(tmp_path: Path, monkeypatch):
    class _AlreadyExitedChild:
        def __init__(self, *_args, **_kwargs) -> None:
            self.returncode = 9

        def wait(self, timeout: float | None = None) -> int:
            raise KeyboardInterrupt

        def poll(self) -> int:
            return 9

    def _unready_spawner(_db: Path) -> subprocess.Popen[str]:
        raise RuntimeError("skip supervisor")

    monkeypatch.setattr("agent_guardian.cli.launcher.subprocess.Popen", _AlreadyExitedChild)
    rc = launch_agent(
        ["python", "-c", "pass"],
        db_path=tmp_path / "own_code.db",
        supervisor_spawner=_unready_spawner,
    )
    assert rc == 9





