"""TASK M1-03 tests: live directive channel activation, TELEMETRY_AUTH, safe gated_tools, and op-class normalization."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any
import uuid

import pytest

from agent_guardian.bootstrap.directive_client import (
    DECISION_BLOCK,
    DECISION_PROCEED,
    LOSS_POLICY_FAIL_CLOSED,
    LOSS_POLICY_FAIL_SAFE,
    OP_CLASS_IDEMPOTENT,
    OP_CLASS_IDEMPOTENT_MUTATION,
    DirectiveClient,
    GuardianToolRejected,
    compute_fail_mode,
    normalize_operation_class,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    install_langchain_hook,
    uninstall_langchain_hook,
)
from agent_guardian.bootstrap.sender import Sender
from agent_guardian.bootstrap.worker import Worker
from agent_guardian.cli.launcher import (
    _build_supervisor_command,
    build_agent_env,
    generate_run_token,
    launch_agent,
    parse_ready_line,
)
from agent_guardian.cli.main import main as cli_main
from agent_guardian.contract import validate_worker_message
import agent_guardian.supervisor.main as supervisor_main
from tests.fakes.fake_supervisor import FakeSupervisor, make_directive_frame


DIRECTIVE_ENV_KEYS = (
    "GUARDIAN_DIRECTIVE_PORT",
    "GUARDIAN_TELEMETRY_AUTH",
    "GUARDIAN_DIRECTIVE_TIMEOUT_SEC",
    "GUARDIAN_SUPERVISOR_LOSS_POLICY",
    "GUARDIAN_HEARTBEAT_INTERVAL_SEC",
    "GUARDIAN_GATED_TOOLS",
)


@pytest.fixture(autouse=True)
def _reset_langchain_hook():
    uninstall_langchain_hook()
    yield
    uninstall_langchain_hook()


def _make_ready_spawner(port: int, *, directives: bool) -> Any:
    """Return a supervisor_spawner that prints an old or new GUARDIAN_READY line pointing at *port*."""
    ready_line = (
        f"GUARDIAN_READY port={port} directives=1"
        if directives
        else f"GUARDIAN_READY port={port}"
    )

    def _spawner(_db_path: Path) -> subprocess.Popen[str]:
        code = (
            "import time\n"
            f"print({ready_line!r}, flush=True)\n"
            "time.sleep(0.4)\n"
        )
        return subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    return _spawner


def _make_v1_envelope(
    event_type: str,
    *,
    protocol_version: str = "1.1",
    run_id: str = "run-m103-tel",
    seq: int = 1,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    msg = {
        "protocol_version": protocol_version,
        "message_id": str(uuid.uuid4()),
        "run_id": run_id,
        "step_id": "step-0",
        "correlation_id": str(uuid.uuid4()),
        "parent_correlation_id": None,
        "seq": seq,
        "event_type": event_type,
        "timestamp": "2026-12-29T16:00:00Z",
        "payload": payload if payload is not None else {},
    }
    assert validate_worker_message(msg) == []
    return msg


def test_old_vs_new_ready_line_directive_env_vars_and_conditional_supervisor_flags(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Old ready line sets no directive variables; new ready line (directives=1) sets all six."""
    # 1. Ready line parser
    assert parse_ready_line("GUARDIAN_READY port=54321\n") == (54321, False)
    assert parse_ready_line("GUARDIAN_READY port=54321 directives=1\n") == (54321, True)
    assert parse_ready_line("GUARDIAN_READY port=54321 directives=0\n") == (54321, False)
    assert parse_ready_line("unrelated supervisor log\n") is None

    # 2. build_agent_env: old ready line -> no directive env vars; new ready line -> all 6 set
    old_env = build_agent_env(
        port=54321,
        run_id="run-old-ready",
        base_env={},
        run_token="tok-old",
        directives_enabled=False,
    )
    for key in DIRECTIVE_ENV_KEYS:
        assert key not in old_env

    new_env = build_agent_env(
        port=54321,
        run_id="run-new-ready",
        base_env={},
        run_token="tok-new",
        directives_enabled=True,
    )
    assert new_env["GUARDIAN_DIRECTIVE_PORT"] == "54321"
    assert new_env["GUARDIAN_TELEMETRY_AUTH"] == "1"
    assert new_env["GUARDIAN_DIRECTIVE_TIMEOUT_SEC"] == "30"
    assert new_env["GUARDIAN_SUPERVISOR_LOSS_POLICY"] == "fail-safe"
    assert new_env["GUARDIAN_HEARTBEAT_INTERVAL_SEC"] == "5"
    assert new_env["GUARDIAN_GATED_TOOLS"] == "[]"

    # Unsupervised mode removes all of them
    dirty_base = {key: "stale" for key in DIRECTIVE_ENV_KEYS}
    dirty_base["GUARDIAN_PORT"] = "54321"
    dirty_base["GUARDIAN_RUN_TOKEN"] = "stale-tok"
    unsupervised_env = build_agent_env(port=None, run_id=None, base_env=dirty_base)
    for key in (*DIRECTIVE_ENV_KEYS, "GUARDIAN_PORT", "GUARDIAN_RUN_TOKEN"):
        assert key not in unsupervised_env

    # 3. Conditional --run-id and --require-auth check via supervisor.main.build_parser (without double spawn)
    db_file = tmp_path / "cmd_check.db"
    monkeypatch.delattr(supervisor_main, "build_parser", raising=False)
    cmd_without_parser = _build_supervisor_command(db_file, run_id="run-abc", require_auth=True)
    assert "--run-id" not in cmd_without_parser
    assert "--require-auth" not in cmd_without_parser

    parser_calls = 0

    def _fake_m4_build_parser() -> argparse.ArgumentParser:
        nonlocal parser_calls
        parser_calls += 1
        p = argparse.ArgumentParser()
        p.add_argument("--port", type=int, default=0)
        p.add_argument("--db", type=Path)
        p.add_argument("--run-id", type=str, default=None)
        p.add_argument("--require-auth", action="store_true")
        return p

    monkeypatch.setattr(supervisor_main, "build_parser", _fake_m4_build_parser, raising=False)
    cmd_with_parser = _build_supervisor_command(db_file, run_id="run-abc", require_auth=True)
    assert parser_calls == 1
    assert "--run-id" in cmd_with_parser
    assert cmd_with_parser[cmd_with_parser.index("--run-id") + 1] == "run-abc"
    assert "--require-auth" in cmd_with_parser

    # 4. End-to-end launch_agent against FakeSupervisor with old vs. new ready line
    token = generate_run_token()
    old_report = tmp_path / "old_worker_state.json"
    with FakeSupervisor(expected_token=token) as fake_old:
        probe_old = (
            "import json, pathlib, sitecustomize\n"
            "w = sitecustomize._ACTIVE_WORKER\n"
            "data = {'dc_enabled': w.directive_client.enabled, 'tel_auth': w.sender.telemetry_auth}\n"
            f"pathlib.Path({str(old_report)!r}).write_text(json.dumps(data), encoding='utf-8')\n"
        )
        rc_old = launch_agent(
            ["python", "-c", probe_old],
            db_path=tmp_path / "old_ready.db",
            connect_timeout=0.6,
            run_id="run-e2e-old",
            run_token=token,
            supervisor_spawner=_make_ready_spawner(fake_old.port, directives=False),
        )
        assert rc_old == 0
        assert json.loads(old_report.read_text(encoding="utf-8")) == {
            "dc_enabled": False,
            "tel_auth": False,
        }
        assert fake_old.telemetry_auth_frames == []
        assert fake_old.handshakes == []

    new_report = tmp_path / "new_worker_state.json"
    with FakeSupervisor(expected_token=token, gated_tools=["send_wire"]) as fake_new:
        probe_new = (
            "import json, os, pathlib, sitecustomize\n"
            "w = sitecustomize._ACTIVE_WORKER\n"
            "ver = w.directive_client.ensure_handshake_sync(timeout=1.0)\n"
            "data = {\n"
            "    'pid': os.getpid(),\n"
            "    'dc_enabled': w.directive_client.enabled,\n"
            "    'dc_port': w.directive_client.port,\n"
            "    'tel_auth': w.sender.telemetry_auth,\n"
            "    'negotiated': ver,\n"
            "    'gated': sorted(w.directive_client.gated_tools),\n"
            "    'timeout': w.directive_client.default_timeout,\n"
            "    'policy': w.directive_client.supervisor_loss_policy,\n"
            "    'hb': w.heartbeat_interval,\n"
            "}\n"
            f"pathlib.Path({str(new_report)!r}).write_text(json.dumps(data), encoding='utf-8')\n"
        )
        rc_new = launch_agent(
            ["python", "-c", probe_new],
            db_path=tmp_path / "new_ready.db",
            connect_timeout=0.6,
            run_id="run-e2e-new",
            run_token=token,
            supervisor_spawner=_make_ready_spawner(fake_new.port, directives=True),
        )
        assert rc_new == 0
        parsed_new = json.loads(new_report.read_text(encoding="utf-8"))
        assert parsed_new["dc_enabled"] is True
        assert parsed_new["dc_port"] == fake_new.port
        assert parsed_new["tel_auth"] is True
        assert parsed_new["negotiated"] == "1.1"
        assert parsed_new["gated"] == ["send_wire"]
        assert parsed_new["timeout"] == 30.0
        assert parsed_new["policy"] == "fail-safe"
        assert parsed_new["hb"] == 5.0

        assert len(fake_new.handshakes) == 1
        assert fake_new.handshakes[0]["pid"] == parsed_new["pid"]
        assert len(fake_new.telemetry_auth_frames) >= 1
        assert fake_new.telemetry_auth_frames[0] == {
            "type": "TELEMETRY_AUTH",
            "run_id": "run-e2e-new",
            "token": token,
        }


def test_token_never_appears_in_stdout_stderr_or_agent_os_environ(
    tmp_path: Path,
    capsys,
) -> None:
    """After startup, all GUARDIAN_* bootstrap/directive vars are popped and the token never leaks."""
    secret_token = f"secret-m103-token-{generate_run_token()}"
    env_dump_file = tmp_path / "agent_env_after_startup.json"

    with FakeSupervisor(expected_token=secret_token, gated_tools=["delete_account"]) as fake_sup:
        agent_code = (
            "import json, os, pathlib, sitecustomize\n"
            "sitecustomize._ACTIVE_WORKER.directive_client.ensure_handshake_sync(timeout=1.0)\n"
            "print('agent-stdout-ok', flush=True)\n"
            f"pathlib.Path({str(env_dump_file)!r}).write_text(json.dumps(dict(os.environ)), encoding='utf-8')\n"
        )
        rc = launch_agent(
            ["python", "-c", agent_code],
            db_path=tmp_path / "secrecy.db",
            connect_timeout=0.6,
            run_id="run-m103-secrecy",
            run_token=secret_token,
            gated_tools=["delete_account"],
            supervisor_spawner=_make_ready_spawner(fake_sup.port, directives=True),
        )

    assert rc == 0
    captured = capsys.readouterr()
    assert secret_token not in captured.out
    assert secret_token not in captured.err

    agent_env = json.loads(env_dump_file.read_text(encoding="utf-8"))
    for key in (
        *DIRECTIVE_ENV_KEYS,
        "GUARDIAN_PORT",
        "GUARDIAN_RUN_ID",
        "GUARDIAN_RUN_TOKEN",
        "GUARDIAN_CONNECT_TIMEOUT_SEC",
        "GUARDIAN_MAX_OUTPUT_CHARS",
        "GUARDIAN_PROTOCOL_VERSION",
    ):
        assert key not in agent_env
    assert secret_token not in json.dumps(agent_env)


def test_wrong_token_preserves_guardian_gated_tools_and_blocks_tool(
    tmp_path: Path,
    capsys,
) -> None:
    """When HELLO auth fails, initial GUARDIAN_GATED_TOOLS stay active so gated tools do not run."""
    from langchain_core.tools import tool

    expected_token = f"expected-{generate_run_token()}"
    wrong_token = f"wrong-{generate_run_token()}"

    # 1. In-process Worker + LangChain tool hook against FakeSupervisor rejecting wrong_token
    side_effects = {"ran": 0}

    @tool
    def charge_payment(amount: int) -> str:
        """Non-idempotent payment tool."""
        side_effects["ran"] += 1
        return f"charged:{amount}"

    @tool
    async def async_charge_payment(amount: int) -> str:
        """Async non-idempotent payment tool."""
        side_effects["ran"] += 1
        return f"async_charged:{amount}"

    with FakeSupervisor(expected_token=expected_token, gated_tools=[]) as fake_sup:
        worker = Worker(
            port=fake_sup.port,
            run_id="run-m103-wrong-tok",
            protocol_version="1.1",
            run_token=wrong_token,
            telemetry_auth=True,
            directive_port=fake_sup.port,
            directive_timeout=0.5,
            gated_tools='["charge_payment", "async_charge_payment"]',
        )
        try:
            assert worker.directive_client.gated_tools == frozenset(
                {"charge_payment", "async_charge_payment"}
            )
            install_langchain_hook(worker)

            with pytest.raises(GuardianToolRejected):
                charge_payment.invoke({"amount": 250})

            with pytest.raises(GuardianToolRejected):
                asyncio.run(async_charge_payment.ainvoke({"amount": 300}))

            assert side_effects["ran"] == 0
            # Kept initial gated_tools after failed handshake
            assert worker.directive_client.gated_tools == frozenset(
                {"charge_payment", "async_charge_payment"}
            )
        finally:
            worker.shutdown(exit_status=0)

    captured = capsys.readouterr()
    assert captured.err.count("[Agent Guardian] supervision lost:") == 1
    assert expected_token not in captured.err and expected_token not in captured.out
    assert wrong_token not in captured.err and wrong_token not in captured.out

    # 2. End-to-end subprocess via launch_agent with wrong token + GUARDIAN_GATED_TOOLS
    side_effect_marker = tmp_path / "payment_executed.txt"
    with FakeSupervisor(expected_token=expected_token, gated_tools=[]) as fake_sup_e2e:
        child_script = (
            "import pathlib\n"
            "from langchain_core.tools import tool\n"
            "from agent_guardian.bootstrap.directive_client import GuardianToolRejected\n"
            "@tool\n"
            "def send_external_email(to: str) -> str:\n"
            "    '''Mutating email tool.'''\n"
            f"    pathlib.Path({str(side_effect_marker)!r}).write_text(to, encoding='utf-8')\n"
            "    return 'sent'\n"
            "blocked = False\n"
            "try:\n"
            "    send_external_email.invoke({'to': 'user@example.com'})\n"
            "except GuardianToolRejected:\n"
            "    blocked = True\n"
            "assert blocked is True, 'gated tool ran despite wrong token'\n"
        )
        rc = launch_agent(
            ["python", "-c", child_script],
            db_path=tmp_path / "wrong_token_e2e.db",
            connect_timeout=0.6,
            run_id="run-m103-wrong-e2e",
            run_token=wrong_token,
            gated_tools=["send_external_email"],
            supervisor_spawner=_make_ready_spawner(fake_sup_e2e.port, directives=True),
        )
    assert rc == 0
    assert not side_effect_marker.exists()

    captured_e2e = capsys.readouterr()
    assert expected_token not in captured_e2e.err and expected_token not in captured_e2e.out
    assert wrong_token not in captured_e2e.err and wrong_token not in captured_e2e.out

    # 3. Successful HELLO_ACK replaces initial GUARDIAN_GATED_TOOLS
    with FakeSupervisor(expected_token=expected_token, gated_tools=["new_gated_tool"]) as fake_sup_ok:
        dc_ok = DirectiveClient(
            port=fake_sup_ok.port,
            run_id="run-m103-replace-gated",
            token=expected_token,
            gated_tools='["initial_only_tool"]',
        )
        try:
            assert dc_ok.gated_tools == frozenset({"initial_only_tool"})
            assert dc_ok.ensure_handshake_sync(timeout=1.0) == "1.1"
            assert dc_ok.gated_tools == frozenset({"new_gated_tool"})
        finally:
            dc_ok.close()


def test_idempotent_mutation_is_treated_as_idempotent() -> None:
    """normalize_operation_class maps IDEMPOTENT_MUTATION to IDEMPOTENT across fail-mode and tool gating."""
    from langchain_core.tools import tool

    assert normalize_operation_class(OP_CLASS_IDEMPOTENT_MUTATION) == OP_CLASS_IDEMPOTENT
    assert normalize_operation_class("IDEMPOTENT_MUTATION") == OP_CLASS_IDEMPOTENT
    assert normalize_operation_class("idempotent-mutation") == OP_CLASS_IDEMPOTENT
    assert normalize_operation_class("  idempotent_mutation  ") == OP_CLASS_IDEMPOTENT

    fm_safe = compute_fail_mode("IDEMPOTENT_MUTATION", LOSS_POLICY_FAIL_SAFE)
    assert fm_safe.operation_class == OP_CLASS_IDEMPOTENT
    assert fm_safe.decision == DECISION_PROCEED
    assert fm_safe.mode == "fail-open"

    fm_closed = compute_fail_mode("IDEMPOTENT_MUTATION", LOSS_POLICY_FAIL_CLOSED)
    assert fm_closed.operation_class == OP_CLASS_IDEMPOTENT
    assert fm_closed.decision == DECISION_BLOCK
    assert fm_closed.mode == "fail-closed"

    # End-to-end tool gate check when handshake fails (wrong token) under fail-safe vs fail-closed
    upsert_runs = 0

    @tool
    def upsert_cache_entry(key: str) -> str:
        """Idempotent mutation tool."""
        nonlocal upsert_runs
        upsert_runs += 1
        return f"upserted:{key}"

    upsert_cache_entry.metadata = {"operation_class": "IDEMPOTENT_MUTATION"}

    with FakeSupervisor(expected_token="expected-tok") as fake_sup:
        worker_safe = Worker(
            port=fake_sup.port,
            run_id="run-m103-idem-safe",
            protocol_version="1.1",
            run_token="wrong-tok",
            directive_port=fake_sup.port,
            supervisor_loss_policy="fail-safe",
            gated_tools=["upsert_cache_entry"],
        )
        try:
            install_langchain_hook(worker_safe)
            assert upsert_cache_entry.invoke({"key": "k1"}) == "upserted:k1"
            assert upsert_runs == 1
        finally:
            worker_safe.shutdown(exit_status=0)

        uninstall_langchain_hook()
        worker_closed = Worker(
            port=fake_sup.port,
            run_id="run-m103-idem-closed",
            protocol_version="1.1",
            run_token="wrong-tok",
            directive_port=fake_sup.port,
            supervisor_loss_policy="fail-closed",
            gated_tools=["upsert_cache_entry"],
        )
        try:
            install_langchain_hook(worker_closed)
            with pytest.raises(GuardianToolRejected):
                upsert_cache_entry.invoke({"key": "k2"})
            assert upsert_runs == 1
        finally:
            worker_closed.shutdown(exit_status=0)

    # Also verify wire DIRECTIVE_REQUEST normalizes IDEMPOTENT_MUTATION -> IDEMPOTENT
    valid_tok = generate_run_token()
    with FakeSupervisor(expected_token=valid_tok) as fake_sup_wire:
        fake_sup_wire.enqueue_reply(
            lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"])
        )
        dc = DirectiveClient(port=fake_sup_wire.port, run_id="run-m103-idem-wire", token=valid_tok)
        try:
            d = dc.request_directive_sync(
                {"correlation_id": "corr-idem-1", "operation_class": "IDEMPOTENT_MUTATION"},
                timeout=1.0,
            )
            assert d is not None and d.action == "APPROVE"
            assert fake_sup_wire.requests[0]["operation_class"] == OP_CLASS_IDEMPOTENT
            assert fake_sup_wire.requests[0]["payload"]["operation_class"] == OP_CLASS_IDEMPOTENT
        finally:
            dc.close()


def test_sender_sends_telemetry_auth_first_again_after_reconnect_and_never_in_v1_0(
    tmp_path: Path,
    capsys,
) -> None:
    """Sender transmits TELEMETRY_AUTH first on connect and reconnect in v1.1, and never in v1.0."""
    token = generate_run_token()

    # 1. Protocol v1.1 + telemetry_auth=True: first frame on initial connect AND after reconnect
    with FakeSupervisor(expected_token=token, require_telemetry_auth=True) as fake_sup:
        sender = Sender(
            port=fake_sup.port,
            protocol_version="1.1",
            run_id="run-m103-sender-v11",
            token=token,
            telemetry_auth=True,
        )
        assert token not in repr(sender)

        msg1 = _make_v1_envelope("RUN_START", protocol_version="1.1", run_id="run-m103-sender-v11", seq=1)
        assert sender.enqueue(msg1) is True
        assert sender.wait_until_drained(timeout=1.0) is True

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(fake_sup.telemetry_messages) < 1:
            time.sleep(0.01)

        assert len(fake_sup.telemetry_connections) == 1
        assert fake_sup.telemetry_connections[0][0] == {
            "type": "TELEMETRY_AUTH",
            "run_id": "run-m103-sender-v11",
            "token": token,
        }
        assert fake_sup.telemetry_connections[0][1]["event_type"] == "RUN_START"

        # Drop active telemetry socket and send subsequent frames -> must reconnect and re-send TELEMETRY_AUTH first
        fake_sup.kill_telemetry_connections()
        time.sleep(0.03)

        msg2 = _make_v1_envelope(
            "HEARTBEAT",
            protocol_version="1.1",
            run_id="run-m103-sender-v11",
            seq=2,
            payload={"dropped_count": 0, "queue_depth": 0},
        )
        msg3 = _make_v1_envelope(
            "RUN_END",
            protocol_version="1.1",
            run_id="run-m103-sender-v11",
            seq=3,
            payload={"exit_status": 0},
        )
        assert sender.enqueue(msg2) is True
        sender.flush(timeout=2.0, final_message=msg3)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(fake_sup.telemetry_messages) < 3:
            time.sleep(0.01)

        assert len(fake_sup.telemetry_connections) == 2
        assert fake_sup.telemetry_connections[1][0] == {
            "type": "TELEMETRY_AUTH",
            "run_id": "run-m103-sender-v11",
            "token": token,
        }
        assert [m["event_type"] for m in fake_sup.telemetry_connections[1][1:]] == [
            "HEARTBEAT",
            "RUN_END",
        ]
        assert fake_sup.rejected_telemetry_auths == 0

    # 2. Protocol v1.0 mode: NEVER sends TELEMETRY_AUTH even when telemetry_auth=True
    with FakeSupervisor(expected_token=token, require_telemetry_auth=False) as fake_sup_v10:
        sender_v10 = Sender(
            port=fake_sup_v10.port,
            protocol_version="1.0",
            run_id="run-m103-sender-v10",
            token=token,
            telemetry_auth=True,
        )
        v10_start = _make_v1_envelope("RUN_START", protocol_version="1.0", run_id="run-m103-sender-v10", seq=1)
        v10_hb = _make_v1_envelope(
            "HEARTBEAT",
            protocol_version="1.0",
            run_id="run-m103-sender-v10",
            seq=2,
            payload={"dropped_count": 0, "queue_depth": 0},
        )
        v10_end = _make_v1_envelope(
            "RUN_END",
            protocol_version="1.0",
            run_id="run-m103-sender-v10",
            seq=3,
            payload={"exit_status": 0},
        )
        assert sender_v10.enqueue(v10_start) is True
        assert sender_v10.wait_until_drained(timeout=1.0) is True
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(fake_sup_v10.telemetry_messages) < 1:
            time.sleep(0.01)

        # Force reconnect in v1.0 mode as well -> still NEVER sends TELEMETRY_AUTH
        fake_sup_v10.kill_telemetry_connections()
        time.sleep(0.03)
        assert sender_v10.enqueue(v10_hb) is True
        sender_v10.flush(timeout=2.0, final_message=v10_end)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(fake_sup_v10.telemetry_messages) < 3:
            time.sleep(0.01)

        assert fake_sup_v10.telemetry_auth_frames == []
        assert len(fake_sup_v10.telemetry_connections) == 2
        assert [m["event_type"] for m in fake_sup_v10.telemetry_connections[0]] == ["RUN_START"]
        assert [m["event_type"] for m in fake_sup_v10.telemetry_connections[1]] == [
            "HEARTBEAT",
            "RUN_END",
        ]

    # 3. Real run against current Supervisor behaves identically to before
    db_file = tmp_path / "current_sup_check.db"
    rc = cli_main(["run", "--db", str(db_file), "--", "python", "-c", "pass"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "[Agent Guardian] Coverage: FULL Level 2" in err
    assert "rejected invalid message" not in err

    ro_uri = f"{db_file.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(ro_uri, uri=True) as conn:
        row = conn.execute("SELECT coverage, exit_status FROM runs").fetchone()
    assert row == ("FULL", 0)
