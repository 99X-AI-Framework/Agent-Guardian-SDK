"""End-to-end integration tests for CLI Launcher, sitecustomize injection, hooks, and Supervisor DB."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import threading
import time

import pytest

from agent_guardian.cli.main import main as cli_main
from demo.dummy_api.server import create_server as create_dummy_server
from demo.fake_llm_server.server import create_server as create_llm_server


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def local_demo_servers():
    """Run fake OpenAI server and dummy search API server on loopback ephemeral ports."""
    llm_server = create_llm_server("127.0.0.1", 0)
    llm_port = llm_server.server_address[1]

    dummy_server = create_dummy_server("127.0.0.1", 0)
    dummy_port = dummy_server.server_address[1]

    t_llm = threading.Thread(target=llm_server.serve_forever, daemon=True)
    t_dummy = threading.Thread(target=dummy_server.serve_forever, daemon=True)
    t_llm.start()
    t_dummy.start()
    time.sleep(0.05)

    try:
        yield {
            "llm_port": llm_port,
            "dummy_port": dummy_port,
            "llm_base_url": f"http://127.0.0.1:{llm_port}/v1",
            "dummy_base_url": f"http://127.0.0.1:{dummy_port}",
        }
    finally:
        llm_server.shutdown()
        llm_server.server_close()
        dummy_server.shutdown()
        dummy_server.server_close()


def test_cli_launches_demo_agent_end_to_end(tmp_path: Path, local_demo_servers, monkeypatch):
    """Run unmodified demo/demo_agent.py via `agent-guardian run` and verify SQLite rows."""
    db_path = tmp_path / "demo_agent.db"
    monkeypatch.setenv("OPENAI_BASE_URL", local_demo_servers["llm_base_url"])
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-integration-key")
    monkeypatch.setenv("DUMMY_API_URL", local_demo_servers["dummy_base_url"])
    monkeypatch.setenv("DEMO_STEP_DELAY_SEC", "0.05")
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-integration-demo")

    rc = cli_main(
        [
            "run",
            "--db",
            str(db_path),
            "--",
            "python",
            str(ROOT / "demo" / "demo_agent.py"),
        ]
    )
    assert rc == 0

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        run_row = conn.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            ("run-integration-demo",),
        ).fetchone()
        assert run_row is not None
        assert run_row["started_at"] is not None
        assert run_row["ended_at"] is not None
        assert run_row["dropped_count"] == 0

        events = conn.execute(
            "SELECT * FROM events WHERE run_id = ? ORDER BY seq ASC",
            ("run-integration-demo",),
        ).fetchall()
        node_transitions = conn.execute(
            "SELECT * FROM node_transitions WHERE run_id = ? ORDER BY seq ASC",
            ("run-integration-demo",),
        ).fetchall()
        tool_starts = conn.execute(
            "SELECT * FROM tool_starts WHERE run_id = ? ORDER BY seq ASC",
            ("run-integration-demo",),
        ).fetchall()

    # Step 1: 1 canonical SDK LLM_CALL + 1 nested HTTPX transport detail; Step 2: 1 TOOL_EXECUTION + 1 nested HTTPX transport detail
    assert len(events) == 4
    assert [(r["node_name"], r["phase"]) for r in node_transitions] == [
        ("think", "enter"),
        ("think", "exit"),
        ("search", "enter"),
        ("search", "exit"),
        (None, "graph_end"),
    ]
    assert len(tool_starts) == 1
    assert "[REDACTED]" in tool_starts[0]["arguments_preview"]
    assert "sk-secret-integration-key" not in tool_starts[0]["arguments_preview"]

    think_node_corr = node_transitions[0]["correlation_id"]
    search_node_corr = node_transitions[2]["correlation_id"]

    top_llm = next(e for e in events if e["event_type"] == "LLM_CALL" and e["is_transport_detail"] == 0)
    llm_transport = next(
        e for e in events if e["event_type"] == "LLM_CALL" and e["is_transport_detail"] == 1 and e["step_id"] == "step-1"
    )
    tool_exec = next(e for e in events if e["event_type"] == "TOOL_EXECUTION")
    nested_http = next(
        e for e in events if e["event_type"] == "LLM_CALL" and e["is_transport_detail"] == 1 and e["step_id"] == "step-2"
    )

    # Step 1: canonical OpenAI SDK LLM call parented under 'think' node + correlated HTTPX transport detail (REQ-2.2, REQ-2.3, REQ-3.1)
    assert top_llm["step_id"] == "step-1"
    assert top_llm["provider"] == "sdk:openai"
    assert top_llm["parent_correlation_id"] == think_node_corr
    assert top_llm["status"] == "SUCCESS"

    assert llm_transport["step_id"] == "step-1"
    assert llm_transport["parent_correlation_id"] == top_llm["correlation_id"]
    assert llm_transport["arguments_preview"] == f"POST 127.0.0.1:{local_demo_servers['llm_port']} /v1/chat/completions"
    assert llm_transport["status"] == "SUCCESS"

    # Step 2: tool execution parented under 'search' node + nested HTTP transport detail share step-2 and correlation link
    assert tool_exec["step_id"] == "step-2"
    assert tool_exec["tool_name"] == "search_database"
    assert tool_exec["provider"] == "langchain"
    assert tool_exec["parent_correlation_id"] == search_node_corr
    assert tool_starts[0]["correlation_id"] == tool_exec["correlation_id"]
    assert tool_starts[0]["parent_correlation_id"] == search_node_corr
    assert tool_exec["status"] == "SUCCESS"
    assert "[REDACTED]" in tool_exec["arguments_preview"]
    assert "sk-secret-integration-key" not in tool_exec["arguments_preview"]

    assert nested_http["step_id"] == "step-2"
    assert nested_http["parent_correlation_id"] == tool_exec["correlation_id"]
    assert nested_http["arguments_preview"] == f"GET 127.0.0.1:{local_demo_servers['dummy_port']} /search"
    assert nested_http["status"] == "SUCCESS"


def test_cli_launches_loop_agent_and_detects_exact_loop(tmp_path: Path, local_demo_servers, monkeypatch):
    """Run unmodified demo/loop_agent.py via `agent-guardian run` and verify EXACT_LOOP on 3rd tool call."""
    db_path = tmp_path / "loop_agent.db"
    monkeypatch.setenv("DUMMY_API_URL", local_demo_servers["dummy_base_url"])
    monkeypatch.setenv("OPENAI_API_KEY", "sk-loop-secret-key")
    monkeypatch.setenv("DEMO_STEP_DELAY_SEC", "0.05")
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-integration-loop")

    rc = cli_main(
        [
            "run",
            "--db",
            str(db_path),
            "--",
            "python",
            str(ROOT / "demo" / "loop_agent.py"),
        ]
    )
    assert rc == 0

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        run_row = conn.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            ("run-integration-loop",),
        ).fetchone()
        assert run_row is not None
        assert run_row["ended_at"] is not None

        events = conn.execute(
            "SELECT * FROM events WHERE run_id = ? ORDER BY seq ASC",
            ("run-integration-loop",),
        ).fetchall()

    # 3 tool executions + 3 nested HTTP calls = 6 stored events
    assert len(events) == 6
    tool_events = [e for e in events if e["event_type"] == "TOOL_EXECUTION"]
    transport_events = [e for e in events if e["event_type"] == "LLM_CALL"]
    assert len(tool_events) == 3
    assert len(transport_events) == 3

    assert [e["step_id"] for e in tool_events] == ["step-1", "step-2", "step-3"]
    for tool_ev, http_ev in zip(tool_events, transport_events):
        assert http_ev["is_transport_detail"] == 1
        assert http_ev["step_id"] == tool_ev["step_id"]
        assert http_ev["parent_correlation_id"] == tool_ev["correlation_id"]

    flags = [json.loads(e["detection_flags"]) for e in tool_events]
    assert flags == [[], [], ["EXACT_LOOP"]]


def test_cli_records_http_error_and_run_end_on_agent_crash(tmp_path: Path, local_demo_servers, monkeypatch):
    """Verify HTTP 4xx/5xx and unhandled agent crash still persist ERROR event and RUN_END."""
    db_path = tmp_path / "error_agent.db"
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-integration-error")

    bad_url = f"{local_demo_servers['dummy_base_url']}/nonexistent-endpoint"
    crash_script = (
        f"import httpx\n"
        f"resp = httpx.get({bad_url!r})\n"
        f"resp.raise_for_status()\n"
    )

    rc = cli_main(
        [
            "run",
            "--db",
            str(db_path),
            "--",
            "python",
            "-c",
            crash_script,
        ]
    )
    assert rc != 0

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        run_row = conn.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            ("run-integration-error",),
        ).fetchone()
        assert run_row is not None
        assert run_row["started_at"] is not None
        assert run_row["ended_at"] is not None

        events = conn.execute(
            "SELECT * FROM events WHERE run_id = ? ORDER BY seq ASC",
            ("run-integration-error",),
        ).fetchall()

    assert len(events) == 1
    assert events[0]["event_type"] == "LLM_CALL"
    assert events[0]["status"] == "ERROR"
    assert events[0]["arguments_preview"] == f"GET 127.0.0.1:{local_demo_servers['dummy_port']} /nonexistent-endpoint"
