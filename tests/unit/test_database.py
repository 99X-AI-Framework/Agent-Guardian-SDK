from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from agent_guardian.supervisor.db.database import init_db, insert_event, update_run


def test_init_db_file_wal_mode_and_busy_timeout(tmp_path: Path):
    db_file = tmp_path / "test_wal.db"
    conn = init_db(db_file)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"
        timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert timeout == 5000

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "events" in tables
        assert "runs" in tables

        indices = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_events_run_row" in indices
    finally:
        conn.close()


def test_init_db_memory():
    conn = init_db(":memory:")
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "events" in tables
        assert "runs" in tables
    finally:
        conn.close()


def test_insert_event_and_live_read(tmp_path: Path):
    db_file = tmp_path / "events.db"
    conn = init_db(db_file)
    try:
        event1 = {
            "protocol_version": "1.0",
            "message_id": "msg-001",
            "run_id": "run-001",
            "step_id": "step-1",
            "correlation_id": "corr-001",
            "parent_correlation_id": None,
            "seq": 1,
            "event_type": "TOOL_EXECUTION",
            "timestamp": "2026-11-20T10:00:00Z",
            "tool_name": "calc",
            "provider": "local",
            "arguments_preview": '{"x":1}',
            "arguments_hash": "a" * 64,
            "output_hash": "b" * 64,
            "status": "SUCCESS",
            "duration_ms": 10,
            "is_transport_detail": False,
            "detection_flags": ["EXACT_LOOP"],
        }
        row_id1 = insert_event(conn, event1)
        assert row_id1 == 1

        event2 = {
            "protocol_version": "1.0",
            "message_id": "msg-002",
            "run_id": "run-001",
            "step_id": "step-2",
            "correlation_id": "corr-002",
            "parent_correlation_id": "corr-001",
            "seq": 2,
            "event_type": "LLM_CALL",
            "timestamp": "2026-11-20T10:00:01Z",
            "tool_name": None,
            "provider": "openai",
            "arguments_preview": "POST api.openai.com /v1/chat/completions",
            "arguments_hash": None,
            "output_hash": None,
            "status": "SUCCESS",
            "duration_ms": 250,
            "is_transport_detail": True,
            "detection_flags": [],
        }
        row_id2 = insert_event(conn, event2)
        assert row_id2 == 2

        # Verify live read from an independent read-only connection
        reader_conn = sqlite3.connect(str(db_file))
        try:
            rows = reader_conn.execute(
                "SELECT row_id, message_id, is_transport_detail, detection_flags FROM events ORDER BY row_id"
            ).fetchall()
            assert len(rows) == 2
            assert rows[0] == (1, "msg-001", 0, '["EXACT_LOOP"]')
            assert rows[1] == (2, "msg-002", 1, "[]")
        finally:
            reader_conn.close()
    finally:
        conn.close()


def test_update_run_lifecycle_and_idempotence(tmp_path: Path):
    db_file = tmp_path / "runs.db"
    conn = init_db(db_file)
    try:
        # 1. RUN_START
        start_msg = {
            "event_type": "RUN_START",
            "run_id": "run-A",
            "timestamp": "2026-11-20T10:00:00Z",
            "payload": {},
        }
        update_run(conn, start_msg)
        row = conn.execute(
            "SELECT run_id, started_at, ended_at, last_heartbeat_at, dropped_count FROM runs WHERE run_id='run-A'"
        ).fetchone()
        assert row == ("run-A", "2026-11-20T10:00:00Z", None, "2026-11-20T10:00:00Z", 0)

        # 2. Duplicate RUN_START (must not overwrite started_at)
        dup_start = {
            "event_type": "RUN_START",
            "run_id": "run-A",
            "timestamp": "2026-11-20T10:05:00Z",
            "payload": {},
        }
        update_run(conn, dup_start)
        row = conn.execute("SELECT started_at FROM runs WHERE run_id='run-A'").fetchone()
        assert row[0] == "2026-11-20T10:00:00Z"

        # 3. HEARTBEAT
        hb_msg = {
            "event_type": "HEARTBEAT",
            "run_id": "run-A",
            "timestamp": "2026-11-20T10:01:00Z",
            "payload": {"dropped_count": 5, "queue_depth": 1},
        }
        update_run(conn, hb_msg)
        row = conn.execute(
            "SELECT last_heartbeat_at, dropped_count FROM runs WHERE run_id='run-A'"
        ).fetchone()
        assert row == ("2026-11-20T10:01:00Z", 5)

        # 4. RUN_END
        end_msg = {
            "event_type": "RUN_END",
            "run_id": "run-A",
            "timestamp": "2026-11-20T10:02:00Z",
            "payload": {"exit_status": 0},
        }
        update_run(conn, end_msg)
        row = conn.execute("SELECT ended_at FROM runs WHERE run_id='run-A'").fetchone()
        assert row[0] == "2026-11-20T10:02:00Z"

        # 5. Out-of-order HEARTBEAT before RUN_START
        hb_ooo = {
            "event_type": "HEARTBEAT",
            "run_id": "run-B",
            "timestamp": "2026-11-20T10:01:00Z",
            "payload": {"dropped_count": 2, "queue_depth": 0},
        }
        update_run(conn, hb_ooo)
        row_b = conn.execute(
            "SELECT run_id, dropped_count FROM runs WHERE run_id='run-B'"
        ).fetchone()
        assert row_b == ("run-B", 2)

        # Later RUN_START for run-B does not fail
        update_run(
            conn,
            {
                "event_type": "RUN_START",
                "run_id": "run-B",
                "timestamp": "2026-11-20T10:00:00Z",
                "payload": {},
            },
        )
        row_b2 = conn.execute(
            "SELECT run_id, dropped_count FROM runs WHERE run_id='run-B'"
        ).fetchone()
        assert row_b2 == ("run-B", 2)

        # 6. Out-of-order RUN_END before RUN_START
        end_ooo = {
            "event_type": "RUN_END",
            "run_id": "run-C",
            "timestamp": "2026-11-20T10:02:00Z",
            "payload": {},
        }
        update_run(conn, end_ooo)
        row_c = conn.execute(
            "SELECT run_id, ended_at FROM runs WHERE run_id='run-C'"
        ).fetchone()
        assert row_c == ("run-C", "2026-11-20T10:02:00Z")
    finally:
        conn.close()


def test_processor_integration_with_real_implementations(tmp_path: Path):
    import uuid

    from agent_guardian.supervisor.detection.detector import detect
    from agent_guardian.supervisor.normaliser.normalise import normalize
    from agent_guardian.supervisor.processor import Processor

    db_path = tmp_path / "processor.db"
    processor = Processor(
        normalize, detect, insert_event, update_run, init_db, str(db_path)
    )
    processor._conn = init_db(db_path)
    try:
        # Send RUN_START
        msg_start = {
            "protocol_version": "1.0",
            "message_id": str(uuid.uuid4()),
            "run_id": "run-p1",
            "step_id": "step-0",
            "correlation_id": str(uuid.uuid4()),
            "parent_correlation_id": None,
            "seq": 1,
            "event_type": "RUN_START",
            "timestamp": "2026-11-20T10:00:00Z",
            "payload": {},
        }
        processor.process_message(json.dumps(msg_start).encode())

        # Send 3 identical TOOL_EXECUTION messages
        for seq in range(2, 5):
            msg_tool = {
                "protocol_version": "1.0",
                "message_id": str(uuid.uuid4()),
                "run_id": "run-p1",
                "step_id": f"step-{seq}",
                "correlation_id": str(uuid.uuid4()),
                "parent_correlation_id": None,
                "seq": seq,
                "event_type": "TOOL_EXECUTION",
                "timestamp": "2026-11-20T10:00:01Z",
                "payload": {
                    "tool_name": "calc",
                    "provider": "langchain",
                    "arguments": {"x": 10},
                    "output_sample": "42",
                    "status": "SUCCESS",
                    "duration_ms": 15,
                    "is_transport_detail": False,
                },
            }
            processor.process_message(json.dumps(msg_tool).encode())

        # Send RUN_END
        msg_end = {
            "protocol_version": "1.0",
            "message_id": str(uuid.uuid4()),
            "run_id": "run-p1",
            "step_id": "step-0",
            "correlation_id": str(uuid.uuid4()),
            "parent_correlation_id": None,
            "seq": 5,
            "event_type": "RUN_END",
            "timestamp": "2026-11-20T10:00:02Z",
            "payload": {"exit_status": 0},
        }
        processor.process_message(json.dumps(msg_end).encode())

        with sqlite3.connect(db_path) as conn:
            runs = conn.execute(
                "SELECT run_id, started_at, ended_at FROM runs"
            ).fetchall()
            assert len(runs) == 1
            assert runs[0] == (
                "run-p1",
                "2026-11-20T10:00:00Z",
                "2026-11-20T10:00:02Z",
            )

            events = conn.execute(
                "SELECT seq, detection_flags FROM events ORDER BY row_id"
            ).fetchall()
            assert len(events) == 3
            assert json.loads(events[0][1]) == []
            assert json.loads(events[1][1]) == []
            assert json.loads(events[2][1]) == ["EXACT_LOOP"]
    finally:
        processor._conn.close()
