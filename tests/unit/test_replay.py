"""Unit tests for fixtures/replay_to_sqlite.py and sample_events.jsonl."""

import json
from pathlib import Path
import sqlite3
import pytest

from fixtures.replay_to_sqlite import run_replay, main


SDK_ROOT = Path(__file__).resolve().parent.parent.parent
EVENTS_FILE = SDK_ROOT / "fixtures" / "sample_events.jsonl"


def test_sample_events_row_count():
    assert EVENTS_FILE.exists(), f"File {EVENTS_FILE} does not exist"
    with open(EVENTS_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    assert len(lines) == 21, f"Expected 21 records in sample_events.jsonl, got {len(lines)}"


def test_in_memory_replay(tmp_path):
    db_path = tmp_path / "test_replay.db"
    run_replay(EVENTS_FILE, db_path, delay=0, reset=False)

    conn = sqlite3.connect(str(db_path))
    try:
        # Verify runs
        cur = conn.cursor()
        cur.execute("SELECT run_id, started_at, ended_at, last_heartbeat_at FROM runs ORDER BY run_id")
        runs = cur.fetchall()
        assert len(runs) == 3
        run_ids = {r[0] for r in runs}
        assert run_ids == {"normal-001", "loop-001", "nohb-001"}

        # Check ended_at for normal-001 and loop-001 vs nohb-001
        run_dict = {r[0]: r for r in runs}
        assert run_dict["normal-001"][2] is not None  # ended_at set
        assert run_dict["loop-001"][2] is not None    # ended_at set
        assert run_dict["nohb-001"][2] is None        # ended_at is null

        # Verify events table
        cur.execute("SELECT row_id, run_id, event_type, tool_name, detection_flags FROM events ORDER BY row_id")
        events = cur.fetchall()
        assert len(events) == 10  # 3 from normal-001 + 3 from loop-001 + 4 from nohb-001

        # Verify EXACT_LOOP detection flag on 3rd tool execution of loop-001
        loop_events = [e for e in events if e[1] == "loop-001"]
        assert len(loop_events) == 3
        third_loop_event = loop_events[2]
        flags = json.loads(third_loop_event[4])
        assert "EXACT_LOOP" in flags
    finally:
        conn.close()


def test_reset_flag(tmp_path):
    db_path = tmp_path / "test_reset.db"

    # First run without reset
    run_replay(EVENTS_FILE, db_path, delay=0, reset=False)
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM events")
    count_before = cur.fetchone()[0]
    conn.close()
    assert count_before == 10

    # Second run with reset=True
    run_replay(EVENTS_FILE, db_path, delay=0, reset=True)
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM events")
    count_after = cur.fetchone()[0]
    conn.close()
    assert count_after == 10, "Reset flag should clear before inserting, preventing duplicates"


def test_cli_execution(tmp_path):
    db_path = tmp_path / "test_cli.db"
    main([
        "--events", str(EVENTS_FILE),
        "--db", str(db_path),
        "--delay", "0",
        "--reset",
    ])
    assert db_path.exists()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM runs")
    runs_count = cur.fetchone()[0]
    conn.close()
    assert runs_count == 3
