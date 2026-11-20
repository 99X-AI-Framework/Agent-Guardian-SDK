"""Tests for the standalone SQLite rehearsal utility."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from fixtures.replay_to_sqlite import main, run_replay


ROOT = Path(__file__).resolve().parents[2]
EVENTS = ROOT / "fixtures" / "sample_events.jsonl"


def test_sample_has_21_valid_tagged_lines():
    rows = [json.loads(line) for line in EVENTS.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 21
    assert {row["record_kind"] for row in rows} == {"run_lifecycle", "stored_event"}
    assert all(("data" in row) if row["record_kind"] == "stored_event" else {"event_type", "run_id", "timestamp", "payload"} <= row.keys() for row in rows)


def test_replay_populates_runs_and_events(tmp_path):
    db = tmp_path / "guardian.db"
    run_replay(EVENTS, db, delay=0, restamp=False)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 11
        assert conn.execute("SELECT ended_at FROM runs WHERE run_id='nohb-001'").fetchone()[0] is None


def test_restamp_makes_nohb_stale(tmp_path):
    db = tmp_path / "guardian.db"
    before = datetime.now(timezone.utc)
    run_replay(EVENTS, db, delay=0, restamp=True)
    with sqlite3.connect(db) as conn:
        value = conn.execute("SELECT last_heartbeat_at FROM runs WHERE run_id='nohb-001'").fetchone()[0]
        normal = conn.execute("SELECT last_heartbeat_at FROM runs WHERE run_id='normal-001'").fetchone()[0]
    stale = datetime.fromisoformat(value.replace("Z", "+00:00"))
    fresh = datetime.fromisoformat(normal.replace("Z", "+00:00"))
    assert 29 <= (before - stale).total_seconds() <= 32
    assert abs((datetime.now(timezone.utc) - fresh).total_seconds()) < 15


def test_keep_active_omits_run_end(tmp_path):
    db = tmp_path / "guardian.db"
    run_replay(EVENTS, db, delay=0, restamp=True, keep_active="normal-001")
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT ended_at FROM runs WHERE run_id='normal-001'").fetchone()[0] is None


def test_reset_clears_old_rows(tmp_path):
    db = tmp_path / "guardian.db"
    run_replay(EVENTS, db, delay=0, restamp=False)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO runs(run_id, started_at) VALUES ('old-run', '2026-01-01T00:00:00Z')")
        conn.commit()
    run_replay(EVENTS, db, delay=0, reset=True, restamp=True)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE run_id='old-run'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 11


def test_cli_exits_zero(tmp_path):
    assert main(["--events", str(EVENTS), "--db", str(tmp_path / "guardian.db"), "--delay", "0", "--reset"]) == 0
