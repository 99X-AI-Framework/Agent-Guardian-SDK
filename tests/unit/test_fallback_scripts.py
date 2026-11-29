"""Unit tests for scripts/save_fallback_db.py, scripts/load_fallback_db.py, and scripts/start_all.py helpers."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from fixtures.replay_to_sqlite import run_replay
from scripts.load_fallback_db import load_fallback_db
from scripts.save_fallback_db import save_fallback_db
from scripts.start_all import prepare_database


ROOT = Path(__file__).resolve().parents[2]
EVENTS = ROOT / "fixtures" / "sample_events.jsonl"


def test_save_and_transactional_load_fallback_db_advances_row_ids(tmp_path: Path):
    live_db = tmp_path / "live.db"
    fallback_db = tmp_path / "fallback_demo.db"

    # Seed live DB with 11 events across 3 runs
    run_replay(EVENTS, live_db, delay=0, restamp=True)

    # Save self-contained backup
    saved = save_fallback_db(live_db, fallback_db)
    assert saved.is_file()

    # Keep a read-only handle open (simulating Express Backend API)
    ro_conn = sqlite3.connect(f"file:{live_db}?mode=ro", uri=True)
    try:
        before_max_row = ro_conn.execute("SELECT MAX(row_id) FROM events").fetchone()[0]
        assert before_max_row == 11

        # Restore live via transaction without unlinking live_db
        runs_count, events_count = load_fallback_db(live_db, fallback_db)
        assert runs_count == 3
        assert events_count == 11

        # Verify read-only Express-like handle sees strictly higher row_ids (> prior max)
        after_min_row, after_max_row = ro_conn.execute(
            "SELECT MIN(row_id), MAX(row_id) FROM events"
        ).fetchone()
        assert after_min_row > before_max_row
        assert after_max_row == before_max_row + 11
    finally:
        ro_conn.close()


def test_prepare_database_reset_clears_stale_rows(tmp_path: Path):
    db_path = tmp_path / "start_all.db"
    run_replay(EVENTS, db_path, delay=0, restamp=True)

    prepare_database(db_path, reset_db=True)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        assert conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"
