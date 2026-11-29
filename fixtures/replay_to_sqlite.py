"""Replay tagged fixture records into SQLite for UI rehearsal.

Run this utility only while no Supervisor process is active.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Callable


DEFAULT_EVENTS = Path(__file__).with_name("sample_events.jsonl")
DEFAULT_DB = Path(os.environ.get("GUARDIAN_DB_PATH") or Path.home() / ".agent-guardian" / "guardian.db").expanduser().resolve()

FALLBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    last_heartbeat_at TEXT,
    dropped_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    protocol_version TEXT NOT NULL,
    message_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    parent_correlation_id TEXT,
    seq INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    tool_name TEXT,
    provider TEXT NOT NULL,
    arguments_preview TEXT NOT NULL,
    arguments_hash TEXT,
    output_hash TEXT,
    status TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    is_transport_detail INTEGER NOT NULL,
    detection_flags TEXT NOT NULL
);
"""


def _utc_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _fallback_init_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(FALLBACK_SCHEMA)
    conn.commit()
    return conn


def _fallback_insert_event(conn: sqlite3.Connection, event: dict[str, Any]) -> None:
    columns = (
        "protocol_version", "message_id", "run_id", "step_id", "correlation_id",
        "parent_correlation_id", "seq", "event_type", "timestamp", "tool_name",
        "provider", "arguments_preview", "arguments_hash", "output_hash", "status",
        "duration_ms", "is_transport_detail", "detection_flags",
    )
    values = [event[column] for column in columns]
    values[-2] = int(bool(values[-2]))
    values[-1] = json.dumps(values[-1], separators=(",", ":"))
    conn.execute(f"INSERT INTO events ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", values)


def _fallback_update_run(conn: sqlite3.Connection, message: dict[str, Any]) -> None:
    event_type, run_id, timestamp = message["event_type"], message["run_id"], message["timestamp"]
    payload = message["payload"]
    if event_type == "RUN_START":
        conn.execute("INSERT INTO runs(run_id, started_at, last_heartbeat_at) VALUES (?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET started_at=excluded.started_at, ended_at=NULL, last_heartbeat_at=excluded.last_heartbeat_at", (run_id, timestamp, timestamp))
    elif event_type == "HEARTBEAT":
        conn.execute("UPDATE runs SET last_heartbeat_at=?, dropped_count=? WHERE run_id=?", (timestamp, payload["dropped_count"], run_id))
    elif event_type == "RUN_END":
        conn.execute("UPDATE runs SET ended_at=? WHERE run_id=?", (timestamp, run_id))


def _database_api(path: Path) -> tuple[sqlite3.Connection, Callable, Callable, bool]:
    """Return Ayodhya's DB API when installed, otherwise an identical fallback."""
    try:
        from agent_guardian.supervisor.db.database import init_db, insert_event, update_run
        conn = init_db(path)
        return conn, insert_event, update_run, False
    except (ImportError, AttributeError):
        print("WARNING: USING FALLBACK SCHEMA", file=sys.stderr)
        return _fallback_init_db(path), _fallback_insert_event, _fallback_update_run, True


def _load_records(events_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for number, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("record_kind") not in {"run_lifecycle", "stored_event"}:
            raise ValueError(f"line {number}: unknown record_kind")
        records.append(record)
    return records


def _restamp(records: list[dict[str, Any]], now: datetime | None = None) -> list[dict[str, Any]]:
    """Restamp records so normal active runs are fresh and nohb remains stale."""
    now = now or datetime.now(timezone.utc)
    result = json.loads(json.dumps(records))  # small, deliberate deep copy
    positions: dict[str, int] = {}
    for record in result:
        data = record.get("data", record)
        run_id = data["run_id"]
        position = positions.get(run_id, 0)
        positions[run_id] = position + 1
        if run_id == "nohb-001":
            stamp = now - timedelta(seconds=30 if position <= 1 else 10)
        else:
            stamp = now - timedelta(seconds=max(0, 12 - position))
        data["timestamp"] = _utc_timestamp(stamp)
    return result


def reset_database(conn: sqlite3.Connection) -> None:
    """Clear data atomically without replacing the schema."""
    with conn:
        conn.execute("DELETE FROM events")
        conn.execute("DELETE FROM runs")


def run_replay(events_path: Path, db_path: Path, delay: float = 0.05, reset: bool = False, restamp: bool = True, keep_active: str | None = None) -> None:
    """Load fixture records in arrival order, committing each record immediately."""
    db_path = Path(db_path).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    records = _load_records(Path(events_path))
    if restamp:
        records = _restamp(records)
    conn, insert_event, update_run, _fallback = _database_api(db_path)
    try:
        if reset:
            reset_database(conn)
        for record in records:
            if record["record_kind"] == "stored_event":
                insert_event(conn, record["data"])
            elif not (keep_active == record["run_id"] and record["event_type"] == "RUN_END"):
                update_run(conn, record)
            conn.commit()
            if delay:
                time.sleep(delay)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay tagged Agent Guardian fixture records into SQLite.")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--reset", action="store_true")
    restamp_group = parser.add_mutually_exclusive_group()
    restamp_group.add_argument("--restamp", dest="restamp", action="store_true", default=True)
    restamp_group.add_argument("--no-restamp", "--norestamp", dest="restamp", action="store_false")
    parser.add_argument("--keep-active", metavar="RUN_ID")
    args = parser.parse_args(argv)
    run_replay(args.events, args.db, args.delay, args.reset, args.restamp, args.keep_active)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
