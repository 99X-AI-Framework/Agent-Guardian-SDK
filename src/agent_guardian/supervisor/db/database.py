"""The sole-writer SQLite primitives used by the Supervisor processor."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any


SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def init_db(path: str | Path) -> sqlite3.Connection:
    """Open and initialize WAL on the Supervisor's single writer connection."""
    db_path = Path(path).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    return conn


def insert_event(conn: sqlite3.Connection, event: dict[str, Any]) -> None:
    """Persist one normalized event; callers must be the Processor only."""
    columns = tuple(event)
    values = [event[column] for column in columns]
    values[columns.index("is_transport_detail")] = int(bool(event["is_transport_detail"]))
    values[columns.index("detection_flags")] = json.dumps(event["detection_flags"], separators=(",", ":"))
    conn.execute(f"INSERT INTO events ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", values)
    conn.commit()


def update_run(conn: sqlite3.Connection, msg: dict[str, Any]) -> None:
    """Apply a valid lifecycle message to the runs table."""
    event_type, run_id, timestamp, payload = msg["event_type"], msg["run_id"], msg["timestamp"], msg["payload"]
    if event_type == "RUN_START":
        conn.execute("INSERT INTO runs(run_id,started_at,last_heartbeat_at) VALUES(?,?,?) ON CONFLICT(run_id) DO UPDATE SET started_at=excluded.started_at,ended_at=NULL,last_heartbeat_at=excluded.last_heartbeat_at", (run_id, timestamp, timestamp))
    elif event_type == "HEARTBEAT":
        conn.execute("UPDATE runs SET last_heartbeat_at=?,dropped_count=? WHERE run_id=?", (timestamp, payload["dropped_count"], run_id))
    elif event_type == "RUN_END":
        conn.execute("UPDATE runs SET ended_at=? WHERE run_id=?", (timestamp, run_id))
    conn.commit()
