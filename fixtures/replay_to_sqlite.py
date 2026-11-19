"""Replay sample events into SQLite database.

CLI utility to populate SQLite with pre-recorded or synthetic events
for UI testing and backend verification.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time


DEFAULT_EVENTS = Path(__file__).resolve().parent / "sample_events.jsonl"
DEFAULT_DB = Path("agent_guardian.db")

FALLBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    last_heartbeat_at TEXT,
    dropped_count INTEGER DEFAULT 0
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
    arguments_hash TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    is_transport_detail INTEGER NOT NULL,
    detection_flags TEXT NOT NULL
);
"""


def init_database(conn: sqlite3.Connection):
    """Initialize database schema, using supervisor module if available or fallback."""
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")

    initialized = False
    try:
        from agent_guardian.supervisor.stubs import init_db_schema  # type: ignore
        init_db_schema(conn)
        initialized = True
    except (ImportError, AttributeError):
        pass

    if not initialized:
        print("WARNING: USING TEMPORARY SCHEMA", file=sys.stderr)
        conn.executescript(FALLBACK_SCHEMA)
    conn.commit()


def reset_database(conn: sqlite3.Connection):
    """Clear runs and events tables."""
    conn.execute("DROP TABLE IF EXISTS events;")
    conn.execute("DROP TABLE IF EXISTS runs;")
    init_database(conn)


def replay_event(conn: sqlite3.Connection, msg: dict):
    """Process a single event and insert into runs or events table."""
    event_type = msg.get("event_type")
    run_id = msg.get("run_id")
    ts = msg.get("timestamp")
    payload = msg.get("payload", {})

    if event_type == "RUN_START":
        conn.execute(
            """
            INSERT INTO runs (run_id, started_at, last_heartbeat_at, dropped_count)
            VALUES (?, ?, ?, 0)
            ON CONFLICT(run_id) DO UPDATE SET started_at=excluded.started_at, last_heartbeat_at=excluded.last_heartbeat_at
            """,
            (run_id, ts, ts),
        )

    elif event_type == "HEARTBEAT":
        dropped = payload.get("dropped_count", 0)
        conn.execute(
            """
            UPDATE runs
            SET last_heartbeat_at = ?, dropped_count = dropped_count + ?
            WHERE run_id = ?
            """,
            (ts, dropped, run_id),
        )

    elif event_type == "RUN_END":
        conn.execute(
            """
            UPDATE runs
            SET ended_at = ?
            WHERE run_id = ?
            """,
            (ts, run_id),
        )

    elif event_type in ("TOOL_EXECUTION", "LLM_CALL"):
        tool_name = payload.get("tool_name")
        provider = payload.get("provider", "")
        args = payload.get("arguments", {})
        args_str = json.dumps(args, sort_keys=True)
        args_preview = args_str[:200]
        args_hash = hashlib.sha256(args_str.encode("utf-8")).hexdigest()

        output_sample = payload.get("output_sample", "")
        output_hash = hashlib.sha256(output_sample.encode("utf-8")).hexdigest()

        status = payload.get("status", "SUCCESS")
        duration_ms = payload.get("duration_ms", 0)
        is_transport_detail = 1 if payload.get("is_transport_detail") else 0

        detection_flags = msg.get("detection_flags", payload.get("detection_flags", []))
        detection_flags_str = json.dumps(detection_flags)

        conn.execute(
            """
            INSERT INTO events (
                protocol_version, message_id, run_id, step_id,
                correlation_id, parent_correlation_id, seq, event_type,
                timestamp, tool_name, provider, arguments_preview,
                arguments_hash, output_hash, status, duration_ms,
                is_transport_detail, detection_flags
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg.get("protocol_version", "1.0"),
                msg.get("message_id"),
                run_id,
                msg.get("step_id"),
                msg.get("correlation_id"),
                msg.get("parent_correlation_id"),
                msg.get("seq"),
                event_type,
                ts,
                tool_name,
                provider,
                args_preview,
                args_hash,
                output_hash,
                status,
                duration_ms,
                is_transport_detail,
                detection_flags_str,
            ),
        )

    conn.commit()


def run_replay(events_path: Path, db_path: Path, delay: float = 0.05, reset: bool = False):
    """Replay events from a jsonl file into SQLite."""
    conn = sqlite3.connect(str(db_path))
    try:
        if reset:
            reset_database(conn)
        else:
            init_database(conn)

        with open(events_path, "r", encoding="utf-8") as f:
            count = 0
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                replay_event(conn, record)
                count += 1
                if delay > 0:
                    time.sleep(delay)
            print(f"Successfully replayed {count} events into {db_path}")
    finally:
        conn.close()


def main(args=None):
    parser = argparse.ArgumentParser(description="Replay events JSONL into SQLite.")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS, help="Path to events JSONL file")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to SQLite DB file")
    parser.add_argument("--delay", type=float, default=0.05, help="Delay between events in seconds")
    parser.add_argument("--reset", action="store_true", help="Reset/drop tables before replay")

    parsed = parser.parse_args(args)
    run_replay(parsed.events, parsed.db, parsed.delay, parsed.reset)


if __name__ == "__main__":
    main()
