from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"


def init_db(path: str | Path) -> sqlite3.Connection:
    path_str = str(path)
    if path_str != ":memory:":
        db_path = Path(path).expanduser().resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
    else:
        conn = sqlite3.connect(":memory:")

    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    # INTEGRATION(M1->M2): ensure runs.exit_status, runs.supervision_level, and runs.coverage exist on pre-existing DBs (REQ-1.3, REQ-1.4, REQ-1.8, REQ-4.4).
    run_cols = {row[1] for row in conn.execute("PRAGMA table_info(runs);").fetchall()}
    if "exit_status" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN exit_status INTEGER;")
    if "supervision_level" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN supervision_level INTEGER;")
    if "coverage" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN coverage TEXT;")
    conn.commit()
    return conn


def insert_event(conn: sqlite3.Connection, event: dict[str, Any]) -> int:
    detection_flags = event.get("detection_flags", [])
    if isinstance(detection_flags, (list, tuple, dict)):
        detection_flags_text = json.dumps(detection_flags, separators=(",", ":"))
    else:
        detection_flags_text = str(detection_flags)

    is_transport = 1 if event.get("is_transport_detail") else 0

    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO events (
            protocol_version, message_id, run_id, step_id, correlation_id,
            parent_correlation_id, seq, event_type, timestamp, tool_name,
            provider, arguments_preview, arguments_hash, output_hash,
            status, duration_ms, is_transport_detail, detection_flags
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event["protocol_version"],
            event["message_id"],
            event["run_id"],
            event["step_id"],
            event["correlation_id"],
            event.get("parent_correlation_id"),
            event["seq"],
            event["event_type"],
            event["timestamp"],
            event.get("tool_name"),
            event["provider"],
            event["arguments_preview"],
            event.get("arguments_hash"),
            event.get("output_hash"),
            event["status"],
            event["duration_ms"],
            is_transport,
            detection_flags_text,
        ),
    )
    conn.commit()
    return cursor.lastrowid  # type: ignore[return-value]


def update_run(conn: sqlite3.Connection, msg: dict[str, Any]) -> None:
    event_type = msg["event_type"]
    run_id = msg["run_id"]
    timestamp = msg["timestamp"]
    payload = msg.get("payload") or {}

    if event_type == "RUN_START":
        conn.execute(
            """
            INSERT OR IGNORE INTO runs (run_id, started_at, last_heartbeat_at, dropped_count)
            VALUES (?, ?, ?, 0)
            """,
            (run_id, timestamp, timestamp),
        )
    elif event_type == "HEARTBEAT":
        dropped_count = payload.get("dropped_count", 0)
        conn.execute(
            """
            INSERT INTO runs (run_id, started_at, last_heartbeat_at, dropped_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                last_heartbeat_at = excluded.last_heartbeat_at,
                dropped_count = excluded.dropped_count
            """,
            (run_id, timestamp, timestamp, dropped_count),
        )
    elif event_type == "BOOTSTRAP_STATUS":
        # INTEGRATION(M1->M2/M4): persist worker hook report and declared supervision level/coverage via single Supervisor writer (REQ-1.3, REQ-1.4, REQ-4.3).
        raw_level = payload.get("supervision_level")
        level = raw_level if isinstance(raw_level, int) and not isinstance(raw_level, bool) else None
        raw_cov = payload.get("coverage")
        coverage = str(raw_cov) if isinstance(raw_cov, str) and raw_cov else None
        conn.execute(
            """
            INSERT INTO runs (run_id, started_at, last_heartbeat_at, dropped_count, supervision_level, coverage)
            VALUES (?, ?, ?, 0, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                supervision_level = COALESCE(excluded.supervision_level, runs.supervision_level),
                coverage = COALESCE(excluded.coverage, runs.coverage)
            """,
            (run_id, timestamp, timestamp, level, coverage),
        )
        for item in payload.get("hooks") or []:
            if not isinstance(item, dict):
                continue
            conn.execute(
                """
                INSERT INTO run_hooks (run_id, hook_name, library, version, state, reason)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, hook_name) DO UPDATE SET
                    library = excluded.library,
                    version = excluded.version,
                    state = excluded.state,
                    reason = excluded.reason
                """,
                (
                    run_id,
                    item.get("hook_name"),
                    item.get("library"),
                    item.get("detected_version"),
                    item.get("state"),
                    item.get("reason"),
                ),
            )
    elif event_type == "RUN_END":
        # INTEGRATION(M1->M2): persist integer RUN_END exit_status via single Supervisor DB writer (REQ-1.8, REQ-4.3).
        raw_exit = payload.get("exit_status")
        exit_status = raw_exit if isinstance(raw_exit, int) and not isinstance(raw_exit, bool) else None
        conn.execute(
            """
            INSERT INTO runs (run_id, started_at, ended_at, last_heartbeat_at, dropped_count, exit_status)
            VALUES (?, ?, ?, ?, 0, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                ended_at = excluded.ended_at,
                exit_status = COALESCE(excluded.exit_status, runs.exit_status)
            """,
            (run_id, timestamp, timestamp, timestamp, exit_status),
        )
    conn.commit()

