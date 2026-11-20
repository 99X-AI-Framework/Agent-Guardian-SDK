"""Temporary Supervisor implementations matching the frozen v1.0 contract."""

from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, ended_at TEXT,
    last_heartbeat_at TEXT, dropped_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT, protocol_version TEXT NOT NULL,
    message_id TEXT NOT NULL UNIQUE, run_id TEXT NOT NULL, step_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL, parent_correlation_id TEXT, seq INTEGER NOT NULL,
    event_type TEXT NOT NULL, timestamp TEXT NOT NULL, tool_name TEXT,
    provider TEXT NOT NULL, arguments_preview TEXT NOT NULL, arguments_hash TEXT,
    output_hash TEXT, status TEXT NOT NULL, duration_ms INTEGER NOT NULL,
    is_transport_detail INTEGER NOT NULL, detection_flags TEXT NOT NULL
);
"""
SECRET = re.compile(r"(api[_-]?key|token|secret|password)", re.IGNORECASE)
SECRET_VALUE = re.compile(r"(?i)(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]{8,}|(?:api[_-]?key|token|secret|password)\s*[:=]\s*[^\s,}\]]+)")


def init_db(path: str | Path) -> sqlite3.Connection:
    db_path = Path(path).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: "[REDACTED]" if SECRET.search(key) else _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return SECRET_VALUE.sub("[REDACTED]", value)
    return value


def normalize(raw: dict[str, Any]) -> dict[str, Any]:
    payload = raw["payload"]
    is_llm = raw["event_type"] == "LLM_CALL"
    arguments = _redact(payload["arguments"])
    if is_llm:
        preview = "{} {} {}".format(arguments["method"], arguments["host"], arguments["path"])
        arguments_hash = output_hash = None
    else:
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        preview = canonical[:200]
        arguments_hash = hashlib.sha256(canonical.encode()).hexdigest()
        output_hash = hashlib.sha256(_redact(payload["output_sample"]).encode()).hexdigest()
    return {**{key: raw[key] for key in ("protocol_version", "message_id", "run_id", "step_id", "correlation_id", "parent_correlation_id", "seq", "event_type", "timestamp")}, "tool_name": payload["tool_name"], "provider": payload["provider"], "arguments_preview": preview[:200], "arguments_hash": arguments_hash, "output_hash": output_hash, "status": payload["status"], "duration_ms": payload["duration_ms"], "is_transport_detail": payload["is_transport_detail"], "detection_flags": []}


def detect(event: dict[str, Any], window: deque) -> dict[str, Any]:
    """Flag the third consecutive matching high-level tool execution."""
    if event["event_type"] == "TOOL_EXECUTION" and not event["is_transport_detail"]:
        recent = list(window)[-2:]
        if len(recent) == 2 and all(item["tool_name"] == event["tool_name"] and item["arguments_hash"] == event["arguments_hash"] for item in recent):
            event["detection_flags"] = ["EXACT_LOOP"]
    return event


def insert_event(conn: sqlite3.Connection, event: dict[str, Any]) -> None:
    columns = tuple(event)
    values = [event[column] for column in columns]
    values[columns.index("is_transport_detail")] = int(bool(event["is_transport_detail"]))
    values[columns.index("detection_flags")] = json.dumps(event["detection_flags"], separators=(",", ":"))
    conn.execute(f"INSERT INTO events ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", values)
    conn.commit()


def update_run(conn: sqlite3.Connection, msg: dict[str, Any]) -> None:
    event_type, run_id, timestamp, payload = msg["event_type"], msg["run_id"], msg["timestamp"], msg["payload"]
    if event_type == "RUN_START":
        conn.execute("INSERT INTO runs(run_id,started_at,last_heartbeat_at) VALUES(?,?,?) ON CONFLICT(run_id) DO UPDATE SET started_at=excluded.started_at,ended_at=NULL,last_heartbeat_at=excluded.last_heartbeat_at", (run_id, timestamp, timestamp))
    elif event_type == "HEARTBEAT":
        conn.execute("UPDATE runs SET last_heartbeat_at=?,dropped_count=? WHERE run_id=?", (timestamp, payload["dropped_count"], run_id))
    elif event_type == "RUN_END":
        conn.execute("UPDATE runs SET ended_at=? WHERE run_id=?", (timestamp, run_id))
    conn.commit()
