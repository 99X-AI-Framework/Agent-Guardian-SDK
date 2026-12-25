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

CREATE INDEX IF NOT EXISTS idx_events_run_row ON events (run_id, row_id);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    last_heartbeat_at TEXT,
    dropped_count INTEGER NOT NULL DEFAULT 0,
    exit_status INTEGER,
    supervision_level INTEGER,
    coverage TEXT,
    unsupported_transports TEXT
);

CREATE TABLE IF NOT EXISTS run_hooks (
    run_id TEXT NOT NULL,
    hook_name TEXT NOT NULL,
    library TEXT NOT NULL,
    version TEXT,
    state TEXT NOT NULL,
    reason TEXT,
    PRIMARY KEY (run_id, hook_name)
);

