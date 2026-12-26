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

CREATE TABLE IF NOT EXISTS node_transitions (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    parent_correlation_id TEXT,
    seq INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    graph_run_id TEXT NOT NULL,
    node_name TEXT,
    phase TEXT NOT NULL,
    state_hash TEXT,
    duration_ms INTEGER,
    status TEXT,
    thread_id TEXT,
    checkpoint_id TEXT
);

CREATE TABLE IF NOT EXISTS tool_starts (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    parent_correlation_id TEXT,
    seq INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    operation_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    arguments_preview TEXT NOT NULL,
    arguments_hash TEXT,
    started_at TEXT,
    idempotency_key_hash TEXT,
    is_transport_detail INTEGER NOT NULL
);

