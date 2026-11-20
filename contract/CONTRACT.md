# Agent Guardian Contract Specification (v1.0 Frozen)

This document is the authoritative, frozen v1.0 contract for Agent Guardian.

## 1. General

Agent Guardian distinguishes between two records:

- A **Worker Message** is an ephemeral IPC message emitted by worker hooks and sent to the Supervisor.
- A **Stored Event** is a normalized SQLite `events` row persisted by the Supervisor. Only `LLM_CALL` and `TOOL_EXECUTION` worker messages become stored events.

All timestamps are ISO 8601 UTC strings ending in `Z` or `+00:00`, for example `2026-11-18T10:30:00Z`. The frozen `protocol_version` is exactly the string `"1.0"`.

## 2. Worker Message

Every worker message is a JSON object with these ten required envelope fields:

| Field | Type and requirement |
| --- | --- |
| `protocol_version` | String exactly `"1.0"`. |
| `message_id` | UUID v4 string. |
| `run_id` | Non-empty string, normally from `GUARDIAN_RUN_ID`. |
| `step_id` | `"step-1"`, `"step-2"`, and so on for top-level calls; the parent `step_id` for nested transport; `"step-0"` for lifecycle events. |
| `correlation_id` | Non-empty UUID v4 string on **all five** event types. |
| `parent_correlation_id` | String or `null`. |
| `seq` | Integer greater than or equal to `1`, monotonic per run. |
| `event_type` | One of `RUN_START`, `RUN_END`, `HEARTBEAT`, `LLM_CALL`, or `TOOL_EXECUTION`. |
| `timestamp` | ISO 8601 UTC string ending in `Z` or `+00:00`. |
| `payload` | Object whose fields are defined by `event_type`. |

### Payloads

| Event type | Payload |
| --- | --- |
| `RUN_START` | `{}` |
| `RUN_END` | `{}` or `{ "exit_status": <integer> }` |
| `HEARTBEAT` | `{ "dropped_count": <integer>, "queue_depth": <integer> }` |
| `TOOL_EXECUTION` | `{ "tool_name": <string>, "provider": <string>, "arguments": <object>, "output_sample": <string>, "status": "SUCCESS" | "ERROR", "duration_ms": <integer>, "is_transport_detail": <boolean> }` |
| `LLM_CALL` | `{ "tool_name": null, "provider": "openrouter" | "openai" | "local" | "httpx", "arguments": { "method": <string>, "host": <string>, "path": <string> }, "output_sample": "", "status": "SUCCESS" | "ERROR", "duration_ms": <integer>, "is_transport_detail": <boolean> }` |

Version 1.0 retains the five-value `event_type` enum. Therefore all `httpx` traffic, including nested `dummy_api` calls, is emitted as `event_type: "LLM_CALL"` with `is_transport_detail: true`. The UI renders nested rows as **HTTP TRANSPORT DETAIL**, never **LLM_CALL**.

## 3. Stored Event

Only `LLM_CALL` and `TOOL_EXECUTION` messages are stored in SQLite table `events`. The stored event copies the worker envelope fields and adds normalized values as follows:

| Column | Requirement |
| --- | --- |
| `row_id` | `INTEGER PRIMARY KEY AUTOINCREMENT`; streaming cursor. |
| `protocol_version`, `message_id`, `run_id`, `step_id`, `correlation_id`, `parent_correlation_id`, `seq`, `event_type`, `timestamp` | Copied envelope fields. |
| `tool_name` | String for `TOOL_EXECUTION`; `null` for `LLM_CALL`. |
| `provider` | String. |
| `arguments_preview` | Redacted string of at most 200 characters: `METHOD host path` for `LLM_CALL`, compact JSON for `TOOL_EXECUTION`. |
| `arguments_hash` | SHA-256 hexadecimal digest for `TOOL_EXECUTION`; `null` for `LLM_CALL`. |
| `output_hash` | SHA-256 hexadecimal digest for `TOOL_EXECUTION`; `null` for `LLM_CALL`. |
| `status` | `SUCCESS` or `ERROR`. |
| `duration_ms` | Integer. |
| `is_transport_detail` | Boolean in JSON; `0` or `1` in SQLite. |
| `detection_flags` | Array such as `["EXACT_LOOP"]` or `[]`; stored as JSON text in SQLite. |

```sql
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
```

## 4. Runs Table and Health Rule

The Supervisor maintains one lifecycle row per run:

```sql
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    last_heartbeat_at TEXT,
    dropped_count INTEGER NOT NULL DEFAULT 0
);
```

A run is active when `ended_at IS NULL`. Its computed `healthy` value is `true` only when it is active and `now - last_heartbeat_at < 15 seconds`. An active run with a missing heartbeat or an elapsed time of 15 seconds or more is unhealthy (`false`). An ended run has `healthy: null`.

`HEARTBEAT` messages never enter `events`; they update `runs.last_heartbeat_at` and `runs.dropped_count`.

## 5. Backend API Specification

The backend is Node.js with Express, bound only to `127.0.0.1:8765` by default. `API_PORT` overrides the port. It opens SQLite read-only; the default database is `~/.agent-guardian/guardian.db` after expanding `~`.

CORS is restricted to the comma-separated `UI_ORIGINS` allowlist, which defaults to `http://localhost:3000,http://127.0.0.1:3000`. The allowlist must never be `"*"`.

| Route | Behaviour |
| --- | --- |
| `GET /api/health` | Returns backend and read-only database health. |
| `GET /api/runs` | Returns runs and their computed status and health. |
| `GET /api/stream?run_id=<run_id>&backfill=200` | SSE stream for a run. Events use `id: <row_id>` and `data: <JSON>`. |

`/api/stream` resumes from `Last-Event-ID` or the `after` query parameter. A resume cursor skips backfill. If the database is reset and the stream cursor no longer exists, the backend emits exactly:

```text
id: 0
event: reset
data: {}

```

## 6. Interface Agreements and Documented Refinements

IPC uses a 4-byte big-endian unsigned length prefix followed by UTF-8 JSON. A message is at most 1 MiB. TCP binds only to `127.0.0.1`.

`IngestServer` enqueues raw `msg_bytes`. Exactly one processing thread runs `Processor.process_message(msg_bytes)` and holds the SQLite connection and detection windows internally, matching Demo Guide Phase 0. It is the sole live writer.

The Supervisor entry point is:

```text
python -m agent_guardian.supervisor.main --port 0 --db PATH
```

Using port `0` is a refinement over a pre-picked port: it eliminates the TOCTOU port race. Once listening, standard output prints only `GUARDIAN_READY port=<port>`; all logs go to standard error. The Supervisor exits one second after `RUN_END`.

The five Python APIs are `init_db(path)`, `normalize(raw)`, `detect(event, window)`, `insert_event(conn, event)`, and `update_run(conn, msg)`. `insert_event` explicitly accepts `conn`, refining the Demo Guide's one-argument sketch. An `EXACT_LOOP` flag is emitted for the third consecutive identical tool execution. Key- and regular-expression-based redaction replaces sensitive values with `[REDACTED]`.
