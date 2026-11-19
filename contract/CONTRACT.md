# Agent Guardian — System Contract Specification (v1.0 Frozen)

This document is the authoritative and frozen contract for communication and data persistence across the Agent Guardian ecosystem. All components (Worker, Supervisor, Backend API, and Console UI) strictly adhere to this specification.

---

## 1. General Principles

* **Separation of Concerns:** 
  * **Worker Message:** Ephemeral IPC message emitted by the agent process hooks over a local TCP socket to the Supervisor.
  * **Stored Event:** Persisted SQLite database row in the `events` table, created exclusively by the Supervisor's single processing thread.
* **Timestamp Standard:** Strict ISO 8601 UTC with offset zero, ending with `Z` (or `+00:00`), e.g., `2026-11-18T10:30:00Z`.
* **Contract Version:** `1.0` (Frozen).

---

## 2. Worker Message Specification (Envelope & Payloads)

Each IPC message sent over TCP consists of a top-level JSON object with **10 required envelope fields**:

| Field | Type | Description |
| :--- | :--- | :--- |
| `protocol_version` | `string` | Must be exactly `"1.0"`. |
| `message_id` | `string` | UUID v4 uniquely identifying the message. |
| `run_id` | `string` | Agent execution run identifier (typically from `GUARDIAN_RUN_ID`). |
| `step_id` | `string` | Counter or label tracking the agent's logical execution step (e.g. `"step-1"` or `"1"`). |
| `correlation_id` | `string` | Unique identifier linking request/response or related activities. |
| `parent_correlation_id` | `string` or `null` | `null` for top-level events, or string correlation ID for nested transport calls. |
| `seq` | `integer` | Strictly positive monotonic sequence number (`seq >= 1`). |
| `event_type` | `string` | One of: `RUN_START`, `RUN_END`, `HEARTBEAT`, `LLM_CALL`, `TOOL_EXECUTION`. |
| `timestamp` | `string` | ISO 8601 UTC timestamp ending in `Z` or `+00:00`. |
| `payload` | `object` | Type-specific payload dictionary as specified below. |

### Payloads by `event_type`

#### 1. `RUN_START`
Emitted when the supervised agent process starts.
* **Payload:** `{}` (empty object).

#### 2. `RUN_END`
Emitted when the supervised agent process finishes.
* **Payload:**
  * `exit_status` (`integer`, optional): Exit code of the agent process (e.g. `0` for success).

#### 3. `HEARTBEAT`
Periodic health beacon emitted by the worker (default every 5s). Never stored in the `events` table; used to update the `runs` table.
* **Payload:**
  * `dropped_count` (`integer`, required): Count of dropped messages on the worker side.
  * `queue_depth` (`integer`, required): Current backlog depth of the worker queue.

#### 4. `TOOL_EXECUTION`
Emitted when an agent invokes a tool or function.
* **Payload:**
  * `tool_name` (`string`, required): Name of the invoked tool (e.g. `"search_database"`).
  * `provider` (`string`, required): Provider or runtime framework (e.g. `"langchain"`, `"custom"`).
  * `arguments` (`object`, required): Dictionary of input arguments passed to the tool.
  * `output_sample` (`string`, required): Sample or truncated string representation of tool output.
  * `status` (`string`, required): Either `"SUCCESS"` or `"ERROR"`.
  * `duration_ms` (`integer`, required): Execution latency in milliseconds (`>= 0`).
  * `is_transport_detail` (`boolean`, required): `true` if this is low-level HTTP/transport detail; `false` if high-level agent action.

#### 5. `LLM_CALL`
Emitted when an LLM completion or chat endpoint is called.
* **Payload:** Same fields as `TOOL_EXECUTION`, except:
  * `tool_name` (`null`, required): Must be strictly `null` (None).

---

## 3. Stored Event Specification (Table: `events`)

Stored events represent processed execution entries written to the SQLite database.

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
    arguments_hash TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    is_transport_detail INTEGER NOT NULL,
    detection_flags TEXT NOT NULL
);
```

* `row_id`: Strictly autoincrementing integer, acts as cursor for SSE streaming.
* Copied envelope fields: `protocol_version`, `message_id`, `run_id`, `step_id`, `correlation_id`, `parent_correlation_id`, `seq`, `event_type`, `timestamp`.
* `arguments_preview`: Truncated JSON string of arguments, capped at 200 characters.
* `arguments_hash`: SHA-256 hex digest of normalized, canonical JSON arguments.
* `output_hash`: SHA-256 hex digest of `output_sample`.
* `detection_flags`: JSON array encoded as string, e.g. `["EXACT_LOOP"]` or `[]`.

---

## 4. Runs Table & Health Rules

The `runs` table tracks lifecycle state and health beacons per agent run:

```sql
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    last_heartbeat_at TEXT,
    dropped_count INTEGER DEFAULT 0
);
```

### Health Determination Rule
* A run is **active** if `ended_at IS NULL`.
* **Health computation:**
  * If `ended_at IS NOT NULL`: `healthy = null` (run is complete/ended).
  * If active and `(current_utc_time - last_heartbeat_at) < 15 seconds`: `healthy = true` (healthy).
  * If active and `(current_utc_time - last_heartbeat_at) >= 15 seconds`: `healthy = false` (unhealthy/stale, missing 3 consecutive 5-second heartbeats).
* **Important:** `HEARTBEAT` messages are **never** stored in the `events` table. They update `runs.last_heartbeat_at` and `runs.dropped_count` only.

---

## 5. API Specification (Backend Service)

The Backend API service binds to `127.0.0.1:8765` and connects to SQLite in **read-only** mode (`mode=ro`).
* **CORS:** Restricted strictly to `http://localhost:3000` (`UI_ORIGIN`). Never `*`.

### Endpoints

#### 1. `GET /api/health`
* Response: `{"ok": true, "db": true}`

#### 2. `GET /api/runs`
* Returns a JSON list of runs sorted newest first (`started_at DESC`).
* Response structure:
  ```json
  [
    {
      "run_id": "run-001",
      "started_at": "2026-11-18T10:30:00Z",
      "ended_at": null,
      "last_heartbeat_at": "2026-11-18T10:30:10Z",
      "dropped_count": 0,
      "status": "active",
      "healthy": true
    }
  ]
  ```

#### 3. `GET /api/stream?run_id=<run_id>&backfill=200`
* Delivers real-time Server-Sent Events (SSE).
* On connection, sends the last `backfill` events for the run in ascending `row_id` order.
* Every 1 second, queries new rows where `row_id > cursor`.
* Format:
  ```text
  id: <row_id>
  data: {"row_id": 1, ... "detection_flags": ["EXACT_LOOP"]}

  ```
* Supports resuming via `Last-Event-ID` HTTP header or `?after=<row_id>` query param.
* Sends `: keepalive` comment every 15 seconds if idle.

---

## 6. Interface & Operational Agreements

1. **IPC Framing:** 
   * Local TCP socket bound to `127.0.0.1`.
   * Messages are framed with a **4-byte big-endian unsigned length prefix** (`struct.pack('>I', len(payload))`), followed by UTF-8 encoded JSON.
   * Maximum message size is strictly capped at **1 MiB (1,048,576 bytes)**.
2. **Supervisor CLI:**
   * Entry: `python -m agent_guardian.supervisor.main --port <PORT> --db <PATH> [--exit-on-run-end]`
   * Prints `GUARDIAN_READY port=<port>` to standard output as soon as the TCP socket is bound and listening.
   * On receiving `RUN_END` and draining the queue, supervisor waits 1 second and exits cleanly.
3. **Database Write Isolation:**
   * SQLite database is opened with WAL mode (`PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;`).
   * Exactly **one processing thread** in the Supervisor creates the SQLite write connection and writes rows. Connection handlers and Backend API never write.
4. **Resilience (Fault Tolerance):**
   * Malformed JSON or schema-violating messages are counted, logged, and dropped without crashing the Supervisor daemon.
5. **Detection Rule (Exact Loop):**
   * An exact loop is flagged (`detection_flags: ["EXACT_LOOP"]`) on the 3rd consecutive identical tool execution where tool name and argument hashes match across the rolling window.
6. **Redaction:**
   * Sensitive API keys and tokens in payloads must be masked with `[REDACTED]`.
