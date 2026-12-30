# Agent Guardian Worker-Message Contract v1.1 Proposal (M1 -> M2 / M3 / M4 Sign-Off)

- **Date:** 2026-12-25
- **Author:** Karunathilaka R.V.D. (`245517V` / Member M1)
- **SRS References:** SRS 2.5 (schemas frozen early), SRS 4.3 (shared data limited to versioned event/directive schemas), REQ-1.3, REQ-1.4, REQ-1.5, REQ-2.1..REQ-2.4, REQ-3.1..REQ-3.6, REQ-5.2, REQ-5.5, REQ-10.5.
- **Status:** Implemented in `contract/worker_message.v1_1.schema.json`, `src/agent_guardian/contract.py`, and `src/agent_guardian/bootstrap/worker.py` (defaulting to `"1.0"` until Supervisor `"1.1"` support is merged).

---

## 1. Motivation

The frozen `"1.0"` contract only permits `RUN_START`, `RUN_END`, `HEARTBEAT`, `LLM_CALL`, and `TOOL_EXECUTION`, restricts `LLM_CALL.provider` to `{"openrouter", "openai", "local", "httpx"}`, forces `LLM_CALL.output_sample == ""`, and restricts `LLM_CALL.arguments` to `{method, host, path}`. To deliver M1's remaining SRS requirements without breaking `"1.0"` compatibility (`REQ-10.5`), protocol `"1.1"` introduces an **additive** schema dispatched on `protocol_version`.

---

## 2. Summary of Protocol `"1.1"` Additions

### 2.1 Unchanged Envelope (10 Fields)
All `"1.1"` messages retain the exact 10 envelope fields of `"1.0"`, with `"protocol_version": "1.1"` and `additionalProperties: false`.

### 2.2 New Event Types (M1-Owned)
1. **`BOOTSTRAP_STATUS`** *(Stages 3, 4, 12 — REQ-1.3, REQ-1.4, REQ-1.5, REQ-3.6)*:
   - `supervision_level`: `0 | 1 | 2 | 3`
   - `hooks`: array of `{hook_name, library, detected_version, state, reason}` where `state` is in `{"ACTIVE", "SKIPPED_NOT_INSTALLED", "UNSUPPORTED_VERSION", "FAILED"}`
   - Optional: `coverage` (`"FULL" | "REDUCED" | "UNAVAILABLE" | null`), `checkpointer_detected` (`bool`), `unsupported_transports` (`string[]`)
2. **`TOOL_START`** *(Stages 8, 10 — REQ-3.2, REQ-3.3, REQ-5.11)*:
   - Required: `operation_id` (`string`), `tool_name` (`string`), `provider` (`string`), `arguments` (`object`)
   - Optional: `started_at` (ISO 8601 UTC `string | null`), `idempotency_key` (`string | null`), `is_transport_detail` (`bool`)
3. **`NODE_TRANSITION`** *(Stages 8, 12 — REQ-3.1, REQ-6.5, REQ-9.4)*:
   - Required: `graph_run_id` (`string`), `node_name` (`string`, or `null` when `phase == "graph_end"`), `phase` (`"enter" | "exit" | "graph_end"`), `state_hash` (`string | null`), `duration_ms` (`int >= 0 | null`), `status` (`"SUCCESS" | "ERROR"` on `exit`/`graph_end`; `"IN_PROGRESS" | null` allowed on `enter`)
   - Optional: `thread_id` (`string | null`), `checkpoint_id` (`string | null`)

### 2.3 Reserved Event Names for Stage 9 (`TODO(M3/M4)`)
- **`DIRECTIVE_REQUEST`** and **`DIRECTIVE`** are reserved in `RESERVED_DIRECTIVE_EVENT_TYPES` (`src/agent_guardian/contract.py`) for M3 (recovery/policy directive semantics) and M4 (bidirectional IPC channel). They remain rejected by `validate_worker_message()` until Stage 9 finalizes their payload schemas.

### 2.4 Additive Extensions to Existing Payloads in `"1.1"`
- **`LLM_CALL`:**
  - `provider` extended with `"requests"` and `"sdk:<name>"` (`^sdk:[A-Za-z0-9_.-]+$`).
  - `output_sample` may be non-empty up to `4096` chars (further truncated in-worker to `GUARDIAN_MAX_OUTPUT_CHARS`, default `500`). For canonical direct HTTP calls whose path does not end in `/chat/completions`, `/completions`, `/responses`, or `/embeddings`, `output_sample` carries redacted text or JSON response content only when already materialized in memory (streaming responses are never read and non-text/non-JSON content types are skipped).
  - `arguments` requires `{method, host, path}` strings for HTTP calls (`httpx`/`requests`) while allowing SDK metadata objects when `transport == "sdk"` or `provider` starts with `"sdk:"`. For canonical direct non-LLM HTTP calls (paths not ending in `/chat/completions`, `/completions`, `/responses`, or `/embeddings`), `arguments` also carries:
    - `request_fingerprint` (`string`): 64-char SHA-256 hex digest of HTTP method, canonical URL with sorted query parameters, and up to the first 1 MiB of materialized request body bytes.
    - `request_preview` (`string`): secret-redacted preview of at most `200` characters built from the sorted query string and compact JSON body (when JSON), reusing `redaction.py` secret keys and never including headers or cookies.
  - Optional fields: `transport` (`"httpx" | "requests" | "sdk"`), `http_status` (`int 100..599 | null`), `error_class` (`string | null`), `retry_after` (`string | null`), `idempotency_key_present` (`bool`), `model` (`string | null`), `canonical_owner` (`bool`), `token_usage` (`object | null`).
- **`TOOL_EXECUTION`:** optional `operation_id` (`string | null`) and `idempotency_key` (`string | null`).
- **`HEARTBEAT`:** optional `inflight_requests` (`int >= 0`) and `oldest_inflight_ms` (`int >= 0 | null`) for Stage 6 hang diagnosis.
- **`RUN_END`:** optional `unsupported_transports` (`string[]`) for Stage 4 late-import detection.

---

## 3. Exact Integration Changes Required from M2 and M4

> **Note:** Neither M2's modules nor M4's Supervisor processor were modified in Stage 2. `Worker` defaults `GUARDIAN_PROTOCOL_VERSION` to `"1.0"` until the changes below are agreed and merged.

### 3.1 Required Changes for M4 (`Supervisor Processor`, `IPC Transport`, `Backend API`)

1. **`src/agent_guardian/supervisor/processor.py` (`Processor.process_message`):**
   - `validate_worker_message(msg)` already accepts both `"1.0"` and `"1.1"`.
   - Update event routing in `process_message()`:
     - Route `BOOTSTRAP_STATUS` to M2's `update_run()` / `insert_run_hooks()` (do **not** pass `BOOTSTRAP_STATUS` to `normalize()` / `insert_event()`).
     - Route `TOOL_START` and `NODE_TRANSITION`: normalize and persist (or update run progress / FSM state) **without** appending `TOOL_START` or `NODE_TRANSITION` to the `EXACT_LOOP` post-call `TOOL_EXECUTION` sliding window (`self._windows[run_id]`), preserving `REQ-3.4` single-logical-operation loop counting.
     - Exclude non-canonical HTTP transport details (`canonical_owner is False` or `is_transport_detail is True`) from triggering duplicate recovery evaluations (`REQ-2.4`).
2. **`src/agent_guardian/supervisor/tcp_server.py` (Stage 9 — REQ-5.4, REQ-5.5):**
   - Add per-run token authentication (`GUARDIAN_RUN_TOKEN`) and version negotiation handshake (`HELLO` -> choose `"1.1"` when supported by both sides, fallback `"1.0"`).
   - Add bidirectional directive response framing on the accepted worker socket for `DIRECTIVE_REQUEST` -> `DIRECTIVE`.
3. **`Agent-Guardian-Backend/app/server.js` (Stage 13 — SRS 4.1):**
   - Expose read-only `GET /api/runs/:run_id/compatibility` reading `runs.supervision_level`, `runs.coverage`, `runs.unsupported_transports`, and `run_hooks`.

### 3.2 Required Changes for M2 (`Normaliser`, `Stored Event Schema`, `SQLite DB`)

1. **`contract/stored_event.schema.json`:**
   - Change `"protocol_version": {"const": "1.0"}` to `{"enum": ["1.0", "1.1"]}`.
   - Extend `event_type` (or add dedicated schemas) if `TOOL_START` and `NODE_TRANSITION` are persisted in `events`.
2. **`src/agent_guardian/supervisor/normaliser/normalise.py`:**
   - For `LLM_CALL` v1.1: redact non-empty `output_sample`, compute `arguments_hash` / `output_hash` when `canonical_owner` / SDK payload is present (or keep `None` for raw transport rows), and pass through optional v1.1 metadata (`transport`, `http_status`, `error_class`, `retry_after`, `idempotency_key_present`, `model`, `canonical_owner`). Note: `hashing.make_arguments_preview()` already falls back cleanly to sorted JSON when `arguments` does not contain `{method, host, path}`.
   - For `TOOL_EXECUTION` v1.1: pass through optional `operation_id` and `idempotency_key` (redacting `idempotency_key` value if stored in previews; only presence/hash is needed).
   - Add normalization branches for `TOOL_START` and `NODE_TRANSITION` (note `NODE_TRANSITION` carries `state_hash` rather than raw `arguments`/`output_sample`).
3. **`src/agent_guardian/supervisor/db/schema.sql` & `database.py` (with idempotent `REQ-4.4` migrations in `init_db()`):**
   - Add `run_hooks` table: `(run_id TEXT, hook_name TEXT, library TEXT, detected_version TEXT, state TEXT, reason TEXT, PRIMARY KEY (run_id, hook_name))`.
   - Add columns to `runs`: `supervision_level INTEGER`, `coverage TEXT`, `unsupported_transports TEXT` (JSON array).
   - Update `update_run(conn, msg)` to persist `BOOTSTRAP_STATUS` and `RUN_END.unsupported_transports`.
   - Add nullable v1.1 columns (or `metadata_json TEXT`) on `events` for `transport`, `http_status`, `error_class`, `retry_after`, `idempotency_key_present`, `model`, `canonical_owner`, `operation_id`.
