# Agent Guardian SDK

Agent Guardian supervises Python AI agents externally: the application code does not import or call Agent Guardian directly. Workers emit local IPC messages, a Supervisor validates and persists them, and a separate read-only backend serves the Operator Console.

This repository currently contains the SDK scaffold, frozen v1.0 contract, contract validation, and demo/rehearsal fixtures. The live Supervisor, worker injection hooks, and backend API are implemented in later project parts.

## Architecture

```text
Unmodified Python agent
        │ worker hooks (loopback TCP, framed JSON)
        ▼
Supervisor (single SQLite writer)
        │ SQLite WAL database
        ▼
Read-only Node/Express backend ──► Next.js Operator Console
```

All live servers must bind to `127.0.0.1`. The IPC port (`GUARDIAN_PORT`) and HTTP API port (`API_PORT`) are separate.

## What is available now

- `contract/CONTRACT.md` — frozen Agent Guardian v1.0 contract.
- `contract/worker_message.schema.json` — Draft 2020-12 schema for the five worker event types.
- `contract/stored_event.schema.json` — Draft 2020-12 schema for normalized SQLite events.
- `contract/examples/` — valid examples for every worker event type plus a stored event.
- `src/agent_guardian/contract.py` — stdlib-only worker-message validator.
- `fixtures/make_sample_events.py` — creates the 21-record tagged replay fixture.
- `fixtures/replay_to_sqlite.py` — rehearsal-only SQLite loader; do not run while a Supervisor is writing the database.
- `tests/unit/test_contract.py` and `tests/unit/test_replay.py` — contract and replay coverage.

## Contract highlights

Every worker message has ten envelope fields: `protocol_version`, `message_id`, `run_id`, `step_id`, `correlation_id`, `parent_correlation_id`, `seq`, `event_type`, `timestamp`, and `payload`.

The event types are `RUN_START`, `RUN_END`, `HEARTBEAT`, `LLM_CALL`, and `TOOL_EXECUTION`.

- `HEARTBEAT` updates run health but is never stored in `events`.
- Only `LLM_CALL` and `TOOL_EXECUTION` become stored events.
- Timestamps are ISO 8601 UTC and end in `Z` or `+00:00`.
- Secrets are redacted as `[REDACTED]` before storage or display.
- The third consecutive identical tool execution is marked `EXACT_LOOP`.

Read [the full contract](contract/CONTRACT.md) before implementing any component that produces, validates, stores, or reads these records.

## Setup

Python 3.11 or newer is required.

```powershell
py -m pip install -e ".[test]"
```

For demo-agent dependencies:

```powershell
py -m pip install -e ".[demo]"
```

## Validate worker messages

`validate_worker_message()` returns an empty list for a valid decoded JSON message, otherwise a list of human-readable violations.

```python
from agent_guardian.contract import validate_worker_message

errors = validate_worker_message(message)
if errors:
    print(errors)
```

## Generate and replay sample data

Generate the tagged fixture (exactly 21 lines across `normal-001`, `loop-001`, and `nohb-001`):

```powershell
py fixtures/make_sample_events.py
```

Replay it into a local database for UI rehearsal. Ensure no Supervisor process is active first.

```powershell
py fixtures/replay_to_sqlite.py --reset --delay 0
```

Useful replay options:

- `--db PATH` — database destination; defaults to `~/.agent-guardian/guardian.db` or `GUARDIAN_DB_PATH`.
- `--restamp` / `--norestamp` — restamping is on by default. It keeps normal fixture timestamps fresh and pins `nohb-001`'s heartbeat 30 seconds in the past.
- `--keep-active normal-001` — omits that run's `RUN_END`, useful for testing an active healthy run.
- `--reset` — clears `events` and `runs` transactionally before replay.

## Tests

After installation, run:

```powershell
py -m pytest tests/unit/test_contract.py tests/unit/test_replay.py
```

If running directly from the checkout without installing the package, set the source path first:

```powershell
$env:PYTHONPATH = "src"
py -m pytest tests/unit/test_contract.py
```

## Repository layout

```text
contract/                         Frozen contract, schemas, and examples
demo/                             Future demo agent and fake-service sources
fixtures/                         Tagged replay data and rehearsal utilities
scripts/                          Project scripts
src/agent_guardian/               SDK package
  bootstrap/                      Future external worker injection assets
  cli/                            Future command-line entry point
  supervisor/                     Future ingestion, normalization, detection, DB code
tests/unit/                       Unit tests
tests/integration/                Integration tests
tests/e2e/                        End-to-end tests
```
