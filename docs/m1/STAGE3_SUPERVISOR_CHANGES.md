# Stage 3 Supervisor & Database Changes (M1 -> M2 / M4 Integration Specification)

- **Date:** 2026-12-25
- **Author:** Karunathilaka R.V.D. (`245517V` / Member M1)
- **SRS References:** REQ-1.3, REQ-1.4, REQ-4.3 (single Supervisor SQLite writer), REQ-4.4 (schema migrations), SRS 2.1, SRS 3.1.1, SRS 4.1, SRS 5.2.

---

## 1. Overview

In Stage 3, the in-process worker emits a `"1.1"` `BOOTSTRAP_STATUS` lifecycle message immediately after installing protocol and framework hooks (`httpx`, `langchain`, `langgraph`, and future `requests` / `openai` / `langgraph_checkpointer` hooks).

Because **only the Supervisor is permitted to write SQLite** (`REQ-4.3`), the Supervisor persists the hook report and run coverage metadata, while the CLI launcher polls SQLite strictly **read-only** (`file:///...?mode=ro`, `uri=True`) within `connect_timeout` to confirm bootstrap and print the startup coverage banner (`FULL`, `REDUCED`, or `UNAVAILABLE`).

---

## 2. Database Schema & Migration Changes (Owner: M2)

### 2.1 New `run_hooks` Table (`src/agent_guardian/supervisor/db/schema.sql`)

```sql
CREATE TABLE IF NOT EXISTS run_hooks (
    run_id TEXT NOT NULL,
    hook_name TEXT NOT NULL,
    library TEXT NOT NULL,
    version TEXT,
    state TEXT NOT NULL,
    reason TEXT,
    PRIMARY KEY (run_id, hook_name)
);
```

- `version` stores `hook["detected_version"]` from `BOOTSTRAP_STATUS.payload.hooks[*]`.
- `state` is one of `"ACTIVE"`, `"SKIPPED_NOT_INSTALLED"`, `"UNSUPPORTED_VERSION"`, or `"FAILED"`.

### 2.2 New `runs` Columns via Idempotent Migration (`REQ-4.4`)

Added to `CREATE TABLE IF NOT EXISTS runs` and migrated idempotently on pre-existing databases in `init_db()` via `PRAGMA table_info(runs)`:

```sql
ALTER TABLE runs ADD COLUMN supervision_level INTEGER;
ALTER TABLE runs ADD COLUMN coverage TEXT;
```

### 2.3 `update_run(conn, msg)` Branch for `BOOTSTRAP_STATUS` (`database.py`)

When `msg["event_type"] == "BOOTSTRAP_STATUS"`, `update_run()` upserts `runs.supervision_level` and `runs.coverage` and upserts all `payload["hooks"]` entries into `run_hooks` within a single `conn.commit()` transaction so read-only readers never observe partial hook rows.

---

## 3. Supervisor Processor Routing Change (Owner: M4)

In `src/agent_guardian/supervisor/processor.py` (`Processor.process_message`):

```python
# INTEGRATION(M1->M4): route v1.1 BOOTSTRAP_STATUS lifecycle report to update_run (REQ-1.3, REQ-4.3).
if event_type in {"RUN_START", "HEARTBEAT", "RUN_END", "BOOTSTRAP_STATUS"}:
    self.update_run(self._conn, msg)
```

---

## 4. Review Status of Minimal `# INTEGRATION(M1->M2/M4)` Patch

Because M2 and M4 had not yet merged `BOOTSTRAP_STATUS` storage independently, the minimal patch above has been implemented behind `# INTEGRATION(M1->M2)` / `# INTEGRATION(M1->M4)` markers in:

- `src/agent_guardian/supervisor/processor.py`
- `src/agent_guardian/supervisor/db/schema.sql`
- `src/agent_guardian/supervisor/db/database.py`
- `scripts/load_fallback_db.py`
