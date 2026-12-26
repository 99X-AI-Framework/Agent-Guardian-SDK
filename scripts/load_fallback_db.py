"""Transactionally restore a saved fallback snapshot into the live SQLite WAL database.

Emergency / rehearsal tool: run ONLY while no Supervisor process is active so SQLite
remains strictly single-writer. Never unlinks or overwrites the live .db file while
Express holds a read-only handle; omitting row_id forces AUTOINCREMENT strictly upward
so Express detects the vanished prior cursor and emits `id: 0` + `event: reset`.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from contextlib import suppress
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_guardian.supervisor.db.database import init_db

DEFAULT_SRC = REPO_ROOT / "data" / "fallback_demo.db"

RUN_COLUMNS = (
    "run_id",
    "started_at",
    "ended_at",
    "last_heartbeat_at",
    "dropped_count",
    "exit_status",
    "supervision_level",
    "coverage",
    "unsupported_transports",
)

EVENT_COLUMNS = (
    "protocol_version",
    "message_id",
    "run_id",
    "step_id",
    "correlation_id",
    "parent_correlation_id",
    "seq",
    "event_type",
    "timestamp",
    "tool_name",
    "provider",
    "arguments_preview",
    "arguments_hash",
    "output_hash",
    "status",
    "duration_ms",
    "is_transport_detail",
    "detection_flags",
)


def resolve_db_path(raw: str | Path | None = None) -> Path:
    candidate = raw or os.environ.get("GUARDIAN_DB_PATH") or (Path.home() / ".agent-guardian" / "guardian.db")
    return Path(candidate).expanduser().resolve()


def load_fallback_db(target_db: Path, backup_db: Path) -> tuple[int, int]:
    """Restore runs and events transactionally from backup_db into target_db."""
    target = Path(target_db).expanduser().resolve()
    backup = Path(backup_db).expanduser().resolve()

    if not backup.is_file():
        raise FileNotFoundError(f"Fallback database does not exist: {backup}")

    # Ensure target DB and schema exist in WAL mode before attaching backup.
    bootstrap_conn = init_db(target)
    bootstrap_conn.close()

    # Use isolation_level=None for explicit BEGIN IMMEDIATE / COMMIT / ATTACH / DETACH.
    conn = sqlite3.connect(str(target), isolation_level=None)
    attached = False
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("ATTACH DATABASE ? AS fb", (str(backup),))
        attached = True

        # INTEGRATION(M1->M2): copy common runs columns so older 5-column fallback snapshots restore cleanly (REQ-4.4).
        fb_run_cols = {
            row[1] for row in conn.execute("PRAGMA fb.table_info(runs)").fetchall()
        }
        run_columns_to_copy = [col for col in RUN_COLUMNS if col in fb_run_cols]
        run_col_list = ", ".join(run_columns_to_copy)

        fb_event_cols = {
            row[1] for row in conn.execute("PRAGMA fb.table_info(events)").fetchall()
        }
        columns_to_copy = [col for col in EVENT_COLUMNS if col in fb_event_cols]
        if not columns_to_copy:
            raise RuntimeError("Fallback database has no compatible columns in 'events' table")
        col_list = ", ".join(columns_to_copy)

        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM events")
            conn.execute("DELETE FROM node_transitions")
            conn.execute("DELETE FROM tool_starts")
            conn.execute("DELETE FROM run_hooks")
            conn.execute("DELETE FROM runs")
            conn.execute(
                f"INSERT INTO runs ({run_col_list}) SELECT {run_col_list} FROM fb.runs"
            )
            fb_tables = {
                row[0]
                for row in conn.execute("SELECT name FROM fb.sqlite_master WHERE type='table'").fetchall()
            }
            if "run_hooks" in fb_tables:
                conn.execute(
                    "INSERT INTO run_hooks (run_id, hook_name, library, version, state, reason) "
                    "SELECT run_id, hook_name, library, version, state, reason FROM fb.run_hooks"
                )
            conn.execute(
                f"INSERT INTO events ({col_list}) SELECT {col_list} FROM fb.events ORDER BY row_id ASC"
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        runs_count = int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        events_count = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])

        conn.execute("DETACH DATABASE fb")
        attached = False
        conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        return runs_count, events_count
    finally:
        if attached:
            with suppress(sqlite3.Error):
                conn.execute("DETACH DATABASE fb")
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transactionally restore data/fallback_demo.db into the live SQLite WAL database."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Target live SQLite DB path (default: GUARDIAN_DB_PATH or ~/.agent-guardian/guardian.db).",
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=DEFAULT_SRC,
        help=f"Source fallback backup DB path (default: {DEFAULT_SRC}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    target = resolve_db_path(args.db)
    try:
        runs_count, events_count = load_fallback_db(target, args.src)
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"ERROR: Failed to load fallback database: {exc}", file=sys.stderr, flush=True)
        return 1

    print(
        f"Restored fallback database into {target}: {runs_count} runs, {events_count} events",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
