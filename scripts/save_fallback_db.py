"""Save a self-contained SQLite fallback demo snapshot using sqlite3.Connection.backup()."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "fallback_demo.db"


def resolve_db_path(raw: str | Path | None = None) -> Path:
    candidate = raw or os.environ.get("GUARDIAN_DB_PATH") or (Path.home() / ".agent-guardian" / "guardian.db")
    return Path(candidate).expanduser().resolve()


def save_fallback_db(source_db: Path, backup_db: Path) -> Path:
    """Create a self-contained backup of source_db and truncate its WAL journal."""
    src = Path(source_db).expanduser().resolve()
    dst = Path(backup_db).expanduser().resolve()

    if not src.is_file():
        raise FileNotFoundError(f"Source database does not exist: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    src_conn = sqlite3.connect(str(src))
    dst_conn = sqlite3.connect(str(dst))
    try:
        src_conn.backup(dst_conn)
        dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()

    return dst


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backup the live Agent Guardian SQLite database to data/fallback_demo.db."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Source SQLite DB path (default: GUARDIAN_DB_PATH or ~/.agent-guardian/guardian.db).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Destination backup path (default: {DEFAULT_OUT}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src = resolve_db_path(args.db)
    try:
        out = save_fallback_db(src, args.out)
    except (OSError, sqlite3.Error) as exc:
        print(f"ERROR: Failed to save fallback database: {exc}", file=sys.stderr, flush=True)
        return 1

    print(f"Saved self-contained fallback database: {src} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
