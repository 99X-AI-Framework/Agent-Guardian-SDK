"""CLI entry point for agent-guardian (`agent-guardian run [--] <cmd>`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from agent_guardian.cli.launcher import launch_agent


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for agent-guardian."""
    parser = argparse.ArgumentParser(
        prog="agent-guardian",
        description="Supervise an unmodified Python AI agent externally with Agent Guardian.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Path to the SQLite database (defaults to ~/.agent-guardian/guardian.db or GUARDIAN_DB_PATH).",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=5.0,
        help="Seconds to wait for Supervisor readiness before failing open (default: 5.0).",
    )

    subparsers = parser.add_subparsers(dest="subcommand")
    run_parser = subparsers.add_parser(
        "run",
        help="Spawn a local Supervisor and run the target agent command with zero-code telemetry injection.",
    )
    run_parser.add_argument(
        "--db",
        dest="run_db",
        type=Path,
        default=None,
        help="Path to the SQLite database.",
    )
    run_parser.add_argument(
        "--connect-timeout",
        dest="run_connect_timeout",
        type=float,
        default=None,
        help="Seconds to wait for Supervisor readiness before failing open (default: 5.0).",
    )
    run_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Target agent command to execute (e.g. `python demo/demo_agent.py`).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and execute `agent-guardian run`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand != "run":
        parser.print_help(sys.stderr)
        return 2

    cmd = list(args.command or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("agent-guardian run: error: a target command is required", file=sys.stderr, flush=True)
        return 2

    db_path = args.run_db if args.run_db is not None else args.db
    connect_timeout = (
        args.run_connect_timeout if args.run_connect_timeout is not None else args.connect_timeout
    )

    return launch_agent(
        cmd,
        db_path=db_path,
        connect_timeout=connect_timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
