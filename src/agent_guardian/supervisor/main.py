"""Command-line Supervisor daemon for Agent Guardian."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

from .processor import Processor
from .db.database import init_db, insert_event, update_run
from .detection.exact_loop import detect
from .normaliser.normalise import normalize
from .tcp_server import IngestServer


DEFAULT_DB = Path(os.environ.get("GUARDIAN_DB_PATH") or Path.home() / ".agent-guardian" / "guardian.db").expanduser().resolve()


def _configure_logging() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s: %(message)s", force=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Agent Guardian Supervisor.")
    parser.add_argument("--port", type=int, default=0, help="Loopback IPC port; 0 selects one atomically.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    exit_group = parser.add_mutually_exclusive_group()
    exit_group.add_argument("--exit-on-run-end", dest="exit_on_run_end", action="store_true", default=True)
    exit_group.add_argument("--no-exit-on-run-end", dest="exit_on_run_end", action="store_false")
    args = parser.parse_args(argv)
    _configure_logging()
    db_path = args.db.expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize before readiness; Processor later owns the only live write connection.
    bootstrap_conn = init_db(db_path)
    bootstrap_conn.close()
    messages: queue.Queue[bytes] = queue.Queue(maxsize=10_000)
    server = IngestServer(args.port, messages)
    processor = Processor(normalize, detect, insert_event, update_run, init_db, str(db_path))
    stop_event = threading.Event()
    run_end_event = threading.Event()

    def on_run_end() -> None:
        run_end_event.set()

    worker = threading.Thread(target=processor.run, args=(messages, stop_event, on_run_end), daemon=True, name="guardian-processor")
    worker.start()
    server.start()
    # The sole stdout output: launcher processes parse this line to learn port 0's result.
    print(f"GUARDIAN_READY port={server.server_address[1]}", flush=True)

    def request_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    previous_handlers: list[tuple[int, object]] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers.append((sig, signal.signal(sig, request_stop)))
        except (ValueError, AttributeError):
            pass
    try:
        while not stop_event.is_set():
            if args.exit_on_run_end and run_end_event.is_set() and messages.empty():
                time.sleep(1.0)
                if messages.empty():
                    stop_event.set()
                    break
            time.sleep(0.05)
    finally:
        stop_event.set()
        server.stop()
        worker.join(timeout=5)
        for sig, handler in previous_handlers:
            try:
                signal.signal(sig, handler)
            except (ValueError, AttributeError):
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
