"""The Supervisor's sole live SQLite-writing processing loop."""

from __future__ import annotations

from collections import deque
import json
import queue
import sys
import threading
import time
from typing import Any, Callable

from agent_guardian.contract import validate_worker_message


class Processor:
    """Process raw frames serially, keeping SQLite state private to one thread."""

    def __init__(self, normalize: Callable, detect: Callable, insert_event: Callable, update_run: Callable, init_db: Callable, db_path: str) -> None:
        self.normalize, self.detect = normalize, detect
        self.insert_event, self.update_run, self.init_db = insert_event, update_run, init_db
        self.db_path = db_path
        self._conn: Any = None
        self._windows: dict[str, deque] = {}
        self._stats = {"processed": 0, "rejected_invalid": 0, "errors": 0}
        self._stats_lock = threading.Lock()
        # INTEGRATION (M4): in-memory worker heartbeat clock and health snapshots (REQ-5.12, REQ-4.3).
        # TODO (M2 migration): persist health snapshots to SQLite once M2 approves schema migration.
        self._last_heartbeat_monotonic: dict[str, float] = {}
        self._health_snapshots: dict[str, dict[str, Any]] = {}
        self._health_lock = threading.Lock()

    def last_heartbeat_monotonic(self, run_id: str) -> float | None:
        """Return the latest monotonic heartbeat timestamp observed for run_id."""
        with self._health_lock:
            return self._last_heartbeat_monotonic.get(run_id)

    def record_health_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Store the latest OS health snapshot in Supervisor memory."""
        run_id = snapshot.get("run_id")
        if isinstance(run_id, str) and run_id:
            with self._health_lock:
                self._health_snapshots[run_id] = dict(snapshot)

    def health_snapshot(self, run_id: str) -> dict[str, Any] | None:
        """Return a copy of the latest OS health snapshot for run_id, if present."""
        with self._health_lock:
            snap = self._health_snapshots.get(run_id)
            return dict(snap) if snap is not None else None

    def _increment(self, key: str) -> None:
        with self._stats_lock:
            self._stats[key] += 1

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def process_message(self, msg_bytes: bytes) -> str | None:
        """Validate and process one raw payload without allowing bad input to crash."""
        try:
            msg = json.loads(msg_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(f"WARNING: rejected invalid message: {exc}", file=sys.stderr, flush=True)
            self._increment("rejected_invalid")
            return None
        errors = validate_worker_message(msg)
        if errors:
            print(f"WARNING: rejected invalid message: {'; '.join(errors)}", file=sys.stderr, flush=True)
            self._increment("rejected_invalid")
            return None
        if self._conn is None:
            raise RuntimeError("Processor database connection is not open")
        event_type = msg["event_type"]
        # INTEGRATION(M1->M2/M4): route v1.1 BOOTSTRAP_STATUS, NODE_TRANSITION, and TOOL_START to update_run so v1.0 events table remains strictly LLM_CALL/TOOL_EXECUTION (REQ-1.3, REQ-3.1, REQ-3.2, REQ-4.3).
        if event_type in {"RUN_START", "HEARTBEAT", "RUN_END", "BOOTSTRAP_STATUS", "NODE_TRANSITION", "TOOL_START"}:
            self.update_run(self._conn, msg)
            # INTEGRATION (M4): record monotonic heartbeat time for WorkerHealthMonitor hang checks.
            if event_type in {"RUN_START", "HEARTBEAT"}:
                with self._health_lock:
                    self._last_heartbeat_monotonic[msg["run_id"]] = time.monotonic()
        else:
            event = self.normalize(msg)
            window = self._windows.setdefault(event["run_id"], deque(maxlen=10))
            event = self.detect(event, window)
            self.insert_event(self._conn, event)
            if event["event_type"] == "TOOL_EXECUTION" and not event["is_transport_detail"]:
                window.append(event)
        self._increment("processed")
        return event_type

    def run(self, msg_queue: queue.Queue[bytes], stop_event: threading.Event, on_run_end: Callable[[], None] | None = None) -> None:
        """Open the DB once, consume raw frames, then drain and close safely."""
        self._conn = self.init_db(self.db_path)
        try:
            while not stop_event.is_set() or not msg_queue.empty():
                try:
                    payload = msg_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    result = self.process_message(payload)
                    if result == "RUN_END" and on_run_end:
                        on_run_end()
                except Exception as exc:
                    print(f"WARNING: processor error: {exc}", file=sys.stderr, flush=True)
                    self._increment("errors")
                finally:
                    msg_queue.task_done()
        finally:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
