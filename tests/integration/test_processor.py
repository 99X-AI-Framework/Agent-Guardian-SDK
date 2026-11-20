"""Integration coverage for the Supervisor process and per-run detection state."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import os
import re
import sqlite3
import subprocess
import sys

from agent_guardian.supervisor.processor import Processor
from agent_guardian.supervisor.stubs import detect, init_db, insert_event, normalize, update_run


ROOT = Path(__file__).resolve().parents[2]


def test_supervisor_port_zero_processes_worker_and_exits(tmp_path):
    db_path = tmp_path / "guardian.db"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    supervisor = subprocess.Popen(
        [sys.executable, "-m", "agent_guardian.supervisor.main", "--port", "0", "--db", str(db_path)],
        cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    ready = supervisor.stdout.readline().strip()
    match = re.fullmatch(r"GUARDIAN_READY port=(\d+)", ready)
    assert match, supervisor.stderr.read()
    worker = subprocess.run(
        [sys.executable, "fixtures/fake_worker.py", "--port", match.group(1), "--run-id", "integration-run", "--count", "2", "--delay", "0"],
        cwd=ROOT, env=environment, capture_output=True, text=True, timeout=10,
    )
    assert worker.returncode == 0, worker.stderr
    assert supervisor.wait(timeout=10) == 0
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE run_id='integration-run'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM events WHERE run_id='integration-run'").fetchone()[0] == 2


def _tool_frame(run_id: str, sequence: int) -> bytes:
    return json.dumps({
        "protocol_version": "1.0", "message_id": f"00000000-0000-400{1 if run_id == 'run-A' else 2}-8000-00000000000{sequence}", "run_id": run_id,
        "step_id": f"step-{sequence}", "correlation_id": f"00000000-0000-400{1 if run_id == 'run-A' else 2}-8001-00000000000{sequence}",
        "parent_correlation_id": None, "seq": sequence, "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-18T10:30:00Z",
        "payload": {"tool_name": "search_database", "provider": "custom", "arguments": {"query": "same"}, "output_sample": "ok", "status": "SUCCESS", "duration_ms": 1, "is_transport_detail": False},
    }).encode()


def test_detection_windows_are_isolated_by_run(tmp_path):
    processor = Processor(normalize, detect, insert_event, update_run, init_db, str(tmp_path / "events.db"))
    processor._conn = init_db(tmp_path / "events.db")
    try:
        for sequence in (1, 2):
            processor.process_message(_tool_frame("run-A", sequence))
            processor.process_message(_tool_frame("run-B", sequence))
        processor.process_message(_tool_frame("run-B", 3))
        with sqlite3.connect(tmp_path / "events.db") as conn:
            rows = conn.execute("SELECT run_id, seq, detection_flags FROM events ORDER BY row_id").fetchall()
        assert [json.loads(flags) for run_id, _, flags in rows if run_id == "run-A"] == [[], []]
        assert [json.loads(flags) for run_id, _, flags in rows if run_id == "run-B"] == [[], [], ["EXACT_LOOP"]]
    finally:
        processor._conn.close()
