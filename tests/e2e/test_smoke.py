"""Automated end-to-end smoke test covering the full Agent Guardian cross-repo chain.

Runs both via `python tests/e2e/test_smoke.py` and via `pytest tests/e2e/test_smoke.py`.
Uses ephemeral free ports so it never collides with running services.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import suppress
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_guardian.cli.ports import find_free_loopback_port
from agent_guardian.supervisor.db.database import init_db
from demo.dummy_api.server import create_server as create_dummy_server
from demo.fake_llm_server.server import create_server as create_llm_server

SENTINEL_API_KEY = "sk-smoke-secret-99999999999999999999"


def _resolve_backend_dir() -> Path:
    raw = os.environ.get("BACKEND_DIR")
    if raw:
        candidate = Path(raw).expanduser()
        return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()
    return (ROOT.parent / "Agent-Guardian-Backend").resolve()


def _agent_guardian_cmd() -> list[str]:
    exe = shutil.which("agent-guardian")
    if exe:
        return [exe]
    return [sys.executable, "-m", "agent_guardian.cli.main"]


def _terminate_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    with suppress(OSError, subprocess.SubprocessError):
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def _wait_for_backend_health(base_url: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if resp.status == 200 and data.get("ok") and data.get("db"):
                    return data
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"Express backend failed /api/health within {timeout}s: {last_err}")


def _read_sse_events(stream_url: str, expected_min: int, timeout: float = 5.0) -> tuple[list[dict], str]:
    """Read initial SSE backfill frames from Express /api/stream."""
    events: list[dict] = []
    raw_chunks: list[str] = []
    req = urllib.request.Request(stream_url, headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line_bytes = resp.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace")
            raw_chunks.append(line)
            if line.startswith("data: "):
                payload_text = line[6:].strip()
                if payload_text and payload_text != "{}":
                    events.append(json.loads(payload_text))
                    if len(events) >= expected_min:
                        break
    return events, "".join(raw_chunks)


def run_smoke_suite(tmp_dir: Path | None = None) -> tuple[bool, list[tuple[str, bool, str]]]:
    """Execute the full end-to-end smoke test suite and return (passed, check_results)."""
    checks: list[tuple[str, bool, str]] = []

    def record(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    managed_tmp: tempfile.TemporaryDirectory[str] | None = None
    if tmp_dir is None:
        managed_tmp = tempfile.TemporaryDirectory(prefix="guardian_smoke_", ignore_cleanup_errors=True)
        work_dir = Path(managed_tmp.name)
    else:
        work_dir = Path(tmp_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    db_path = (work_dir / "smoke_guardian.db").resolve()
    llm_server = None
    dummy_server = None
    backend_proc: subprocess.Popen[str] | None = None

    try:
        # 1. Initialize temp DB in WAL mode
        conn = init_db(db_path)
        conn.close()

        # 2. Start fake_llm_server and dummy_api on ephemeral free ports
        llm_server = create_llm_server("127.0.0.1", 0)
        llm_port = llm_server.server_address[1]
        dummy_server = create_dummy_server("127.0.0.1", 0)
        dummy_port = dummy_server.server_address[1]

        threading.Thread(target=llm_server.serve_forever, daemon=True).start()
        threading.Thread(target=dummy_server.serve_forever, daemon=True).start()
        time.sleep(0.05)

        # 3. Start Express Backend API if Agent-Guardian-Backend is available
        backend_dir = _resolve_backend_dir()
        backend_entry = backend_dir / "app" / "server.js"
        backend_base_url: str | None = None
        node_bin = shutil.which("node")
        if backend_entry.is_file() and node_bin:
            api_port = find_free_loopback_port()
            backend_env = os.environ.copy()
            backend_env["GUARDIAN_DB_PATH"] = str(db_path)
            backend_env["API_PORT"] = str(api_port)
            backend_env["UI_ORIGINS"] = "http://localhost:3000,http://127.0.0.1:3000"
            backend_proc = subprocess.Popen(
                [node_bin, "app/server.js"],
                cwd=backend_dir,
                env=backend_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            backend_base_url = f"http://127.0.0.1:{api_port}"
            health = _wait_for_backend_health(backend_base_url)
            record("Express /api/health reports ok & db ready", bool(health.get("ok") and health.get("db")))

        # Shared environment for both supervised runs
        base_env = os.environ.copy()
        existing_py = base_env.get("PYTHONPATH", "")
        src_str = str(SRC_DIR)
        if src_str not in existing_py.split(os.pathsep):
            base_env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_py}" if existing_py else src_str
        base_env["GUARDIAN_DB_PATH"] = str(db_path)
        base_env["DEMO_STEP_DELAY_SEC"] = "0"
        base_env["GUARDIAN_HEARTBEAT_INTERVAL_SEC"] = "0.05"
        base_env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{llm_port}/v1"
        base_env["DUMMY_API_URL"] = f"http://127.0.0.1:{dummy_port}"
        base_env["OPENAI_API_KEY"] = SENTINEL_API_KEY

        cli_prefix = _agent_guardian_cmd()

        # 4. Run demo_agent.py under Agent Guardian
        demo_run_id = "smoke-demo-001"
        demo_env = {**base_env, "GUARDIAN_RUN_ID": demo_run_id}
        demo_res = subprocess.run(
            [*cli_prefix, "run", "python", str(ROOT / "demo" / "demo_agent.py")],
            cwd=ROOT,
            env=demo_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        record(
            "demo_agent.py exits 0 under agent-guardian",
            demo_res.returncode == 0,
            demo_res.stderr.strip(),
        )

        # 5. Run loop_agent.py under Agent Guardian
        loop_run_id = "smoke-loop-001"
        loop_env = {**base_env, "GUARDIAN_RUN_ID": loop_run_id}
        loop_res = subprocess.run(
            [*cli_prefix, "run", "python", str(ROOT / "demo" / "loop_agent.py")],
            cwd=ROOT,
            env=loop_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        record(
            "loop_agent.py exits 0 under agent-guardian",
            loop_res.returncode == 0,
            loop_res.stderr.strip(),
        )

        # 6. SQLite assertions
        check_conn = sqlite3.connect(db_path)
        try:
            check_conn.row_factory = sqlite3.Row
            demo_run = check_conn.execute("SELECT * FROM runs WHERE run_id = ?", (demo_run_id,)).fetchone()
            demo_events = check_conn.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY row_id ASC", (demo_run_id,)
            ).fetchall()
            loop_events = check_conn.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY row_id ASC", (loop_run_id,)
            ).fetchall()
            all_event_rows = check_conn.execute("SELECT * FROM events").fetchall()
            all_run_rows = check_conn.execute("SELECT * FROM runs").fetchall()
        finally:
            check_conn.close()

        demo_top_llm = [e for e in demo_events if e["event_type"] == "LLM_CALL" and e["is_transport_detail"] == 0]
        demo_llm_transports = [
            e
            for e in demo_events
            if e["event_type"] == "LLM_CALL"
            and e["is_transport_detail"] == 1
            and demo_top_llm
            and e["parent_correlation_id"] == demo_top_llm[0]["correlation_id"]
        ]
        demo_tools = [e for e in demo_events if e["event_type"] == "TOOL_EXECUTION" and e["is_transport_detail"] == 0]
        demo_flags = [flag for e in demo_events for flag in json.loads(e["detection_flags"])]

        heartbeat_recorded = False
        hb_detail = "run missing"
        if demo_run is not None and demo_run["started_at"] and demo_run["last_heartbeat_at"]:
            started_dt = datetime.fromisoformat(demo_run["started_at"])
            last_hb_dt = datetime.fromisoformat(demo_run["last_heartbeat_at"])
            heartbeat_recorded = last_hb_dt > started_dt
            hb_detail = f"started={demo_run['started_at']}, last_hb={demo_run['last_heartbeat_at']}"

        expected_llm_preview = f"POST 127.0.0.1:{llm_port} /v1/chat/completions"
        record(
            "demo_agent has canonical SDK LLM_CALL, correlated host:port HTTP transport detail, TOOL_EXECUTION, real heartbeat, and 0 EXACT_LOOP flags",
            len(demo_top_llm) == 1
            and demo_top_llm[0]["provider"] == "sdk:openai"
            and len(demo_llm_transports) == 1
            and demo_llm_transports[0]["arguments_preview"] == expected_llm_preview
            and len(demo_tools) >= 1
            and heartbeat_recorded
            and len(demo_flags) == 0,
            f"llm={len(demo_top_llm)}, transports={len(demo_llm_transports)}, tools={len(demo_tools)}, {hb_detail}, flags={demo_flags}",
        )

        search_tool = next((e for e in demo_tools if e["tool_name"] == "search_database"), None)
        record(
            "demo_agent search_database preview contains [REDACTED]",
            search_tool is not None and "[REDACTED]" in search_tool["arguments_preview"],
            search_tool["arguments_preview"] if search_tool else "search_database event missing",
        )

        loop_tools = [e for e in loop_events if e["event_type"] == "TOOL_EXECUTION" and e["is_transport_detail"] == 0]
        loop_transports = [e for e in loop_events if e["is_transport_detail"] == 1]
        loop_tool_flags = [json.loads(e["detection_flags"]) for e in loop_tools]
        loop_transport_flags = [flag for e in loop_transports for flag in json.loads(e["detection_flags"])]

        record(
            "loop_agent has 3 top-level TOOL_EXECUTION rows with ONLY 3rd flagged EXACT_LOOP",
            len(loop_tools) == 3 and loop_tool_flags == [[], [], ["EXACT_LOOP"]],
            f"count={len(loop_tools)}, flags={loop_tool_flags}",
        )
        record(
            "loop_agent nested dummy_api calls tagged is_transport_detail=1 with zero loop flags",
            len(loop_transports) == 3 and len(loop_transport_flags) == 0,
            f"transport_count={len(loop_transports)}, flags={loop_transport_flags}",
        )

        sqlite_dump = json.dumps([dict(r) for r in all_event_rows] + [dict(r) for r in all_run_rows])
        record(
            "Sentinel API key never appears anywhere in SQLite",
            SENTINEL_API_KEY not in sqlite_dump,
        )

        # 7. Express Backend API assertions (when Agent-Guardian-Backend is present)
        if backend_base_url is not None:
            with urllib.request.urlopen(f"{backend_base_url}/api/runs", timeout=5.0) as resp:
                runs_raw = resp.read().decode("utf-8")
            runs_json = json.loads(runs_raw)
            run_ids = {r["run_id"] for r in runs_json}
            record(
                "GET /api/runs lists both demo_agent and loop_agent runs without sentinel key",
                demo_run_id in run_ids and loop_run_id in run_ids and SENTINEL_API_KEY not in runs_raw,
                f"run_ids={sorted(run_ids)}",
            )

            demo_stream_events, demo_stream_raw = _read_sse_events(
                f"{backend_base_url}/api/stream?run_id={demo_run_id}&backfill=200",
                expected_min=4,
            )
            demo_sse_search = next(
                (e for e in demo_stream_events if e.get("tool_name") == "search_database"),
                None,
            )
            record(
                "GET /api/stream (demo_agent) shows [REDACTED] and never leaks sentinel key",
                len(demo_stream_events) >= 4
                and demo_sse_search is not None
                and "[REDACTED]" in str(demo_sse_search.get("arguments_preview", ""))
                and SENTINEL_API_KEY not in demo_stream_raw,
                f"demo_sse_count={len(demo_stream_events)}, preview={demo_sse_search.get('arguments_preview') if demo_sse_search else None}",
            )

            loop_stream_events, loop_stream_raw = _read_sse_events(
                f"{backend_base_url}/api/stream?run_id={loop_run_id}&backfill=200",
                expected_min=6,
            )
            sse_transports = [e for e in loop_stream_events if e.get("is_transport_detail") is True]
            sse_loop_tools = [
                e for e in loop_stream_events if e.get("event_type") == "TOOL_EXECUTION" and e.get("is_transport_detail") is False
            ]
            record(
                "GET /api/stream (loop_agent) returns JSON boolean is_transport_detail===true and EXACT_LOOP without sentinel key",
                len(sse_transports) == 3
                and len(sse_loop_tools) == 3
                and [e.get("detection_flags") for e in sse_loop_tools] == [[], [], ["EXACT_LOOP"]]
                and SENTINEL_API_KEY not in loop_stream_raw,
                f"sse_transports={len(sse_transports)}, sse_tools={len(sse_loop_tools)}",
            )

            all_stream_events, all_stream_raw = _read_sse_events(
                f"{backend_base_url}/api/stream?backfill=200",
                expected_min=10,
            )
            record(
                "GET /api/stream (unfiltered) streams all events and never leaks sentinel key",
                len(all_stream_events) >= 10 and SENTINEL_API_KEY not in all_stream_raw,
                f"all_sse_count={len(all_stream_events)}",
            )
    finally:
        _terminate_proc(backend_proc)
        if llm_server is not None:
            llm_server.shutdown()
            llm_server.server_close()
        if dummy_server is not None:
            dummy_server.shutdown()
            dummy_server.server_close()
        if managed_tmp is not None:
            managed_tmp.cleanup()

    all_passed = bool(checks) and all(ok for _, ok, _ in checks)
    return all_passed, checks


def test_end_to_end_smoke(tmp_path: Path) -> None:
    """Pytest entry point for the full Agent Guardian smoke test."""
    passed, checks = run_smoke_suite(tmp_path)
    failures = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert passed, "Smoke test failures:\n" + "\n".join(failures)


def main() -> int:
    passed, checks = run_smoke_suite()
    print("\n=== Agent Guardian E2E Smoke Test Summary ===")
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        suffix = f" ({detail})" if detail and not ok else ""
        print(f"[{tag}] {name}{suffix}")
    print("=============================================")
    print("OVERALL:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
