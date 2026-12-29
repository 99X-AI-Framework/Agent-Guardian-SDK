"""Unit and end-to-end tests for lazy hook attachment via sys.meta_path."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import queue
import sqlite3
import sys
import threading
import time
from typing import Any

from agent_guardian.bootstrap.hook_report import (
    ARMED_HOOK_REASON,
    COVERAGE_FULL,
    COVERAGE_REDUCED,
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
)
from agent_guardian.bootstrap.hooks.httpx_hook import (
    install_httpx_hook,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.lazy_import import _FINDER, when_imported
from agent_guardian.bootstrap.worker import Worker
from agent_guardian.cli.main import main as cli_main
from agent_guardian.contract import validate_worker_message
from agent_guardian.supervisor.tcp_server import IngestServer
from demo.dummy_api.server import create_server as create_dummy_server
from demo.fake_llm_server.server import create_server as create_llm_server


def _connect_readonly(db_file: Path) -> sqlite3.Connection:
    """Open a test SQLite database strictly read-only."""
    return sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True)


def test_empty_script_does_not_import_openai_or_langgraph(tmp_path: Path, monkeypatch) -> None:
    """A script importing nothing must finish with none of the hooked libraries loaded."""
    db_file = tmp_path / "lazy_empty.db"
    report_file = tmp_path / "loaded_modules.json"
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-lazy-empty")

    code = (
        "import json, pathlib, sys\n"
        "checked = ['httpx', 'httpx2', 'requests', 'openai', 'langchain_core', 'langgraph']\n"
        "present = [m for m in checked if m in sys.modules]\n"
        f"pathlib.Path({str(report_file)!r}).write_text(json.dumps(present), encoding='utf-8')\n"
    )
    rc = cli_main(["run", "--db", str(db_file), "--", "python", "-c", code])
    assert rc == 0

    loaded = json.loads(report_file.read_text(encoding="utf-8"))
    assert "openai" not in loaded
    assert "langgraph" not in loaded
    assert loaded == []

    with _connect_readonly(db_file) as conn:
        run_row = conn.execute(
            "SELECT supervision_level, coverage FROM runs WHERE run_id = 'run-lazy-empty'"
        ).fetchone()
        hook_rows = conn.execute(
            "SELECT hook_name, state, reason FROM run_hooks WHERE run_id = 'run-lazy-empty'"
        ).fetchall()

    assert run_row == (2, COVERAGE_FULL)
    by_name = {name: (state, reason) for name, state, reason in hook_rows}
    for hook_name in ("httpx", "requests", "openai", "langchain", "langgraph"):
        assert by_name[hook_name][0] == HOOK_STATE_ACTIVE
        assert by_name[hook_name][1] == ARMED_HOOK_REASON


def test_when_imported_before_and_after_registration_runs_once_and_removes_finder(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Callbacks fire once whether the module was imported before or after registration."""
    pkg_dir = tmp_path / "lazy_mods"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "lazy_mod_before.py").write_text("VALUE = 'before'\n", encoding="utf-8")
    (pkg_dir / "lazy_mod_after.py").write_text("VALUE = 'after'\n", encoding="utf-8")
    (pkg_dir / "lazy_mod_threaded.py").write_text("VALUE = 'threaded'\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(pkg_dir))
    importlib.invalidate_caches()

    mod_names = ("lazy_mod_before", "lazy_mod_after", "lazy_mod_threaded")
    for name in mod_names:
        sys.modules.pop(name, None)

    try:
        # 1. Imported BEFORE registration: callback executes immediately once.
        mod_before = importlib.import_module("lazy_mod_before")
        assert mod_before.VALUE == "before"
        before_calls: list[str] = []
        when_imported("lazy_mod_before", lambda: before_calls.append(sys.modules["lazy_mod_before"].VALUE))
        assert before_calls == ["before"]
        importlib.import_module("lazy_mod_before")
        assert before_calls == ["before"]
        assert _FINDER not in sys.meta_path

        # 2. Imported AFTER registration: callback waits, runs once after import completes, finder removes itself.
        after_calls: list[str] = []
        when_imported("lazy_mod_after", lambda: after_calls.append(sys.modules["lazy_mod_after"].VALUE))
        assert after_calls == []
        assert _FINDER in sys.meta_path

        mod_after = importlib.import_module("lazy_mod_after")
        assert mod_after.VALUE == "after"
        assert after_calls == ["after"]
        importlib.import_module("lazy_mod_after")
        assert after_calls == ["after"]
        assert _FINDER not in sys.meta_path

        # 3. Thread safety: concurrent registrations and concurrent imports invoke each callback once.
        thread_calls: list[int] = []
        calls_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def _register_and_import(idx: int) -> None:
            def _cb() -> None:
                with calls_lock:
                    thread_calls.append(idx)

            when_imported("lazy_mod_threaded", _cb)
            barrier.wait(timeout=5.0)
            mod = importlib.import_module("lazy_mod_threaded")
            assert mod.VALUE == "threaded"

        threads = [threading.Thread(target=_register_and_import, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        assert sorted(thread_calls) == list(range(6))
        assert _FINDER not in sys.meta_path
    finally:
        for name in mod_names:
            sys.modules.pop(name, None)


def test_callback_exception_never_breaks_import(tmp_path: Path, monkeypatch, capsys) -> None:
    """An exception inside a when_imported callback logs a warning and leaves the import intact."""
    pkg_dir = tmp_path / "lazy_err_mods"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "lazy_mod_err.py").write_text("READY = True\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(pkg_dir))
    importlib.invalidate_caches()
    sys.modules.pop("lazy_mod_err", None)

    try:
        def _bad_callback() -> None:
            raise RuntimeError("boom inside lazy callback")

        when_imported("lazy_mod_err", _bad_callback)
        mod = importlib.import_module("lazy_mod_err")
        assert mod.READY is True
        assert _FINDER not in sys.meta_path

        err_after = capsys.readouterr().err
        assert "[Agent Guardian Warning]" in err_after
        assert "boom inside lazy callback" in err_after

        # Already-loaded path must also catch callback exceptions cleanly.
        when_imported("lazy_mod_err", _bad_callback)
        err_now = capsys.readouterr().err
        assert "[Agent Guardian Warning]" in err_now
        assert "boom inside lazy callback" in err_now
    finally:
        sys.modules.pop("lazy_mod_err", None)


def test_httpx_and_openai_calls_recorded_sync_and_async_with_lazy_hooks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Sync and async httpx and OpenAI calls are still recorded when hooks attach lazily."""
    llm_server = create_llm_server("127.0.0.1", 0)
    dummy_server = create_dummy_server("127.0.0.1", 0)
    threading.Thread(target=llm_server.serve_forever, daemon=True).start()
    threading.Thread(target=dummy_server.serve_forever, daemon=True).start()
    time.sleep(0.05)

    try:
        db_file = tmp_path / "lazy_calls.db"
        llm_url = f"http://127.0.0.1:{llm_server.server_address[1]}/v1"
        dummy_url = f"http://127.0.0.1:{dummy_server.server_address[1]}"
        monkeypatch.setenv("GUARDIAN_RUN_ID", "run-lazy-calls")

        agent_code = (
            "import asyncio, sys\n"
            "assert 'httpx' not in sys.modules, 'httpx loaded eagerly'\n"
            "assert 'openai' not in sys.modules, 'openai loaded eagerly'\n"
            "import httpx\n"
            f"with httpx.Client() as c:\n"
            f"    r = c.get({dummy_url + '/search'!r}, params={{'q': 'sync'}})\n"
            "    assert r.status_code == 200\n"
            "async def run_async_httpx():\n"
            "    async with httpx.AsyncClient() as ac:\n"
            f"        r = await ac.get({dummy_url + '/search'!r}, params={{'q': 'async'}})\n"
            "        assert r.status_code == 200\n"
            "asyncio.run(run_async_httpx())\n"
            "from openai import AsyncOpenAI, OpenAI\n"
            f"with OpenAI(api_key='sk-lazy-sync', base_url={llm_url!r}, max_retries=0) as oc:\n"
            "    comp = oc.chat.completions.create(\n"
            "        model='gpt-4o-mini',\n"
            "        messages=[{'role': 'user', 'content': 'lazy sync'}],\n"
            "    )\n"
            "    assert comp.choices[0].message.content\n"
            "async def run_async_openai():\n"
            f"    async with AsyncOpenAI(api_key='sk-lazy-async', base_url={llm_url!r}, max_retries=0) as aoc:\n"
            "        comp = await aoc.chat.completions.create(\n"
            "            model='gpt-4o-mini',\n"
            "            messages=[{'role': 'user', 'content': 'lazy async'}],\n"
            "        )\n"
            "        assert comp.choices[0].message.content\n"
            "asyncio.run(run_async_openai())\n"
        )

        rc = cli_main(["run", "--db", str(db_file), "--", "python", "-c", agent_code])
        assert rc == 0

        with _connect_readonly(db_file) as conn:
            conn.row_factory = sqlite3.Row
            events = conn.execute(
                "SELECT event_type, provider, arguments_preview, status, is_transport_detail, parent_correlation_id "
                "FROM events WHERE run_id = 'run-lazy-calls' ORDER BY seq ASC"
            ).fetchall()

        serialized_events = json.dumps([dict(e) for e in events])
        assert "sk-lazy-sync" not in serialized_events
        assert "sk-lazy-async" not in serialized_events

        direct_httpx = [
            e
            for e in events
            if e["event_type"] == "LLM_CALL"
            and e["is_transport_detail"] == 0
            and e["provider"] == "local"
        ]
        sdk_openai = [
            e
            for e in events
            if e["event_type"] == "LLM_CALL"
            and e["is_transport_detail"] == 0
            and e["provider"] == "sdk:openai"
        ]
        nested_transport = [
            e
            for e in events
            if e["event_type"] == "LLM_CALL"
            and e["is_transport_detail"] == 1
        ]

        assert len(direct_httpx) == 2
        assert all(e["status"] == "SUCCESS" for e in direct_httpx)
        assert len(sdk_openai) == 2
        assert all(e["status"] == "SUCCESS" for e in sdk_openai)
        assert len(nested_transport) == 2
        assert all(e["parent_correlation_id"] is not None for e in nested_transport)
    finally:
        llm_server.shutdown()
        llm_server.server_close()
        dummy_server.shutdown()
        dummy_server.server_close()


def test_late_hook_failure_updates_stored_coverage_to_reduced(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """When deferred patching fails after import, a second BOOTSTRAP_STATUS updates SQLite to REDUCED."""
    # Part A: End-to-end subprocess + Supervisor SQLite update.
    db_file = tmp_path / "lazy_late_fail.db"
    fake_httpx_dir = tmp_path / "late_fail_httpx"
    fake_httpx_dir.mkdir(parents=True, exist_ok=True)
    # Imports cleanly for the agent, but lacks Client.send / AsyncClient.send so patching fails late.
    (fake_httpx_dir / "httpx.py").write_text("MARKER = 'imported-ok'\n", encoding="utf-8")

    existing_py = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{fake_httpx_dir}{os.pathsep}{existing_py}" if existing_py else str(fake_httpx_dir),
    )
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-lazy-late-fail")

    rc = cli_main(
        [
            "run",
            "--db",
            str(db_file),
            "--",
            "python",
            "-c",
            "import httpx; assert httpx.MARKER == 'imported-ok'",
        ]
    )
    assert rc == 0

    with _connect_readonly(db_file) as conn:
        run_row = conn.execute(
            "SELECT supervision_level, coverage FROM runs WHERE run_id = 'run-lazy-late-fail'"
        ).fetchone()
        httpx_row = conn.execute(
            "SELECT state, reason FROM run_hooks WHERE run_id = 'run-lazy-late-fail' AND hook_name = 'httpx'"
        ).fetchone()

    assert run_row is not None
    assert run_row[1] == COVERAGE_REDUCED
    assert httpx_row is not None
    assert httpx_row[0] == HOOK_STATE_FAILED
    assert "missing" in (httpx_row[1] or "")

    # Part B: Direct wire verification that two valid BOOTSTRAP_STATUS frames are sent (FULL -> REDUCED).
    uninstall_httpx_hook()
    saved_httpx = sys.modules.pop("httpx", None)
    monkeypatch.syspath_prepend(str(fake_httpx_dir))
    importlib.invalidate_caches()

    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        worker = Worker(port=port, run_id="run-lazy-wire-late-fail", protocol_version="1.1")
        worker.start()

        initial_status = install_httpx_hook(worker)
        assert initial_status.state == HOOK_STATE_ACTIVE
        assert initial_status.reason == ARMED_HOOK_REASON

        worker.report_bootstrap_status([initial_status])

        # Trigger deferred import of the incomplete httpx module -> late failure update emitted.
        mod = importlib.import_module("httpx")
        assert mod.MARKER == "imported-ok"

        worker.shutdown(exit_status=0)

        deadline = time.monotonic() + 2.0
        msgs: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            while not received.empty():
                msgs.append(json.loads(received.get_nowait().decode("utf-8")))
            if any(m["event_type"] == "RUN_END" for m in msgs):
                break
            time.sleep(0.01)

        bs_msgs = [m for m in msgs if m["event_type"] == "BOOTSTRAP_STATUS"]
        assert len(bs_msgs) == 2
        for m in bs_msgs:
            assert validate_worker_message(m) == []

        assert bs_msgs[0]["payload"]["coverage"] == COVERAGE_FULL
        assert bs_msgs[0]["payload"]["hooks"][0]["state"] == HOOK_STATE_ACTIVE
        assert bs_msgs[1]["payload"]["coverage"] == COVERAGE_REDUCED
        assert bs_msgs[1]["payload"]["hooks"][0]["state"] == HOOK_STATE_FAILED
    finally:
        server.stop()
        uninstall_httpx_hook()
        sys.modules.pop("httpx", None)
        if saved_httpx is not None:
            sys.modules["httpx"] = saved_httpx
