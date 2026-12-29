"""Stage 3 unit and integration tests: hook report, supervision levels, coverage labels, and read-only DB polling."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import sqlite3
import threading
import time

import pytest

from agent_guardian.bootstrap.hook_report import (
    COVERAGE_FULL,
    COVERAGE_REDUCED,
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
    HOOK_STATE_SKIPPED,
    HOOK_STATE_UNSUPPORTED,
    PROTOCOL_V1_0_UNAVAILABLE_NOTE,
    HookStatus,
    evaluate_hook_report,
    format_coverage_line,
    format_unavailable_line,
)
from agent_guardian.bootstrap.hooks.httpx_hook import (
    install_httpx_hook,
    install_httpx_hook_bool,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    install_langchain_hook,
    install_langchain_hook_bool,
    install_langgraph_hook,
    uninstall_langchain_hook,
)
from agent_guardian.bootstrap.worker import Worker
from agent_guardian.cli import launcher
from agent_guardian.cli.main import main as cli_main
from agent_guardian.contract import validate_worker_message
from agent_guardian.supervisor.tcp_server import IngestServer
from demo.dummy_api.server import create_server as create_dummy_server
from demo.fake_llm_server.server import create_server as create_llm_server


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _reset_hooks():
    uninstall_httpx_hook()
    uninstall_langchain_hook()
    yield
    uninstall_httpx_hook()
    uninstall_langchain_hook()


def test_hook_status_truthiness_and_backward_compat_bool_wrappers():
    active = HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_ACTIVE, None)
    skipped = HookStatus("requests", "requests", None, HOOK_STATE_SKIPPED, "not installed")
    failed = HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_FAILED, "patch error")

    assert bool(active) is True and active.is_active is True
    assert bool(skipped) is False and skipped.is_active is False
    assert bool(failed) is False and failed.is_active is False
    assert HookStatus.from_dict(active.to_dict()) == active

    assert install_httpx_hook_bool(None) is True
    assert install_langchain_hook_bool(None) is True

    with pytest.raises(ValueError, match="Invalid HookStatus state"):
        HookStatus("httpx", "httpx", None, "BOGUS_STATE", None)


def test_level_computation_and_coverage_labels_never_print_full_on_failure():
    # 1. Level 1 FULL: protocol hook active, langgraph not installed
    eval_l1 = evaluate_hook_report(
        [
            HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_ACTIVE, None),
            HookStatus("langchain", "langchain-core", None, HOOK_STATE_SKIPPED, "not installed"),
            HookStatus("langgraph", "langgraph", None, HOOK_STATE_SKIPPED, "not installed"),
        ]
    )
    assert eval_l1.supervision_level == 1
    assert eval_l1.coverage == COVERAGE_FULL
    line_l1 = format_coverage_line(eval_l1)
    assert line_l1 == (
        "[Agent Guardian] Coverage: FULL Level 1 hooks: "
        "httpx=ACTIVE, langchain=SKIPPED_NOT_INSTALLED, langgraph=SKIPPED_NOT_INSTALLED"
    )

    # 2. Level 2 FULL: protocol hook + langgraph active
    eval_l2 = evaluate_hook_report(
        [
            HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_ACTIVE, None),
            HookStatus("langchain", "langchain-core", "1.9.5", HOOK_STATE_ACTIVE, None),
            HookStatus("langgraph", "langgraph", "1.3.3", HOOK_STATE_ACTIVE, None),
        ]
    )
    assert eval_l2.supervision_level == 2
    assert eval_l2.coverage == COVERAGE_FULL
    assert format_coverage_line(eval_l2) == (
        "[Agent Guardian] Coverage: FULL Level 2 hooks: "
        "httpx=ACTIVE, langchain=ACTIVE, langgraph=ACTIVE"
    )

    # 3. Level 3 FULL when Stage 12 checkpointer is detected
    eval_l3 = evaluate_hook_report(
        [
            HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_ACTIVE, None),
            HookStatus("langgraph", "langgraph", "1.3.3", HOOK_STATE_ACTIVE, None),
        ],
        checkpointer_detected=True,
    )
    assert eval_l3.supervision_level == 3
    assert eval_l3.coverage == COVERAGE_FULL

    # 4. REDUCED Level 0: required protocol hook failed -> NEVER FULL
    eval_proto_fail = evaluate_hook_report(
        [
            HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_FAILED, "forced failure"),
            HookStatus("langchain", "langchain-core", "1.9.5", HOOK_STATE_ACTIVE, None),
            HookStatus("langgraph", "langgraph", "1.3.3", HOOK_STATE_ACTIVE, None),
        ]
    )
    assert eval_proto_fail.supervision_level == 0
    assert eval_proto_fail.coverage == COVERAGE_REDUCED
    line_proto_fail = format_coverage_line(eval_proto_fail)
    assert line_proto_fail.startswith("[Agent Guardian] Coverage: REDUCED Level 0 failed/unsupported: httpx=FAILED cause:")
    assert "FULL" not in line_proto_fail

    # 5. REDUCED Level 0: zero protocol hooks active (all skipped) -> NEVER FULL
    eval_no_proto = evaluate_hook_report(
        [
            HookStatus("httpx", "httpx", None, HOOK_STATE_SKIPPED, "not installed"),
        ]
    )
    assert eval_no_proto.supervision_level == 0
    assert eval_no_proto.coverage == COVERAGE_REDUCED
    assert "FULL" not in format_coverage_line(eval_no_proto)

    # 6. REDUCED Level 1: httpx ACTIVE, langgraph importable but UNSUPPORTED_VERSION -> NEVER FULL
    eval_lg_unsup = evaluate_hook_report(
        [
            HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_ACTIVE, None),
            HookStatus("langgraph", "langgraph", "0.0.1", HOOK_STATE_UNSUPPORTED, "Requires >=1.0"),
        ]
    )
    assert eval_lg_unsup.supervision_level == 1
    assert eval_lg_unsup.coverage == COVERAGE_REDUCED
    line_lg_unsup = format_coverage_line(eval_lg_unsup)
    assert "Coverage: REDUCED Level 1" in line_lg_unsup
    assert "langgraph=UNSUPPORTED_VERSION" in line_lg_unsup
    assert "FULL" not in line_lg_unsup

    # 7. UNAVAILABLE line formatting
    unavail = format_unavailable_line("bootstrap did not confirm within 5.0s")
    assert unavail == "[Agent Guardian] Coverage: UNAVAILABLE cause: bootstrap did not confirm within 5.0s"


def test_worker_bootstrap_status_emitted_under_v1_1_and_skipped_under_v1_0():
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]
        hooks = [
            install_httpx_hook(None),
            install_langchain_hook(None),
            install_langgraph_hook(None),
        ]

        # Protocol 1.0: skips sending and records "report unavailable (protocol 1.0)"
        w10 = Worker(port=port, run_id="run-s3-v10", protocol_version="1.0")
        w10.start()
        assert w10.report_bootstrap_status(hooks) is None
        assert w10.bootstrap_report_note == PROTOCOL_V1_0_UNAVAILABLE_NOTE
        w10.shutdown(exit_status=0)

        # Protocol 1.1: sends valid BOOTSTRAP_STATUS envelope
        w11 = Worker(port=port, run_id="run-s3-v11", protocol_version="1.1")
        w11.start()
        env = w11.report_bootstrap_status(hooks)
        assert env is not None
        assert env["event_type"] == "BOOTSTRAP_STATUS"
        assert env["protocol_version"] == "1.1"
        assert validate_worker_message(env) == []
        assert w11.bootstrap_report_note is None
        w11.shutdown(exit_status=0)

        deadline = time.monotonic() + 2.0
        msgs: list[dict] = []
        while time.monotonic() < deadline:
            while not received.empty():
                msgs.append(json.loads(received.get_nowait().decode("utf-8")))
            if sum(1 for m in msgs if m["event_type"] == "RUN_END") >= 2:
                break
            time.sleep(0.01)

        v10_types = [m["event_type"] for m in msgs if m["run_id"] == "run-s3-v10"]
        v11_types = [m["event_type"] for m in msgs if m["run_id"] == "run-s3-v11"]
        assert v10_types == ["RUN_START", "RUN_END"]
        assert v11_types == ["RUN_START", "BOOTSTRAP_STATUS", "RUN_END"]
    finally:
        server.stop()


def test_demo_agent_integration_reports_full_level_2_and_stores_hooks(tmp_path: Path, monkeypatch, capsys):
    llm_server = create_llm_server("127.0.0.1", 0)
    dummy_server = create_dummy_server("127.0.0.1", 0)
    threading.Thread(target=llm_server.serve_forever, daemon=True).start()
    threading.Thread(target=dummy_server.serve_forever, daemon=True).start()
    time.sleep(0.05)

    try:
        db_file = tmp_path / "stage3_demo.db"
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{llm_server.server_address[1]}/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-stage3-demo-secret")
        monkeypatch.setenv("DUMMY_API_URL", f"http://127.0.0.1:{dummy_server.server_address[1]}")
        monkeypatch.setenv("DEMO_STEP_DELAY_SEC", "0")
        monkeypatch.setenv("GUARDIAN_RUN_ID", "run-stage3-demo")

        rc = cli_main(
            [
                "run",
                "--db",
                str(db_file),
                "--",
                "python",
                str(ROOT / "demo" / "demo_agent.py"),
            ]
        )
        assert rc == 0

        err = capsys.readouterr().err
        assert (
            "[Agent Guardian] Coverage: FULL Level 2 hooks: "
            "httpx=ACTIVE, requests=ACTIVE, openai=ACTIVE, langchain=ACTIVE, langgraph=ACTIVE"
        ) in err

        with sqlite3.connect(db_file) as conn:
            run_row = conn.execute(
                "SELECT supervision_level, coverage, exit_status FROM runs WHERE run_id = 'run-stage3-demo'"
            ).fetchone()
            hook_rows = conn.execute(
                "SELECT hook_name, library, version, state, reason FROM run_hooks WHERE run_id = 'run-stage3-demo' ORDER BY hook_name"
            ).fetchall()

        assert run_row == (2, "FULL", 0)
        assert len(hook_rows) == 5
        by_name = {r[0]: r for r in hook_rows}
        assert by_name["httpx"][3] == "ACTIVE" and by_name["httpx"][2] is not None
        assert by_name["requests"][3] == "ACTIVE" and by_name["requests"][2] is not None
        assert by_name["openai"][3] == "ACTIVE" and by_name["openai"][2] is not None
        assert by_name["langchain"][3] == "ACTIVE" and by_name["langchain"][2] is not None
        assert by_name["langgraph"][3] == "ACTIVE" and by_name["langgraph"][2] is not None
    finally:
        llm_server.shutdown()
        llm_server.server_close()
        dummy_server.shutdown()
        dummy_server.server_close()


def test_forced_httpx_hook_failure_reports_and_stores_reduced_coverage(tmp_path: Path, monkeypatch, capsys):
    db_file = tmp_path / "stage3_reduced.db"
    broken_httpx_dir = tmp_path / "broken_httpx_pkg"
    broken_httpx_dir.mkdir(parents=True, exist_ok=True)
    # INTEGRATION(M1 -> M1): with lazy hook attachment, import a broken httpx module
    # during startup sitecustomize chaining so patching fails before the initial report.
    (broken_httpx_dir / "httpx.py").write_text(
        "class _FailPatchMeta(type):\n"
        "    def __setattr__(cls, name, value):\n"
        "        raise RuntimeError('forced httpx hook failure for Stage 3 test')\n"
        "class Client(metaclass=_FailPatchMeta):\n"
        "    def send(self, *args, **kwargs):\n"
        "        pass\n"
        "class AsyncClient:\n"
        "    async def send(self, *args, **kwargs):\n"
        "        pass\n",
        encoding="utf-8",
    )
    (broken_httpx_dir / "sitecustomize.py").write_text(
        "import httpx\n",
        encoding="utf-8",
    )

    existing_py = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{broken_httpx_dir}{os.pathsep}{existing_py}" if existing_py else str(broken_httpx_dir),
    )
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-stage3-reduced")

    rc = cli_main(["run", "--db", str(db_file), "--", "python", "-c", "x = 1"])
    assert rc == 0

    err = capsys.readouterr().err
    assert "[Agent Guardian] Coverage: REDUCED Level " in err
    assert "httpx=FAILED" in err
    assert "Coverage: FULL" not in err

    with sqlite3.connect(db_file) as conn:
        run_row = conn.execute(
            "SELECT supervision_level, coverage FROM runs WHERE run_id = 'run-stage3-reduced'"
        ).fetchone()
        httpx_row = conn.execute(
            "SELECT state, reason FROM run_hooks WHERE run_id = 'run-stage3-reduced' AND hook_name = 'httpx'"
        ).fetchone()

    assert run_row is not None and run_row[1] == "REDUCED"
    assert httpx_row is not None
    assert httpx_row[0] == "FAILED"
    assert "forced httpx hook failure" in (httpx_row[1] or "")


def test_unconfirmed_bootstrap_reports_unavailable_and_launcher_never_opens_sqlite_writable(
    tmp_path: Path,
    monkeypatch,
    capsys,
):
    db_file = tmp_path / "stage3_ro_check.db"
    connect_calls: list[tuple[tuple, dict]] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        connect_calls.append((args, kwargs))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(launcher.sqlite3, "connect", spy_connect)

    # 1. Supervised normal run: verify launcher's own SQLite connections are strictly mode=ro URI
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-ro-normal")
    rc = launcher.launch_agent(
        ["python", "-c", "x = 42"],
        db_path=db_file,
        connect_timeout=3.0,
    )
    assert rc == 0
    assert "Coverage: FULL" in capsys.readouterr().err
    assert len(connect_calls) >= 1
    for args, kwargs in connect_calls:
        assert kwargs.get("uri") is True
        assert str(args[0]).endswith("?mode=ro")

    # Verify _open_db_readonly physically rejects writes at SQLite engine level
    ro_conn = launcher._open_db_readonly(db_file)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro_conn.execute("DELETE FROM runs")
    finally:
        ro_conn.close()

    # 2. Normal Python command whose Supervisor never persists BOOTSTRAP_STATUS -> UNAVAILABLE timeout
    import subprocess
    import sys

    def noop_ready_spawner(_db: Path) -> subprocess.Popen[str]:
        # Emits GUARDIAN_READY on an ephemeral port without writing to _db so bootstrap never confirms
        return subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import socket, time; s=socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(5); "
                "print(f'GUARDIAN_READY port={s.getsockname()[1]}', flush=True); time.sleep(1.0); s.close()",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )

    connect_calls.clear()
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-ro-unconfirmed")
    rc_unconf = launcher.launch_agent(
        ["python", "-c", "x = 99"],
        db_path=db_file,
        connect_timeout=0.5,
        supervisor_spawner=noop_ready_spawner,
    )
    assert rc_unconf == 0
    err_unconf = capsys.readouterr().err
    assert "[Agent Guardian] Coverage: UNAVAILABLE cause: bootstrap did not confirm within 0.5s" in err_unconf
    assert "Coverage: FULL" not in err_unconf
    assert len(connect_calls) >= 1
    for args, kwargs in connect_calls:
        assert kwargs.get("uri") is True
        assert str(args[0]).endswith("?mode=ro")
