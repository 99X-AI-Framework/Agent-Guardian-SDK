"""Stage 4 unit and subprocess tests: unsupported interpreter modes, embedded binaries, and custom transports (REQ-1.5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3

import pytest

from agent_guardian.cli.compat_checks import (
    EMBEDDED_INTERPRETER_REASON,
    detect_unsupported_transports,
    inspect_command_compatibility,
)
from agent_guardian.cli.launcher import launch_agent
from agent_guardian.cli.main import main as cli_main


@pytest.mark.parametrize(
    ("argv", "expected_flags"),
    [
        (["python", "-I", "agent.py"], ("-I",)),
        (["python", "-E", "agent.py"], ("-E",)),
        (["python", "-S", "agent.py"], ("-S",)),
        (["python", "-IS", "agent.py"], ("-I", "-S")),
        (["python3", "-uEs", "-m", "my_agent"], ("-E",)),
        (["--", "python.exe", "-X", "utf8", "-I", "-c", "print(1)"], ("-I",)),
        (["uv", "run", "python", "-I", "app.py"], ("-I",)),
    ],
)
def test_argv_detection_flags_isolated_interpreter_modes(argv: list[str], expected_flags: tuple[str, ...]):
    res = inspect_command_compatibility(argv, env={})
    assert res.is_python_interpreter is True
    assert res.is_supported_launch is False
    assert res.isolated_flags == expected_flags
    assert res.unsupported_reason is not None
    assert "isolated interpreter mode" in res.unsupported_reason
    assert "bootstrap cannot load" in res.unsupported_reason


@pytest.mark.parametrize(
    "supported_argv",
    [
        ["python", "agent.py"],
        ["python", "-m", "my_package.agent"],
        ["python", "-m", "my_package.agent", "-I", "-E", "-S"],
        ["python", "agent.py", "-I", "-S"],
        ["python", "-u", "-X", "frozen_modules=on", "agent.py"],
        ["python", "-W", "ignore", "-c", "print('-I -E -S')"],
        ["uv", "run", "python", "-m", "demo.demo_agent"],
        ["poetry", "run", "python", "app.py"],
    ],
)
def test_argv_detection_supports_normal_python_and_dash_m_module(supported_argv: list[str]):
    # PYTHONNOUSERSITE is fine because Guardian injects via PYTHONPATH
    res = inspect_command_compatibility(supported_argv, env={"PYTHONNOUSERSITE": "1"})
    assert res.is_python_interpreter is True
    assert res.is_supported_launch is True
    assert res.isolated_flags == ()
    assert res.unsupported_reason is None
    assert res.safepath_note is None

    # PYTHONSAFEPATH produces an informational note without marking launch unsupported
    res_safe = inspect_command_compatibility(supported_argv, env={"PYTHONSAFEPATH": "1"})
    assert res_safe.is_supported_launch is True
    assert res_safe.safepath_note is not None
    assert "PYTHONSAFEPATH" in res_safe.safepath_note


def test_non_python_or_embedded_binary_classification():
    res = inspect_command_compatibility(["./frozen_agent_binary", "--config", "prod.yaml"], env={})
    assert res.is_python_interpreter is False
    assert res.is_supported_launch is True


def test_detect_unsupported_transports_distinguishes_direct_urllib3_from_requests():
    fake = object()
    assert detect_unsupported_transports({}) == []
    assert detect_unsupported_transports({"httpx": fake}) == []

    # urllib3 used directly WITHOUT requests -> reported
    assert detect_unsupported_transports({"urllib3": fake}) == ["urllib3"]

    # urllib3 loaded WITH requests -> NOT reported as unsupported
    assert detect_unsupported_transports({"urllib3": fake, "requests": fake}) == []

    # All known custom transports
    all_mods = {
        "aiohttp": fake,
        "urllib3": fake,
        "pycurl": fake,
        "curl_cffi": fake,
        "grpc": fake,
    }
    assert detect_unsupported_transports(all_mods) == [
        "aiohttp",
        "urllib3",
        "pycurl",
        "curl_cffi",
        "grpc",
    ]


def test_launcher_isolated_flag_prints_unsupported_unavailable_and_runs_fail_open(tmp_path: Path, capsys):
    db_file = tmp_path / "stage4_isolated.db"
    marker_file = tmp_path / "isolated_ran.txt"
    code = f"import pathlib; pathlib.Path({str(marker_file)!r}).write_text('ok', encoding='utf-8')"

    rc = cli_main(["run", "--db", str(db_file), "--", "python", "-I", "-c", code])
    assert rc == 0
    assert marker_file.read_text(encoding="utf-8") == "ok"

    err = capsys.readouterr().err
    assert "[Agent Guardian] Unsupported: isolated interpreter mode (-I): bootstrap cannot load" in err
    assert "[Agent Guardian] Coverage: UNAVAILABLE cause: isolated interpreter mode (-I): bootstrap cannot load" in err
    assert "Coverage: FULL" not in err


def test_launcher_reports_embedded_or_non_python_when_worker_never_confirms(tmp_path: Path, capsys):
    db_file = tmp_path / "stage4_non_python.db"
    non_py_cmd = ["cmd", "/c", "echo", "native-ok"] if os.name == "nt" else ["sh", "-c", "echo native-ok"]

    rc = launch_agent(non_py_cmd, db_path=db_file, connect_timeout=0.5)
    assert rc == 0

    err = capsys.readouterr().err
    assert f"[Agent Guardian] Unsupported: {EMBEDDED_INTERPRETER_REASON}" in err
    assert f"[Agent Guardian] Coverage: UNAVAILABLE cause: {EMBEDDED_INTERPRETER_REASON}" in err
    assert "Coverage: FULL" not in err


def test_subprocess_simulated_unsupported_transports_via_sys_modules_reported_and_stored(
    tmp_path: Path,
    monkeypatch,
    capsys,
):
    db_file = tmp_path / "stage4_transports.db"
    monkeypatch.setenv("GUARDIAN_RUN_ID", "run-stage4-transports")

    # Simulate an aiohttp-free fake transport module via sys.modules injection inside the child agent
    agent_code = (
        "import sys, types\n"
        "sys.modules.pop('requests', None)\n"
        "sys.modules['aiohttp'] = types.ModuleType('aiohttp')\n"
        "sys.modules['pycurl'] = types.ModuleType('pycurl')\n"
        "sys.modules['urllib3'] = types.ModuleType('urllib3')\n"
    )
    rc = cli_main(["run", "--db", str(db_file), "--", "python", "-c", agent_code])
    assert rc == 0

    err = capsys.readouterr().err
    assert "[Agent Guardian] Warning: unsupported transport(s) detected:" in err
    assert "aiohttp" in err
    assert "pycurl" in err
    assert "urllib3" in err

    with sqlite3.connect(db_file) as conn:
        raw_unsup = conn.execute(
            "SELECT unsupported_transports FROM runs WHERE run_id = 'run-stage4-transports'"
        ).fetchone()[0]

    stored = json.loads(raw_unsup)
    assert "aiohttp" in stored
    assert "pycurl" in stored
    assert "urllib3" in stored
