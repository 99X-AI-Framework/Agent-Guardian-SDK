"""Process launcher for Agent Guardian: spawns Supervisor and runs agent with zero-code injection."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from typing import Callable, Sequence
import uuid

from agent_guardian.bootstrap.hooks.langchain_callbacks import DEFAULT_MAX_OUTPUT_CHARS
from agent_guardian.bootstrap.sender import DEFAULT_CONNECT_TIMEOUT_SEC


READY_PATTERN = re.compile(r"GUARDIAN_READY\s+port=(\d+)")


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from CLI flag, GUARDIAN_DB_PATH, or default."""
    raw = db_path or os.environ.get("GUARDIAN_DB_PATH") or (Path.home() / ".agent-guardian" / "guardian.db")
    resolved = Path(raw).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _build_supervisor_env() -> dict[str, str]:
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[2])
    existing = env.get("PYTHONPATH", "")
    if src_dir not in existing.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return env


def _spawn_supervisor_default(db_path: Path) -> subprocess.Popen[str]:
    cmd = [
        sys.executable,
        "-m",
        "agent_guardian.supervisor.main",
        "--port",
        "0",
        "--db",
        str(db_path),
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
        env=_build_supervisor_env(),
    )


def _wait_for_supervisor_port(
    proc: subprocess.Popen[str], timeout: float
) -> tuple[int | None, str | None]:
    """Wait up to timeout seconds for Supervisor stdout to emit 'GUARDIAN_READY port=<port>'.

    Returns (port, None) on success, or (None, cause) explaining timeout vs. early exit.
    """
    port_holder: list[int] = []
    done_event = threading.Event()

    def _reader() -> None:
        try:
            if proc.stdout is None:
                return
            for line in proc.stdout:
                match = READY_PATTERN.search(line)
                if match:
                    port_holder.append(int(match.group(1)))
                    break
        except Exception:
            pass
        finally:
            done_event.set()

    reader_thread = threading.Thread(target=_reader, name="guardian-ready-reader", daemon=True)
    reader_thread.start()
    finished = done_event.wait(timeout=max(0.05, float(timeout)))
    if port_holder:
        return port_holder[0], None
    if not finished:
        return None, "timed out waiting for GUARDIAN_READY"
    exit_code = proc.poll()
    if exit_code is None:
        try:
            exit_code = proc.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            exit_code = None
    if exit_code is not None:
        return None, f"Supervisor exited early with exit code {exit_code}"
    return None, "Supervisor closed stdout before emitting GUARDIAN_READY"


def _cleanup_supervisor(proc: subprocess.Popen[str] | None, graceful_timeout: float = 5.0) -> None:
    """Cleanly wait for or terminate the Supervisor subprocess."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                proc.wait(timeout=graceful_timeout)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
    except Exception:
        pass
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass


_PYTHON_COMMAND_NAMES = frozenset({"python", "python3", "python.exe", "python3.exe"})


def _is_windows_store_stub(resolved_path: str) -> bool:
    """Return True when a Windows PATH entry is an uninstalled 0-byte WindowsApps Store stub."""
    if os.name != "nt":
        return False
    if "\\microsoft\\windowsapps\\" not in os.path.normcase(resolved_path):
        return False
    try:
        return os.stat(resolved_path).st_size == 0
    except OSError:
        return True


def _resolve_agent_command(command: Sequence[str]) -> list[str]:
    """REQ-1.1: Pass the agent command unchanged when resolvable on PATH; substitute sys.executable only when missing."""
    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("No agent command provided")

    exe = cmd[0]
    if exe.lower() in _PYTHON_COMMAND_NAMES:
        resolved = shutil.which(exe)
        if resolved is None or _is_windows_store_stub(resolved):
            print(
                f"[Agent Guardian] '{exe}' not found on PATH; using {sys.executable}",
                file=sys.stderr,
                flush=True,
            )
            cmd[0] = sys.executable
    return cmd


def build_agent_env(
    port: int | None,
    run_id: str | None,
    base_env: dict[str, str] | None = None,
    db_path: str | Path | None = None,
    connect_timeout: float | None = DEFAULT_CONNECT_TIMEOUT_SEC,
    max_output_chars: int | None = None,
) -> dict[str, str]:
    """Prepare the child agent environment with PYTHONPATH injection and GUARDIAN_* variables."""
    env = dict(base_env if base_env is not None else os.environ)
    if port is None or run_id is None:
        env.pop("GUARDIAN_PORT", None)
        env.pop("GUARDIAN_RUN_ID", None)
        env.pop("GUARDIAN_CONNECT_TIMEOUT_SEC", None)
        env.pop("GUARDIAN_MAX_OUTPUT_CHARS", None)
        return env

    inject_dir = str(Path(__file__).resolve().parents[1] / "bootstrap" / "inject")
    src_dir = str(Path(__file__).resolve().parents[2])
    existing_py = env.get("PYTHONPATH", "")
    parts = [inject_dir, src_dir]
    if existing_py:
        parts.append(existing_py)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["GUARDIAN_PORT"] = str(port)
    env["GUARDIAN_RUN_ID"] = str(run_id)
    if connect_timeout is not None:
        # SRS 5.1: propagate configured IPC connect timeout to worker bootstrap.
        env["GUARDIAN_CONNECT_TIMEOUT_SEC"] = str(connect_timeout)
    # REQ-4.1, REQ-6.4: propagate output_sample truncation bound (default 500).
    # TODO(M3): Stage 11 wires this to the policy value max_comparison_output_chars.
    if max_output_chars is not None:
        env["GUARDIAN_MAX_OUTPUT_CHARS"] = str(max_output_chars)
    elif "GUARDIAN_MAX_OUTPUT_CHARS" not in env:
        env["GUARDIAN_MAX_OUTPUT_CHARS"] = str(DEFAULT_MAX_OUTPUT_CHARS)
    if db_path is not None:
        env["GUARDIAN_DB_PATH"] = str(db_path)
    return env


def launch_agent(
    command: Sequence[str],
    *,
    db_path: str | Path | None = None,
    connect_timeout: float = 5.0,
    max_output_chars: int | None = None,
    run_id: str | None = None,
    supervisor_spawner: Callable[[Path], subprocess.Popen[str]] | None = None,
) -> int:
    """Spawn Supervisor, perform readiness handshake (failing open on timeout), and execute the agent."""
    resolved_cmd = _resolve_agent_command(command)
    resolved_db = resolve_db_path(db_path)
    resolved_run_id = run_id or os.environ.get("GUARDIAN_RUN_ID") or f"run-{uuid.uuid4().hex[:8]}"

    spawner = supervisor_spawner or _spawn_supervisor_default
    supervisor_proc: subprocess.Popen[str] | None = None
    port: int | None = None
    failure_cause: str | None = None

    try:
        try:
            supervisor_proc = spawner(resolved_db)
            port, failure_cause = _wait_for_supervisor_port(supervisor_proc, timeout=connect_timeout)
            if supervisor_proc.stdout is not None:
                try:
                    supervisor_proc.stdout.close()
                except Exception:
                    pass
        except Exception as exc:
            failure_cause = f"failed to spawn Supervisor ({type(exc).__name__}: {exc})"
            port = None

        if port is None:
            cause_text = failure_cause or "unknown readiness failure"
            print(
                f"[Agent Guardian] Coverage: UNAVAILABLE (Supervisor failed to confirm ready within {connect_timeout:.1f}s: {cause_text}). Launching agent unsupervised (fail-open).",
                file=sys.stderr,
                flush=True,
            )
            _cleanup_supervisor(supervisor_proc, graceful_timeout=0.1)
            supervisor_proc = None
            agent_env = build_agent_env(port=None, run_id=None)
        else:
            agent_env = build_agent_env(
                port=port,
                run_id=resolved_run_id,
                db_path=resolved_db,
                connect_timeout=connect_timeout,
                max_output_chars=max_output_chars,
            )

        completed = subprocess.run(resolved_cmd, env=agent_env)
        return int(completed.returncode)
    finally:
        _cleanup_supervisor(supervisor_proc)
