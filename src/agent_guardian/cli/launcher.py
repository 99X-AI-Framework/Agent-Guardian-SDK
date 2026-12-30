"""Process launcher for Agent Guardian: spawns Supervisor and runs agent with zero-code injection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence
import uuid

from agent_guardian.bootstrap.directive_client import (
    LOSS_POLICY_FAIL_SAFE,
)
from agent_guardian.bootstrap.hook_report import (
    PROTOCOL_V1_0_UNAVAILABLE_NOTE,
    HookStatus,
    evaluate_hook_report,
    format_coverage_line,
    format_unavailable_line,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import DEFAULT_MAX_OUTPUT_CHARS
from agent_guardian.bootstrap.sender import DEFAULT_CONNECT_TIMEOUT_SEC
from agent_guardian.cli.compat_checks import (
    EMBEDDED_INTERPRETER_REASON,
    format_unsupported_mode_line,
    format_unsupported_transports_warning,
    inspect_command_compatibility,
)


READY_PATTERN = re.compile(r"GUARDIAN_READY\b[^\r\n]*?\bport=(\d+)")
DEFAULT_DIRECTIVE_TIMEOUT_ENV = "30"
DEFAULT_HEARTBEAT_INTERVAL_ENV = "5"
_WINDOWS_CTRL_C_EXIT_CODES = frozenset({0xC000013A, -1073741510})


def parse_ready_line(line: str) -> tuple[int, bool] | None:
    """Parse a Supervisor GUARDIAN_READY line into (port, directives_enabled)."""
    match = READY_PATTERN.search(line)
    if match is None:
        return None
    port = int(match.group(1))
    tail_line = line[match.start() :].splitlines()[0]
    tokens = tail_line.split()
    directives_enabled = "directives=1" in tokens
    return port, directives_enabled


class _SignalTermination(BaseException):
    """Internal signal exception used to unwind launch_agent cleanly on SIGTERM (REQ-1.8)."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"terminated by signal {signum}")
        self.signum = int(signum)


def _terminate_agent_process(
    proc: subprocess.Popen[Any] | None,
    grace_timeout: float = 5.0,
) -> tuple[int | None, bool]:
    """Forward termination to the child agent, wait bounded time, then kill (REQ-1.8).

    Returns (returncode, forced_by_launcher).
    """
    if proc is None:
        return None, False
    existing_rc = proc.poll()
    if existing_rc is not None:
        return int(existing_rc), False

    bounded_wait = max(0.05, float(grace_timeout))
    try:
        proc.terminate()
    except OSError:
        pass

    try:
        rc = proc.wait(timeout=bounded_wait)
        return int(rc), True
    except subprocess.TimeoutExpired:
        pass

    try:
        proc.kill()
    except OSError:
        pass
    try:
        rc = proc.wait(timeout=1.0)
        return int(rc), True
    except subprocess.TimeoutExpired:
        return proc.poll(), True


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from CLI flag, GUARDIAN_DB_PATH, or default."""
    raw = db_path or os.environ.get("GUARDIAN_DB_PATH") or (Path.home() / ".agent-guardian" / "guardian.db")
    resolved = Path(raw).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def generate_run_token() -> str:
    """Generate a cryptographically random per-run authentication token (REQ-5.4, SRS 5.3)."""
    return secrets.token_urlsafe(32)


def _build_supervisor_env(run_token: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[2])
    existing = env.get("PYTHONPATH", "")
    if src_dir not in existing.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    if run_token is not None:
        # REQ-5.4, SRS 5.3: pass per-run token via environment (never printed or placed on public argv).
        env["GUARDIAN_RUN_TOKEN"] = str(run_token)
    return env


def _stderr_for_subprocess() -> Any:
    """Return sys.stderr if backed by an OS file descriptor, else None (inherit OS stderr)."""
    try:
        sys.stderr.fileno()
        return sys.stderr
    except Exception:
        return None


def _supervisor_supported_options() -> frozenset[str]:
    """Return CLI option flags supported by supervisor.main.build_parser(), if exposed."""
    try:
        from agent_guardian.supervisor import main as supervisor_main

        build_parser_fn = getattr(supervisor_main, "build_parser", None)
        if not callable(build_parser_fn):
            return frozenset()
        parser = build_parser_fn()
        option_map = getattr(parser, "_option_string_actions", None)
        if isinstance(option_map, dict):
            return frozenset(str(k) for k in option_map.keys())
        opts: set[str] = set()
        for action in getattr(parser, "_actions", ()) or ():
            for opt in getattr(action, "option_strings", ()) or ():
                opts.add(str(opt))
        return frozenset(opts)
    except Exception:
        return frozenset()


def _build_supervisor_command(
    db_path: Path,
    *,
    run_id: str | None = None,
    require_auth: bool = False,
) -> list[str]:
    """Build the Supervisor subprocess command, adding --run-id/--require-auth only if supported."""
    cmd = [
        sys.executable,
        "-m",
        "agent_guardian.supervisor.main",
        "--port",
        "0",
        "--db",
        str(db_path),
    ]
    supported = _supervisor_supported_options()
    if run_id is not None and "--run-id" in supported:
        cmd.extend(["--run-id", str(run_id)])
    if require_auth and "--require-auth" in supported:
        cmd.append("--require-auth")
    return cmd


def _spawn_supervisor_default(
    db_path: Path,
    run_token: str | None = None,
    *,
    run_id: str | None = None,
) -> subprocess.Popen[str]:
    cmd = _build_supervisor_command(
        db_path,
        run_id=run_id,
        require_auth=(run_token is not None),
    )
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=_stderr_for_subprocess(),
        text=True,
        bufsize=1,
        env=_build_supervisor_env(run_token=run_token),
    )


def _wait_for_supervisor_ready(
    proc: subprocess.Popen[str], timeout: float
) -> tuple[int | None, bool, str | None]:
    """Wait up to timeout seconds for Supervisor stdout to emit 'GUARDIAN_READY port=<port> [directives=1]'.

    Returns (port, directives_enabled, None) on success, or (None, False, cause) on timeout/early exit.
    """
    ready_holder: list[tuple[int, bool]] = []
    done_event = threading.Event()

    def _reader() -> None:
        try:
            if proc.stdout is None:
                return
            for line in proc.stdout:
                parsed = parse_ready_line(line)
                if parsed is not None:
                    ready_holder.append(parsed)
                    break
        except Exception:
            pass
        finally:
            done_event.set()

    reader_thread = threading.Thread(target=_reader, name="guardian-ready-reader", daemon=True)
    reader_thread.start()
    finished = done_event.wait(timeout=max(0.05, float(timeout)))
    if ready_holder:
        port, directives_enabled = ready_holder[0]
        return port, directives_enabled, None
    if not finished:
        return None, False, "timed out waiting for GUARDIAN_READY"
    exit_code = proc.poll()
    if exit_code is None:
        try:
            exit_code = proc.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            exit_code = None
    if exit_code is not None:
        return None, False, f"Supervisor exited early with exit code {exit_code}"
    return None, False, "Supervisor closed stdout before emitting GUARDIAN_READY"


def _wait_for_supervisor_port(
    proc: subprocess.Popen[str], timeout: float
) -> tuple[int | None, str | None]:
    """Wait up to timeout seconds for Supervisor stdout to emit 'GUARDIAN_READY port=<port>'."""
    port, _directives_enabled, cause = _wait_for_supervisor_ready(proc, timeout)
    return port, cause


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
    """REQ-1.1: Resolve bare Python names on PATH to their full executable path; leave other commands unchanged."""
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
        else:
            cmd[0] = resolved
    return cmd


def _open_db_readonly(db_path: Path) -> sqlite3.Connection:
    """REQ-4.3: Open SQLite strictly read-only (URI mode=ro); Launcher must never write to SQLite."""
    ro_uri = f"{db_path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(ro_uri, uri=True, timeout=1.0)


def _parse_stored_transports(raw_json: Any) -> list[str]:
    if not raw_json or not isinstance(raw_json, str):
        return []
    try:
        parsed = json.loads(raw_json)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(x) for x in parsed if isinstance(x, str) and x]


def _emit_new_transport_warnings(
    transports: Sequence[str],
    warned_transports: set[str],
    warned_lock: threading.Lock,
) -> None:
    with warned_lock:
        fresh = [t for t in transports if t not in warned_transports]
        if not fresh:
            return
        warned_transports.update(fresh)
    print(format_unsupported_transports_warning(fresh), file=sys.stderr, flush=True)


def _read_bootstrap_record_readonly(
    db_path: Path,
    run_id: str,
) -> tuple[int | None, str | None, list[HookStatus], list[str]] | None:
    """Query runs and run_hooks read-only for run_id's BOOTSTRAP_STATUS record."""
    if not db_path.exists():
        return None
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_db_readonly(db_path)
        run_row = conn.execute(
            "SELECT supervision_level, coverage, unsupported_transports FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if run_row is None or (run_row[0] is None and run_row[1] is None):
            return None
        hook_rows = conn.execute(
            "SELECT hook_name, library, version, state, reason FROM run_hooks WHERE run_id = ? ORDER BY rowid ASC",
            (run_id,),
        ).fetchall()
        hooks = [
            HookStatus(
                hook_name=str(r[0]),
                library=str(r[1]),
                detected_version=str(r[2]) if r[2] is not None else None,
                state=str(r[3]),
                reason=str(r[4]) if r[4] is not None else None,
            )
            for r in hook_rows
        ]
        transports = _parse_stored_transports(run_row[2])
        return (run_row[0], run_row[1], hooks, transports)
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _warn_post_run_unsupported_transports_readonly(
    db_path: Path,
    run_id: str,
    warned_transports: set[str],
    warned_lock: threading.Lock,
    timeout: float = 0.5,
) -> None:
    """REQ-1.5, REQ-4.3: After agent exit, poll runs read-only briefly for RUN_END unsupported_transports."""
    if not db_path.exists():
        return
    deadline = time.monotonic() + max(0.05, timeout)
    while time.monotonic() < deadline:
        conn: sqlite3.Connection | None = None
        try:
            conn = _open_db_readonly(db_path)
            row = conn.execute(
                "SELECT ended_at, unsupported_transports FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is not None and row[0] is not None:
                transports = _parse_stored_transports(row[1])
                if transports:
                    _emit_new_transport_warnings(transports, warned_transports, warned_lock)
                return
        except sqlite3.Error:
            return
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        time.sleep(0.02)


def _poll_bootstrap_confirmation(
    *,
    db_path: Path,
    run_id: str,
    connect_timeout: float,
    protocol_version: str,
    is_python_interpreter: bool,
    warned_transports: set[str],
    warned_lock: threading.Lock,
    agent_proc: subprocess.Popen[Any],
    stop_event: threading.Event,
) -> None:
    """REQ-1.3..REQ-1.5, SRS 3.1.1, SRS 4.1: Poll SQLite read-only until worker confirms or connect_timeout expires."""
    bounded_timeout = max(0.05, float(connect_timeout))
    deadline = time.monotonic() + bounded_timeout
    post_exit_deadline: float | None = None

    while not stop_event.is_set():
        record = _read_bootstrap_record_readonly(db_path, run_id)
        if record is not None:
            stored_level, _stored_coverage, hooks, transports = record
            evaluation = evaluate_hook_report(
                hooks,
                checkpointer_detected=(stored_level == 3),
            )
            print(format_coverage_line(evaluation), file=sys.stderr, flush=True)
            if transports:
                _emit_new_transport_warnings(transports, warned_transports, warned_lock)
            return

        now = time.monotonic()
        if now >= deadline:
            break

        if agent_proc.poll() is not None:
            if post_exit_deadline is None:
                post_exit_deadline = min(deadline, now + 0.4)
            elif now >= post_exit_deadline:
                break

        stop_event.wait(timeout=0.025)

    if stop_event.is_set():
        return

    if not is_python_interpreter:
        print(format_unsupported_mode_line(EMBEDDED_INTERPRETER_REASON), file=sys.stderr, flush=True)
        print(format_unavailable_line(EMBEDDED_INTERPRETER_REASON), file=sys.stderr, flush=True)
        return

    if protocol_version == "1.0":
        cause = PROTOCOL_V1_0_UNAVAILABLE_NOTE
    else:
        cause = f"bootstrap did not confirm within {connect_timeout:.1f}s"
    print(format_unavailable_line(cause), file=sys.stderr, flush=True)


def build_agent_env(
    port: int | None,
    run_id: str | None,
    base_env: dict[str, str] | None = None,
    db_path: str | Path | None = None,
    connect_timeout: float | None = DEFAULT_CONNECT_TIMEOUT_SEC,
    max_output_chars: int | None = None,
    protocol_version: str | None = None,
    run_token: str | None = None,
    *,
    directives_enabled: bool = False,
    directive_timeout: float | int | None = None,
    supervisor_loss_policy: str | None = None,
    heartbeat_interval: float | int | None = None,
    gated_tools: Sequence[str] | None = None,
) -> dict[str, str]:
    """Prepare the child agent environment with PYTHONPATH injection and GUARDIAN_* variables."""
    env = dict(base_env if base_env is not None else os.environ)
    if port is None or run_id is None:
        env.pop("GUARDIAN_PORT", None)
        env.pop("GUARDIAN_RUN_ID", None)
        env.pop("GUARDIAN_RUN_TOKEN", None)
        env.pop("GUARDIAN_DIRECTIVE_PORT", None)
        env.pop("GUARDIAN_TELEMETRY_AUTH", None)
        env.pop("GUARDIAN_DIRECTIVE_TIMEOUT_SEC", None)
        env.pop("GUARDIAN_SUPERVISOR_LOSS_POLICY", None)
        env.pop("GUARDIAN_HEARTBEAT_INTERVAL_SEC", None)
        env.pop("GUARDIAN_GATED_TOOLS", None)
        env.pop("GUARDIAN_CONNECT_TIMEOUT_SEC", None)
        env.pop("GUARDIAN_MAX_OUTPUT_CHARS", None)
        env.pop("GUARDIAN_PROTOCOL_VERSION", None)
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
    if run_token is not None:
        # REQ-5.4: pass per-run auth token to worker; sitecustomize.py pops it immediately on startup.
        env["GUARDIAN_RUN_TOKEN"] = str(run_token)
    if connect_timeout is not None:
        # SRS 5.1: propagate configured IPC connect timeout to worker bootstrap.
        env["GUARDIAN_CONNECT_TIMEOUT_SEC"] = str(connect_timeout)
    # REQ-4.1, REQ-6.4: propagate output_sample truncation bound (default 500).
    # TODO(M3): Stage 11 wires this to the policy value max_comparison_output_chars.
    if max_output_chars is not None:
        env["GUARDIAN_MAX_OUTPUT_CHARS"] = str(max_output_chars)
    elif "GUARDIAN_MAX_OUTPUT_CHARS" not in env:
        env["GUARDIAN_MAX_OUTPUT_CHARS"] = str(DEFAULT_MAX_OUTPUT_CHARS)
    # REQ-1.3, REQ-5.5: default launched runs to protocol "1.1" so BOOTSTRAP_STATUS is reported.
    if protocol_version is not None:
        env["GUARDIAN_PROTOCOL_VERSION"] = str(protocol_version)
    elif "GUARDIAN_PROTOCOL_VERSION" not in env:
        env["GUARDIAN_PROTOCOL_VERSION"] = "1.1"
    if db_path is not None:
        env["GUARDIAN_DB_PATH"] = str(db_path)

    if directives_enabled:
        env["GUARDIAN_DIRECTIVE_PORT"] = str(port)
        env["GUARDIAN_TELEMETRY_AUTH"] = "1"
        if directive_timeout is not None:
            env["GUARDIAN_DIRECTIVE_TIMEOUT_SEC"] = str(directive_timeout)
        elif not env.get("GUARDIAN_DIRECTIVE_TIMEOUT_SEC"):
            env["GUARDIAN_DIRECTIVE_TIMEOUT_SEC"] = DEFAULT_DIRECTIVE_TIMEOUT_ENV
        if supervisor_loss_policy is not None:
            env["GUARDIAN_SUPERVISOR_LOSS_POLICY"] = str(supervisor_loss_policy)
        elif not env.get("GUARDIAN_SUPERVISOR_LOSS_POLICY"):
            env["GUARDIAN_SUPERVISOR_LOSS_POLICY"] = LOSS_POLICY_FAIL_SAFE
        if heartbeat_interval is not None:
            env["GUARDIAN_HEARTBEAT_INTERVAL_SEC"] = str(heartbeat_interval)
        elif not env.get("GUARDIAN_HEARTBEAT_INTERVAL_SEC"):
            env["GUARDIAN_HEARTBEAT_INTERVAL_SEC"] = DEFAULT_HEARTBEAT_INTERVAL_ENV
        if gated_tools is not None:
            env["GUARDIAN_GATED_TOOLS"] = json.dumps([str(t) for t in gated_tools])
        elif not env.get("GUARDIAN_GATED_TOOLS"):
            env["GUARDIAN_GATED_TOOLS"] = "[]"
    else:
        env.pop("GUARDIAN_DIRECTIVE_PORT", None)
        env.pop("GUARDIAN_TELEMETRY_AUTH", None)
        env.pop("GUARDIAN_DIRECTIVE_TIMEOUT_SEC", None)
        env.pop("GUARDIAN_SUPERVISOR_LOSS_POLICY", None)
        env.pop("GUARDIAN_GATED_TOOLS", None)

    return env


def launch_agent(
    command: Sequence[str],
    *,
    db_path: str | Path | None = None,
    connect_timeout: float = 5.0,
    max_output_chars: int | None = None,
    terminate_timeout: float = 5.0,
    run_id: str | None = None,
    run_token: str | None = None,
    directive_timeout: float | int | None = None,
    supervisor_loss_policy: str | None = None,
    heartbeat_interval: float | int | None = None,
    gated_tools: Sequence[str] | None = None,
    supervisor_spawner: Callable[[Path], subprocess.Popen[str]] | None = None,
) -> int:
    """Spawn Supervisor, perform readiness handshake (failing open on timeout), and execute the agent."""
    resolved_cmd = _resolve_agent_command(command)
    compat = inspect_command_compatibility(resolved_cmd, os.environ)
    resolved_db = resolve_db_path(db_path)
    resolved_run_id = run_id or os.environ.get("GUARDIAN_RUN_ID") or f"run-{uuid.uuid4().hex[:8]}"
    resolved_token = run_token if run_token is not None else generate_run_token()

    spawner = supervisor_spawner
    supervisor_proc: subprocess.Popen[str] | None = None
    agent_proc: subprocess.Popen[Any] | None = None
    confirm_thread: threading.Thread | None = None
    confirm_stop_event = threading.Event()
    warned_transports: set[str] = set()
    warned_lock = threading.Lock()
    interrupted = False
    port: int | None = None
    directives_enabled = False
    failure_cause: str | None = None

    previous_sigterm: Any = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        try:
            previous_sigterm = signal.getsignal(signal.SIGTERM)

            def _handle_sigterm(signum: int, _frame: Any) -> None:
                raise _SignalTermination(signum)

            signal.signal(signal.SIGTERM, _handle_sigterm)
            installed_sigterm = True
        except (ValueError, OSError):
            installed_sigterm = False

    try:
        if compat.safepath_note:
            print(compat.safepath_note, file=sys.stderr, flush=True)

        if not compat.is_supported_launch:
            # REQ-1.5: detect -I / -E / -S before launch, label coverage UNAVAILABLE, and run agent fail-open.
            reason = compat.unsupported_reason or "isolated interpreter mode: bootstrap cannot load"
            print(format_unsupported_mode_line(reason), file=sys.stderr, flush=True)
            print(format_unavailable_line(reason), file=sys.stderr, flush=True)
            agent_env = build_agent_env(port=None, run_id=None)
            active_protocol_version = "1.0"
        else:
            try:
                if spawner is None:
                    supervisor_proc = _spawn_supervisor_default(
                        resolved_db,
                        run_token=resolved_token,
                        run_id=resolved_run_id,
                    )
                else:
                    supervisor_proc = spawner(resolved_db)
                port, directives_enabled, failure_cause = _wait_for_supervisor_ready(
                    supervisor_proc,
                    timeout=connect_timeout,
                )
                if supervisor_proc.stdout is not None:
                    try:
                        supervisor_proc.stdout.close()
                    except Exception:
                        pass
            except Exception as exc:
                failure_cause = f"failed to spawn Supervisor ({type(exc).__name__}: {exc})"
                port = None
                directives_enabled = False

            if port is None:
                cause_text = failure_cause or "unknown readiness failure"
                print(
                    f"[Agent Guardian] Coverage: UNAVAILABLE cause: Supervisor not ready ({cause_text}). Launching agent unsupervised (fail-open).",
                    file=sys.stderr,
                    flush=True,
                )
                _cleanup_supervisor(supervisor_proc, graceful_timeout=0.1)
                supervisor_proc = None
                agent_env = build_agent_env(port=None, run_id=None)
                active_protocol_version = "1.0"
            else:
                agent_env = build_agent_env(
                    port=port,
                    run_id=resolved_run_id,
                    db_path=resolved_db,
                    connect_timeout=connect_timeout,
                    max_output_chars=max_output_chars,
                    run_token=resolved_token,
                    directives_enabled=directives_enabled,
                    directive_timeout=directive_timeout,
                    supervisor_loss_policy=supervisor_loss_policy,
                    heartbeat_interval=heartbeat_interval,
                    gated_tools=gated_tools,
                )
                active_protocol_version = agent_env.get("GUARDIAN_PROTOCOL_VERSION", "1.1")

        # REQ-1.8: use Popen + poll/sleep slices so Ctrl+C (Windows sigint_event & POSIX EINTR)
        # and SIGTERM wake immediately and cleanly terminate child and Supervisor.
        agent_proc = subprocess.Popen(resolved_cmd, env=agent_env)
        if port is not None:
            confirm_thread = threading.Thread(
                target=_poll_bootstrap_confirmation,
                kwargs={
                    "db_path": resolved_db,
                    "run_id": resolved_run_id,
                    "connect_timeout": connect_timeout,
                    "protocol_version": active_protocol_version,
                    "is_python_interpreter": compat.is_python_interpreter,
                    "warned_transports": warned_transports,
                    "warned_lock": warned_lock,
                    "agent_proc": agent_proc,
                    "stop_event": confirm_stop_event,
                },
                name="guardian-bootstrap-confirm",
                daemon=True,
            )
            confirm_thread.start()

        while True:
            rc = agent_proc.poll()
            if rc is not None:
                if confirm_thread is not None:
                    confirm_thread.join(timeout=max(0.2, float(connect_timeout) + 0.5))
                if port is not None:
                    _warn_post_run_unsupported_transports_readonly(
                        resolved_db,
                        resolved_run_id,
                        warned_transports,
                        warned_lock,
                    )
                return int(rc)
            time.sleep(0.05)
    except KeyboardInterrupt:
        interrupted = True
        child_rc, forced = _terminate_agent_process(agent_proc, grace_timeout=terminate_timeout)
        if os.name == "nt":
            if not forced and child_rc is not None and child_rc not in _WINDOWS_CTRL_C_EXIT_CODES:
                return int(child_rc)
            return 130
        if child_rc is not None and child_rc >= 0:
            return int(child_rc)
        return 130
    except _SignalTermination as sig_exc:
        interrupted = True
        child_rc, forced = _terminate_agent_process(agent_proc, grace_timeout=terminate_timeout)
        if os.name == "nt":
            if not forced and child_rc is not None:
                return int(child_rc)
            return 128 + sig_exc.signum
        if child_rc is not None and child_rc >= 0:
            return int(child_rc)
        return 128 + sig_exc.signum
    finally:
        confirm_stop_event.set()
        if confirm_thread is not None and confirm_thread.is_alive():
            confirm_thread.join(timeout=0.2)
        if installed_sigterm:
            try:
                signal.signal(signal.SIGTERM, previous_sigterm)
            except (ValueError, OSError):
                pass
        if agent_proc is not None and agent_proc.poll() is None:
            _terminate_agent_process(agent_proc, grace_timeout=1.0)
        _cleanup_supervisor(supervisor_proc, graceful_timeout=0.25 if interrupted else 5.0)
