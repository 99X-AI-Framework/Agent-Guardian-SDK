"""Zero-code startup injection hook loaded automatically by Python via PYTHONPATH.

Limitation (REQ-1.8): os._exit() terminates the OS process immediately without invoking
Python atexit handlers, so RUN_END cannot be emitted when an agent invokes os._exit().
"""

from __future__ import annotations

import builtins
import functools
import importlib.machinery
import importlib.util
import opcode
import os
from pathlib import Path
import sys
import threading
from typing import Any


_ACTIVE_WORKER: Any = None
_BOOTSTRAP_HOOK_STATUSES: list[Any] = []
_EXIT_HOOKS_INSTALLED = False
_RETURN_OPCODES = frozenset(
    code
    for code in (opcode.opmap.get("RETURN_VALUE"), opcode.opmap.get("RETURN_CONST"))
    if code is not None
)


def _log_bootstrap_warning(message: str, exc: BaseException | None = None) -> None:
    """Log a non-fatal bootstrap warning via bootstrap.safety when available, never raising."""
    try:
        from agent_guardian.bootstrap.safety import log_telemetry_warning

        log_telemetry_warning(message, exc)
        return
    except Exception:
        pass
    try:
        detail = f"{message}: {exc}" if exc is not None else message
        print(f"[Agent Guardian Warning] {detail}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _normalize_exit_code(code: Any) -> int:
    """Normalize sys.exit / SystemExit code per CPython rules: None -> 0, int -> int, non-int -> 1."""
    if code is None:
        return 0
    if isinstance(code, int):
        return int(code)
    return 1


def _install_exit_status_hooks(worker: Any) -> None:
    """REQ-1.8: Record intended agent exit code from sys.exit, SystemExit, and uncaught exceptions.

    Never alters the actual exit behaviour or exception traceback of the agent.
    Note: os._exit() bypasses Python shutdown/atexit and cannot be intercepted in-process.
    """
    global _EXIT_HOOKS_INSTALLED
    if _EXIT_HOOKS_INSTALLED or worker is None:
        return

    orig_system_exit = builtins.SystemExit
    orig_sys_exit = sys.exit
    orig_excepthook = sys.excepthook
    worker_shutdown_code = getattr(getattr(worker, "shutdown", None), "__code__", None)

    def _arm_exit_tracking(raw_code: Any) -> None:
        try:
            if threading.current_thread() is not threading.main_thread():
                return
            worker.record_exit_status(_normalize_exit_code(raw_code))
            if sys.gettrace() is None:

                def _root_trace(frame: Any, event: str, arg: Any) -> Any:
                    try:
                        if worker_shutdown_code is not None and frame.f_code is worker_shutdown_code:
                            return None
                        if event == "exception" and isinstance(arg[1], orig_system_exit):
                            worker.record_exit_status(_normalize_exit_code(arg[1].code))
                        elif event == "return" and frame.f_code.co_code[frame.f_lasti] in _RETURN_OPCODES:
                            # Caught SystemExit followed by normal main-module return -> exit status 0.
                            worker.record_exit_status(0)
                    except Exception:
                        pass
                    return _root_trace

                root_frame = sys._getframe(1)
                while root_frame.f_back is not None:
                    root_frame = root_frame.f_back
                root_frame.f_trace = _root_trace
                sys.settrace(lambda *_: None)
        except Exception:
            pass

    class _TrackedSystemExit(orig_system_exit):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            _arm_exit_tracking(self.code)

    _TrackedSystemExit.__name__ = "SystemExit"
    _TrackedSystemExit.__qualname__ = "SystemExit"

    @functools.wraps(orig_sys_exit)
    def _wrapped_sys_exit(*args: Any) -> Any:
        code_arg = args[0] if args else None
        _arm_exit_tracking(code_arg)
        return orig_sys_exit(*args)

    def _chained_excepthook(exc_type: Any, exc_value: Any, exc_tb: Any) -> Any:
        try:
            if isinstance(exc_type, type) and issubclass(exc_type, orig_system_exit):
                worker.record_exit_status(_normalize_exit_code(getattr(exc_value, "code", 1)))
            else:
                worker.record_exit_status(1)
        except Exception:
            pass
        return orig_excepthook(exc_type, exc_value, exc_tb)

    builtins.SystemExit = _TrackedSystemExit  # type: ignore[assignment]
    sys.exit = _wrapped_sys_exit  # type: ignore[assignment]
    sys.excepthook = _chained_excepthook
    _EXIT_HOOKS_INSTALLED = True


def _bootstrap() -> None:
    """Initialize Agent Guardian in-process worker and hooks if GUARDIAN_PORT and GUARDIAN_RUN_ID are set."""
    global _ACTIVE_WORKER

    try:
        # Always pop env vars immediately so child subprocesses never hijack the run or read tokens (REQ-5.4, SRS 5.3).
        port_raw = os.environ.pop("GUARDIAN_PORT", None)
        run_id = os.environ.pop("GUARDIAN_RUN_ID", None)
        run_token = os.environ.pop("GUARDIAN_RUN_TOKEN", None)
        directive_port_raw = os.environ.pop("GUARDIAN_DIRECTIVE_PORT", None)
        telemetry_auth_raw = os.environ.pop("GUARDIAN_TELEMETRY_AUTH", None)
        directive_timeout_raw = os.environ.pop("GUARDIAN_DIRECTIVE_TIMEOUT_SEC", None)
        loss_policy_raw = os.environ.pop("GUARDIAN_SUPERVISOR_LOSS_POLICY", None)
        hb_interval_raw = os.environ.pop("GUARDIAN_HEARTBEAT_INTERVAL_SEC", None)
        gated_tools_raw = os.environ.pop("GUARDIAN_GATED_TOOLS", None)
        connect_timeout_raw = os.environ.pop("GUARDIAN_CONNECT_TIMEOUT_SEC", None)
        max_output_chars_raw = os.environ.pop("GUARDIAN_MAX_OUTPUT_CHARS", None)
        protocol_version_raw = os.environ.pop("GUARDIAN_PROTOCOL_VERSION", None)

        if not port_raw or not run_id:
            return

        # Ensure the package root (src/) is importable even if only inject/ was added to PYTHONPATH.
        src_root = str(Path(__file__).resolve().parents[3])
        if src_root not in sys.path:
            sys.path.insert(0, src_root)

        from agent_guardian.bootstrap.hooks.httpx_hook import install_httpx_hook
        from agent_guardian.bootstrap.hooks.langchain_callbacks import (
            DEFAULT_MAX_OUTPUT_CHARS,
            install_langchain_hook,
            parse_max_output_chars,
        )
        from agent_guardian.bootstrap.hooks.langgraph_adapter import install_langgraph_adapter
        from agent_guardian.bootstrap.hooks.openai_hook import install_openai_hook
        from agent_guardian.bootstrap.hooks.requests_hook import install_requests_hook
        from agent_guardian.bootstrap.sender import (
            DEFAULT_CONNECT_TIMEOUT_SEC,
            parse_connect_timeout,
        )
        from agent_guardian.bootstrap.worker import Worker

        port = int(port_raw)
        heartbeat_interval = 5.0
        if hb_interval_raw:
            try:
                parsed_interval = float(hb_interval_raw)
                if parsed_interval > 0:
                    heartbeat_interval = parsed_interval
            except ValueError:
                pass
        # SRS 5.1: configurable IPC connect timeout; invalid/non-positive values fall back to 5.0s.
        connect_timeout = parse_connect_timeout(
            connect_timeout_raw,
            default=DEFAULT_CONNECT_TIMEOUT_SEC,
        )
        # REQ-4.1, REQ-6.4: configurable output_sample truncation bound (default 500).
        # TODO(M3): Stage 11 wires GUARDIAN_MAX_OUTPUT_CHARS to policy max_comparison_output_chars.
        max_output_chars = parse_max_output_chars(
            max_output_chars_raw,
            default=DEFAULT_MAX_OUTPUT_CHARS,
        )
        worker = Worker(
            port=port,
            run_id=run_id,
            heartbeat_interval=heartbeat_interval,
            connect_timeout=connect_timeout,
            protocol_version=protocol_version_raw,
            run_token=run_token,
            telemetry_auth=telemetry_auth_raw,
            directive_port=directive_port_raw,
            directive_timeout=directive_timeout_raw,
            supervisor_loss_policy=loss_policy_raw,
            gated_tools=gated_tools_raw,
        )
        worker.start()
        _install_exit_status_hooks(worker)

        httpx_status = install_httpx_hook(worker, max_output_chars=max_output_chars)  # INTEGRATION(M1 -> M1)
        requests_status = install_requests_hook(worker, max_output_chars=max_output_chars)  # INTEGRATION(M1 -> M1)
        openai_status = install_openai_hook(worker, max_output_chars=max_output_chars)
        lc_status = install_langchain_hook(worker, max_output_chars=max_output_chars)
        lg_status = install_langgraph_adapter(worker, langchain_status=lc_status)
        _BOOTSTRAP_HOOK_STATUSES[:] = [
            httpx_status,
            requests_status,
            openai_status,
            lc_status,
            lg_status,
        ]
        worker.hook_statuses = list(_BOOTSTRAP_HOOK_STATUSES)
        _ACTIVE_WORKER = worker
    except Exception as exc:
        _log_bootstrap_warning("Bootstrap initialization failed", exc)


def _is_our_inject_dir(entry: str, inject_dir: Path, inject_norm: str) -> bool:
    """Return whether a sys.path entry resolves to Agent Guardian's own inject directory."""
    try:
        candidate = (Path.cwd() if entry == "" else Path(entry)).resolve()
        if os.path.normcase(str(candidate)) == inject_norm:
            return True
        if candidate.exists() and inject_dir.exists():
            return os.path.samefile(candidate, inject_dir)
    except Exception:
        pass
    return False


def _chain_existing_sitecustomize() -> None:
    """REQ-1.2: Locate and execute any pre-existing sitecustomize on sys.path after our inject dir."""
    try:
        our_file = Path(__file__).resolve()
        our_file_norm = os.path.normcase(str(our_file))
        inject_dir = our_file.parent
        inject_norm = os.path.normcase(str(inject_dir))

        filtered_paths = [
            entry
            for entry in sys.path
            if isinstance(entry, str) and not _is_our_inject_dir(entry, inject_dir, inject_norm)
        ]
        if not filtered_paths:
            return

        spec = importlib.machinery.PathFinder.find_spec("sitecustomize", filtered_paths)
        if spec is None or spec.loader is None:
            return

        if spec.origin:
            try:
                if os.path.normcase(str(Path(spec.origin).resolve())) == our_file_norm:
                    return
            except Exception:
                pass

        previous_module = sys.modules.get("sitecustomize")
        chained_module = importlib.util.module_from_spec(spec)
        chained_module.__name__ = "sitecustomize"
        sys.modules["sitecustomize"] = chained_module
        try:
            spec.loader.exec_module(chained_module)
        except Exception:
            if previous_module is not None:
                sys.modules["sitecustomize"] = previous_module
            else:
                sys.modules.pop("sitecustomize", None)
            raise
    except Exception as exc:
        _log_bootstrap_warning("Failed to execute chained sitecustomize", exc)


_bootstrap()
_chain_existing_sitecustomize()
if _ACTIVE_WORKER is not None:
    _ACTIVE_WORKER.report_bootstrap_status(_BOOTSTRAP_HOOK_STATUSES)
