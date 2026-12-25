"""Zero-code startup injection hook loaded automatically by Python via PYTHONPATH."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any


_ACTIVE_WORKER: Any = None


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


def _bootstrap() -> None:
    """Initialize Agent Guardian in-process worker and hooks if GUARDIAN_PORT and GUARDIAN_RUN_ID are set."""
    global _ACTIVE_WORKER

    try:
        # Always pop env vars immediately so child subprocesses never hijack the run.
        port_raw = os.environ.pop("GUARDIAN_PORT", None)
        run_id = os.environ.pop("GUARDIAN_RUN_ID", None)
        hb_interval_raw = os.environ.pop("GUARDIAN_HEARTBEAT_INTERVAL_SEC", None)
        connect_timeout_raw = os.environ.pop("GUARDIAN_CONNECT_TIMEOUT_SEC", None)
        max_output_chars_raw = os.environ.pop("GUARDIAN_MAX_OUTPUT_CHARS", None)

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
        )
        worker.start()

        install_httpx_hook(worker)
        install_langchain_hook(worker, max_output_chars=max_output_chars)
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
