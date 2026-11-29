"""Zero-code startup injection hook loaded automatically by Python via PYTHONPATH."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any


_ACTIVE_WORKER: Any = None


def _bootstrap() -> None:
    """Initialize Agent Guardian in-process worker and hooks if GUARDIAN_PORT and GUARDIAN_RUN_ID are set."""
    global _ACTIVE_WORKER

    try:
        # Always pop env vars immediately so child subprocesses never hijack the run.
        port_raw = os.environ.pop("GUARDIAN_PORT", None)
        run_id = os.environ.pop("GUARDIAN_RUN_ID", None)
        hb_interval_raw = os.environ.pop("GUARDIAN_HEARTBEAT_INTERVAL_SEC", None)

        if not port_raw or not run_id:
            return

        # Ensure the package root (src/) is importable even if only inject/ was added to PYTHONPATH.
        src_root = str(Path(__file__).resolve().parents[3])
        if src_root not in sys.path:
            sys.path.insert(0, src_root)

        from agent_guardian.bootstrap.hooks.httpx_hook import install_httpx_hook
        from agent_guardian.bootstrap.hooks.langchain_callbacks import install_langchain_hook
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
        worker = Worker(port=port, run_id=run_id, heartbeat_interval=heartbeat_interval)
        worker.start()

        install_httpx_hook(worker)
        install_langchain_hook(worker)
        _ACTIVE_WORKER = worker
    except Exception as exc:
        try:
            print(f"[Agent Guardian Warning] Bootstrap initialization failed: {exc}", file=sys.stderr, flush=True)
        except Exception:
            pass


_bootstrap()
