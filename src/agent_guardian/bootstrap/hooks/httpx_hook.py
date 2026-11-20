"""Idempotent sync and async HTTPX Client.send interception hook."""

from __future__ import annotations

from datetime import datetime, timezone
import functools
import threading
import time
from typing import Any
import uuid

import httpx

from agent_guardian.bootstrap.context import current_correlation_id, current_step_id
from agent_guardian.bootstrap.safety import log_telemetry_warning, safe_telemetry


_PATCH_LOCK = threading.Lock()
_IS_PATCHED = False
_ORIGINAL_SYNC_SEND: Any = None
_ORIGINAL_ASYNC_SEND: Any = None
_ACTIVE_WORKER: Any = None

_FALLBACK_LOCK = threading.Lock()
_FALLBACK_SEQ = 0
_FALLBACK_STEP = 0


def infer_provider(host: str | None) -> str:
    """Infer contract-compliant LLM_CALL provider enum from request host."""
    normalized = (host or "").strip().lower()
    if "openrouter.ai" in normalized or "openrouter" in normalized:
        return "openrouter"
    if "openai.com" in normalized or "openai" in normalized:
        return "openai"
    if (
        normalized in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
        or normalized.startswith("127.")
    ):
        return "local"
    return "httpx"


def _fallback_next_seq() -> int:
    global _FALLBACK_SEQ
    with _FALLBACK_LOCK:
        _FALLBACK_SEQ += 1
        return _FALLBACK_SEQ


def _fallback_next_step_id() -> str:
    global _FALLBACK_STEP
    with _FALLBACK_LOCK:
        _FALLBACK_STEP += 1
        return f"step-{_FALLBACK_STEP}"


def _extract_request_details(request: Any) -> tuple[str, str, str]:
    try:
        method = str(getattr(request, "method", "GET") or "GET").upper()
    except Exception:
        method = "GET"
    try:
        url = getattr(request, "url", None)
        host = str(getattr(url, "host", "") or "")
        path = str(getattr(url, "path", "/") or "/")
    except Exception:
        host = ""
        path = "/"
    return method, host, path


def _allocate_step_id(worker: Any, parent_step_id: str | None, is_transport_detail: bool) -> str:
    if is_transport_detail and parent_step_id:
        return parent_step_id
    if worker is not None and hasattr(worker, "next_step_id") and callable(worker.next_step_id):
        return str(worker.next_step_id())
    return _fallback_next_step_id()


def _build_and_dispatch(
    worker: Any,
    *,
    payload: dict[str, Any],
    step_id: str,
    correlation_id: str,
    parent_correlation_id: str | None,
) -> None:
    if worker is None:
        return

    if hasattr(worker, "build_envelope") and callable(worker.build_envelope):
        envelope = worker.build_envelope(
            event_type="LLM_CALL",
            payload=payload,
            step_id=step_id,
            correlation_id=correlation_id,
            parent_correlation_id=parent_correlation_id,
        )
    else:
        run_id = getattr(worker, "run_id", None) or "run-default"
        seq = (
            worker.next_seq()
            if hasattr(worker, "next_seq") and callable(worker.next_seq)
            else _fallback_next_seq()
        )
        envelope = {
            "protocol_version": "1.0",
            "message_id": str(uuid.uuid4()),
            "run_id": str(run_id),
            "step_id": step_id,
            "correlation_id": correlation_id,
            "parent_correlation_id": parent_correlation_id,
            "seq": seq,
            "event_type": "LLM_CALL",
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "payload": payload,
        }

    if hasattr(worker, "emit") and callable(worker.emit):
        worker.emit(envelope)
    elif hasattr(worker, "enqueue") and callable(worker.enqueue):
        worker.enqueue(envelope)
    elif hasattr(worker, "sender") and hasattr(worker.sender, "enqueue"):
        worker.sender.enqueue(envelope)
    elif callable(worker):
        worker(envelope)


@safe_telemetry
def _emit_httpx_telemetry(
    request: Any,
    status: str,
    duration_ms: int,
    parent_corr_id: str | None,
    parent_step_id: str | None,
) -> None:
    worker = _ACTIVE_WORKER
    if worker is None:
        return

    method, host, path = _extract_request_details(request)
    is_transport_detail = parent_corr_id is not None
    step_id = _allocate_step_id(worker, parent_step_id, is_transport_detail)
    correlation_id = str(uuid.uuid4())

    payload: dict[str, Any] = {
        "tool_name": None,
        "provider": infer_provider(host),
        "arguments": {
            "method": method,
            "host": host,
            "path": path,
        },
        "output_sample": "",
        "status": status,
        "duration_ms": max(0, int(duration_ms)),
        "is_transport_detail": is_transport_detail,
    }

    _build_and_dispatch(
        worker,
        payload=payload,
        step_id=step_id,
        correlation_id=correlation_id,
        parent_correlation_id=parent_corr_id if is_transport_detail else None,
    )


def install_httpx_hook(worker: Any = None) -> None:
    """Idempotently patch httpx.Client.send and httpx.AsyncClient.send."""
    global _IS_PATCHED, _ORIGINAL_SYNC_SEND, _ORIGINAL_ASYNC_SEND, _ACTIVE_WORKER

    with _PATCH_LOCK:
        _ACTIVE_WORKER = worker
        if _IS_PATCHED or getattr(httpx.Client.send, "_agent_guardian_patched", False):
            _IS_PATCHED = True
            return

        _ORIGINAL_SYNC_SEND = httpx.Client.send
        _ORIGINAL_ASYNC_SEND = httpx.AsyncClient.send

        @functools.wraps(_ORIGINAL_SYNC_SEND)
        def patched_sync_send(self: httpx.Client, request: httpx.Request, *args: Any, **kwargs: Any) -> httpx.Response:
            try:
                parent_corr_id = current_correlation_id.get()
                parent_step_id = current_step_id.get()
                start_time = time.perf_counter()
            except Exception as exc:
                log_telemetry_warning("Failed to initialize httpx sync telemetry", exc)
                parent_corr_id = None
                parent_step_id = None
                start_time = 0.0

            status = "ERROR"
            try:
                response = _ORIGINAL_SYNC_SEND(self, request, *args, **kwargs)
                try:
                    status_code = getattr(response, "status_code", 200)
                    status = "ERROR" if isinstance(status_code, int) and status_code >= 400 else "SUCCESS"
                except Exception:
                    status = "SUCCESS"
                return response
            finally:
                try:
                    duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                    _emit_httpx_telemetry(request, status, duration_ms, parent_corr_id, parent_step_id)
                except Exception as exc:
                    log_telemetry_warning("Failed to finalize httpx sync telemetry", exc)

        @functools.wraps(_ORIGINAL_ASYNC_SEND)
        async def patched_async_send(
            self: httpx.AsyncClient, request: httpx.Request, *args: Any, **kwargs: Any
        ) -> httpx.Response:
            try:
                parent_corr_id = current_correlation_id.get()
                parent_step_id = current_step_id.get()
                start_time = time.perf_counter()
            except Exception as exc:
                log_telemetry_warning("Failed to initialize httpx async telemetry", exc)
                parent_corr_id = None
                parent_step_id = None
                start_time = 0.0

            status = "ERROR"
            try:
                response = await _ORIGINAL_ASYNC_SEND(self, request, *args, **kwargs)
                try:
                    status_code = getattr(response, "status_code", 200)
                    status = "ERROR" if isinstance(status_code, int) and status_code >= 400 else "SUCCESS"
                except Exception:
                    status = "SUCCESS"
                return response
            finally:
                try:
                    duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                    _emit_httpx_telemetry(request, status, duration_ms, parent_corr_id, parent_step_id)
                except Exception as exc:
                    log_telemetry_warning("Failed to finalize httpx async telemetry", exc)

        setattr(patched_sync_send, "_agent_guardian_patched", True)
        setattr(patched_async_send, "_agent_guardian_patched", True)

        httpx.Client.send = patched_sync_send  # type: ignore[method-assign]
        httpx.AsyncClient.send = patched_async_send  # type: ignore[method-assign]
        _IS_PATCHED = True


def uninstall_httpx_hook() -> None:
    """Restore original httpx.Client.send and httpx.AsyncClient.send methods."""
    global _IS_PATCHED, _ORIGINAL_SYNC_SEND, _ORIGINAL_ASYNC_SEND, _ACTIVE_WORKER

    with _PATCH_LOCK:
        if _IS_PATCHED and _ORIGINAL_SYNC_SEND is not None and _ORIGINAL_ASYNC_SEND is not None:
            httpx.Client.send = _ORIGINAL_SYNC_SEND  # type: ignore[method-assign]
            httpx.AsyncClient.send = _ORIGINAL_ASYNC_SEND  # type: ignore[method-assign]
        _IS_PATCHED = False
        _ACTIVE_WORKER = None
