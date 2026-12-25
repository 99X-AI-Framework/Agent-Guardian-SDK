"""Idempotent sync and async HTTPX Client.send interception hook."""

from __future__ import annotations

from datetime import datetime, timezone
import functools
import threading
import time
from typing import Any
import uuid

from agent_guardian.bootstrap.context import current_correlation_id, current_step_id
from agent_guardian.bootstrap.hook_report import (
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
    HOOK_STATE_SKIPPED,
    HookStatus,
    detect_package_version,
    is_missing_module_error,
)
from agent_guardian.bootstrap.safety import log_telemetry_warning, safe_telemetry


_PATCH_LOCK = threading.Lock()
_IS_PATCHED = False
_ORIGINAL_SENDS: list[tuple[Any, Any, Any]] = []
_ACTIVE_WORKER: Any = None

_FALLBACK_LOCK = threading.Lock()
_FALLBACK_SEQ = 0
_FALLBACK_STEP = 0


def infer_provider(host: str | None) -> str:
    """Infer contract-compliant LLM_CALL provider enum from request host (with optional port)."""
    normalized = (host or "").strip().lower()
    if "openrouter.ai" in normalized or "openrouter" in normalized:
        return "openrouter"
    if "openai.com" in normalized or "openai" in normalized:
        return "openai"
    if (
        normalized in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
        or normalized.startswith(("127.", "localhost:", "[::1]:", "0.0.0.0:"))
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
        raw_host = str(getattr(url, "host", "") or "")
        port = getattr(url, "port", None)
        if raw_host and port is not None:
            host = f"[{raw_host}]:{port}" if ":" in raw_host else f"{raw_host}:{port}"
        else:
            host = raw_host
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


def _patch_httpx_module(mod: Any) -> tuple[Any, Any, Any] | None:
    """Patch Client.send and AsyncClient.send on an httpx-compatible module (httpx or httpx2)."""
    client_cls = getattr(mod, "Client", None)
    async_client_cls = getattr(mod, "AsyncClient", None)
    if client_cls is None or async_client_cls is None:
        return None
    if getattr(client_cls.send, "_agent_guardian_patched", False):
        return None

    orig_sync_send = client_cls.send
    orig_async_send = async_client_cls.send

    @functools.wraps(orig_sync_send)
    def patched_sync_send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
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
            response = orig_sync_send(self, request, *args, **kwargs)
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

    @functools.wraps(orig_async_send)
    async def patched_async_send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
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
            response = await orig_async_send(self, request, *args, **kwargs)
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

    client_cls.send = patched_sync_send
    async_client_cls.send = patched_async_send
    return (mod, orig_sync_send, orig_async_send)


def install_httpx_hook(worker: Any = None) -> HookStatus:
    """Idempotently patch httpx (and httpx2 if installed) Client.send and AsyncClient.send (REQ-1.3)."""
    global _IS_PATCHED, _ACTIVE_WORKER

    try:
        import httpx
    except ModuleNotFoundError as exc:
        if is_missing_module_error(exc, "httpx"):
            log_telemetry_warning("httpx is not available; skipping HTTPX hook", exc)
            return HookStatus(
                hook_name="httpx",
                library="httpx",
                detected_version=None,
                state=HOOK_STATE_SKIPPED,
                reason="httpx not installed",
            )
        log_telemetry_warning("httpx import failed; marking HTTPX hook FAILED", exc)
        return HookStatus(
            hook_name="httpx",
            library="httpx",
            detected_version=detect_package_version("httpx"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )
    except Exception as exc:
        log_telemetry_warning("httpx import failed; marking HTTPX hook FAILED", exc)
        return HookStatus(
            hook_name="httpx",
            library="httpx",
            detected_version=detect_package_version("httpx"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )

    detected_ver = detect_package_version("httpx", httpx)

    try:
        with _PATCH_LOCK:
            _ACTIVE_WORKER = worker
            client_cls = getattr(httpx, "Client", None)
            async_client_cls = getattr(httpx, "AsyncClient", None)
            if (
                client_cls is None
                or async_client_cls is None
                or not hasattr(client_cls, "send")
                or not hasattr(async_client_cls, "send")
            ):
                reason = "httpx.Client.send or AsyncClient.send attribute missing"
                log_telemetry_warning(f"HTTPX hook installation failed: {reason}")
                return HookStatus(
                    hook_name="httpx",
                    library="httpx",
                    detected_version=detected_ver,
                    state=HOOK_STATE_FAILED,
                    reason=reason,
                )

            if _IS_PATCHED and getattr(client_cls.send, "_agent_guardian_patched", False):
                return HookStatus(
                    hook_name="httpx",
                    library="httpx",
                    detected_version=detected_ver,
                    state=HOOK_STATE_ACTIVE,
                    reason=None,
                )

            modules: list[Any] = [httpx]
            try:
                import httpx2  # type: ignore[import-not-found]

                modules.append(httpx2)
            except Exception:
                pass

            for mod in modules:
                record = _patch_httpx_module(mod)
                if record is not None:
                    _ORIGINAL_SENDS.append(record)

            _IS_PATCHED = True
            return HookStatus(
                hook_name="httpx",
                library="httpx",
                detected_version=detected_ver,
                state=HOOK_STATE_ACTIVE,
                reason=None,
            )
    except Exception as exc:
        log_telemetry_warning("HTTPX hook installation failed", exc)
        return HookStatus(
            hook_name="httpx",
            library="httpx",
            detected_version=detected_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )


def install_httpx_hook_bool(worker: Any = None) -> bool:
    """Backward-compatible boolean wrapper around install_httpx_hook."""
    return bool(install_httpx_hook(worker))


def uninstall_httpx_hook() -> None:
    """Restore original Client.send and AsyncClient.send methods."""
    global _IS_PATCHED, _ACTIVE_WORKER

    with _PATCH_LOCK:
        while _ORIGINAL_SENDS:
            mod, orig_sync, orig_async = _ORIGINAL_SENDS.pop()
            try:
                mod.Client.send = orig_sync
                mod.AsyncClient.send = orig_async
            except Exception:
                pass
        _IS_PATCHED = False
        _ACTIVE_WORKER = None
