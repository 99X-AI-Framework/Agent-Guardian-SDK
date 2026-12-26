"""Idempotent sync and async HTTPX Client.send interception hook (REQ-2.1, REQ-2.5, REQ-2.6, REQ-7.1, REQ-8.5, SRS 3.2.2)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import json
import threading
import time
from typing import Any
import uuid

from agent_guardian.bootstrap.context import (
    OWNER_HTTP,
    current_correlation_id,
    current_step_id,
    get_current_graph_run_id,
    get_current_node_name,
    is_canonical_owner,
)
from agent_guardian.bootstrap.directive_client import (
    DEFAULT_MAX_DIRECTIVE_REISSUES,
    Directive,
    OP_CLASS_READ_ONLY,
    clamp_retry_delay_sec,
    extract_steer_message,
    get_active_directive_client,
    is_recoverable_protocol_failure,
    validate_same_provider_fallback,
)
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

_IDEMPOTENCY_HEADER_NAMES = frozenset({"idempotency-key", "x-idempotency-key"})


@dataclass(frozen=True, slots=True)
class InflightRequest:
    """In-memory outbound request record kept while an HTTPX call is in flight (SRS 3.2.2, REQ-3.4)."""

    correlation_id: str
    started_monotonic: float
    method: str = ""
    host: str = ""
    path: str = ""


_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_REQUESTS: dict[str, InflightRequest] = {}


def get_inflight_requests() -> list[InflightRequest]:
    """Return a thread-safe snapshot of currently in-flight outbound HTTPX requests (SRS 3.2.2)."""
    with _INFLIGHT_LOCK:
        return list(_INFLIGHT_REQUESTS.values())


def get_inflight_stats(now: float | None = None) -> tuple[int, int | None]:
    """Return (inflight_requests, oldest_inflight_ms) across currently in-flight HTTPX calls (SRS 3.2.2)."""
    current = time.perf_counter() if now is None else float(now)
    with _INFLIGHT_LOCK:
        count = len(_INFLIGHT_REQUESTS)
        if count == 0:
            return 0, None
        oldest_start = min(rec.started_monotonic for rec in _INFLIGHT_REQUESTS.values())
    oldest_ms = max(0, int((current - oldest_start) * 1000))
    return count, oldest_ms


def _record_inflight_start(
    worker: Any,
    correlation_id: str,
    started_monotonic: float,
    request: Any,
) -> None:
    method, host, path = _extract_request_details(request)
    record = InflightRequest(
        correlation_id=correlation_id,
        started_monotonic=started_monotonic,
        method=method,
        host=host,
        path=path,
    )
    with _INFLIGHT_LOCK:
        _INFLIGHT_REQUESTS[correlation_id] = record
    if worker is not None and hasattr(worker, "track_inflight_start") and callable(worker.track_inflight_start):
        worker.track_inflight_start(correlation_id, started_monotonic)


def _record_inflight_end(worker: Any, correlation_id: str) -> None:
    try:
        with _INFLIGHT_LOCK:
            _INFLIGHT_REQUESTS.pop(correlation_id, None)
    except Exception as exc:
        log_telemetry_warning("Failed to clear httpx in-flight record", exc)
    try:
        if worker is not None and hasattr(worker, "track_inflight_end") and callable(worker.track_inflight_end):
            worker.track_inflight_end(correlation_id)
    except Exception as exc:
        log_telemetry_warning("Failed to clear worker in-flight record", exc)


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
    if parent_step_id:
        return parent_step_id
    if worker is not None and hasattr(worker, "next_step_id") and callable(worker.next_step_id):
        return str(worker.next_step_id())
    return _fallback_next_step_id()


def _has_idempotency_key(request: Any) -> bool:
    """Check whether request headers contain an idempotency key without storing its value (REQ-2.1, REQ-4.2)."""
    try:
        headers = getattr(request, "headers", None)
        if headers is not None and hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).strip().lower() in _IDEMPOTENCY_HEADER_NAMES and str(v or "").strip():
                    return True
    except Exception:
        pass
    return False


def _extract_response_metadata(response: Any) -> tuple[int | None, str | None]:
    """Extract (http_status, retry_after) without reading or consuming response body streams (REQ-2.1, REQ-7.1)."""
    http_status: int | None = None
    retry_after: str | None = None
    if response is None:
        return None, None

    try:
        code = getattr(response, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599:
            http_status = code
    except Exception:
        http_status = None

    try:
        headers = getattr(response, "headers", None)
        if headers is not None and hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).strip().lower() == "retry-after":
                    stripped = str(v or "").strip()
                    if stripped:
                        retry_after = stripped
                        break
    except Exception:
        retry_after = None

    return http_status, retry_after


def _classify_httpx_exception(exc: BaseException, mod: Any) -> str:
    """Classify HTTPX transport failures for recovery/circuit-breaker rules (REQ-2.1, REQ-8.5)."""
    timeout_cls = getattr(mod, "TimeoutException", None)
    if timeout_cls is not None and isinstance(exc, timeout_cls):
        return "TIMEOUT"
    connect_cls = getattr(mod, "ConnectError", None)
    if connect_cls is not None and isinstance(exc, connect_cls):
        return "CONNECT"
    transport_cls = getattr(mod, "TransportError", None)
    if transport_cls is not None and isinstance(exc, transport_cls):
        return "TRANSPORT"
    return type(exc).__name__ or "HTTPError"


def _worker_protocol_version(worker: Any) -> str:
    """Return '1.1' when worker selects v1.1, defaulting to '1.0' so v1.0 output stays unchanged."""
    ver = getattr(worker, "protocol_version", None)
    if isinstance(ver, str) and ver in {"1.0", "1.1"}:
        return ver
    return "1.0"


def _read_httpx_json_body(request: Any) -> dict[str, Any] | None:
    """Decode materialized JSON object body on an httpx.Request without consuming unread streams."""
    try:
        if not hasattr(request, "_content"):
            return None
        raw = request.content
        if not isinstance(raw, (bytes, bytearray)) or not raw:
            return None
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _extract_httpx_model(request: Any) -> str | None:
    body = _read_httpx_json_body(request)
    if body is None:
        return None
    val = body.get("model")
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def _apply_httpx_directive_rewrite(
    mod: Any,
    request: Any,
    directive: Directive,
    *,
    provider: str,
    host: str,
    current_model: str | None,
) -> Any | None:
    """Build a modified httpx.Request for FALLBACK_MODEL or STEER, or return None on refusal (REQ-2.5, REQ-7.3)."""
    body = _read_httpx_json_body(request)
    if body is None:
        log_telemetry_warning(f"Cannot apply {directive.action} to non-JSON httpx request")
        return None

    if directive.action == "FALLBACK_MODEL":
        new_model, refusal = validate_same_provider_fallback(
            parameters=directive.parameters,
            current_provider=provider,
            current_host=host,
            current_base_url=str(getattr(request, "url", "") or ""),
            current_model=current_model,
        )
        if new_model is None:
            log_telemetry_warning(f"Refused FALLBACK_MODEL directive in httpx hook: {refusal}")
            return None
        updated_body = {**body, "model": new_model}
    elif directive.action == "STEER":
        steer_msg, steer_err = extract_steer_message(directive.parameters)
        msgs = body.get("messages")
        if steer_msg is None or not isinstance(msgs, list):
            log_telemetry_warning(
                f"Refused STEER directive in httpx hook: {steer_err or 'messages list missing'}"
            )
            return None
        updated_body = {**body, "messages": [*msgs, steer_msg]}
    else:
        return None

    try:
        new_bytes = json.dumps(updated_body).encode("utf-8")
        headers_items = [
            (k, v)
            for k, v in request.headers.items()
            if str(k).strip().lower() != "content-length"
        ]
        req_cls = getattr(mod, "Request", None)
        if req_cls is None:
            return None
        return req_cls(
            method=request.method,
            url=request.url,
            headers=headers_items,
            content=new_bytes,
            extensions=dict(getattr(request, "extensions", {}) or {}),
        )
    except Exception as exc:
        log_telemetry_warning(f"Failed to construct rewritten httpx request for {directive.action}", exc)
        return None


def _build_and_dispatch(
    worker: Any,
    *,
    protocol_version: str,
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
            "protocol_version": protocol_version,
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
    *,
    correlation_id: str | None = None,
    http_status: int | None = None,
    error_class: str | None = None,
    retry_after: str | None = None,
    canonical_owner: bool | None = None,
    worker: Any = None,
) -> None:
    target_worker = _ACTIVE_WORKER if worker is None else worker
    if target_worker is None:
        return

    proto_ver = _worker_protocol_version(target_worker)
    method, host, path = _extract_request_details(request)
    if canonical_owner is None:
        resolved_canonical = parent_corr_id is None
    else:
        resolved_canonical = bool(canonical_owner)
    is_transport_detail = not resolved_canonical
    step_id = _allocate_step_id(target_worker, parent_step_id, is_transport_detail)
    resolved_corr_id = correlation_id if correlation_id else str(uuid.uuid4())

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
    if proto_ver != "1.0":
        # REQ-2.1, REQ-2.2, REQ-2.3, REQ-7.1, REQ-8.5: enrich v1.1 HTTPX LLM_CALL and record canonical ownership.
        payload["transport"] = "httpx"
        payload["canonical_owner"] = resolved_canonical
        payload["http_status"] = http_status
        payload["error_class"] = error_class
        payload["retry_after"] = retry_after
        payload["idempotency_key_present"] = _has_idempotency_key(request)

    _build_and_dispatch(
        target_worker,
        protocol_version=proto_ver,
        payload=payload,
        step_id=step_id,
        correlation_id=resolved_corr_id,
        parent_correlation_id=parent_corr_id,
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
        worker = _ACTIVE_WORKER
        correlation_id = str(uuid.uuid4())
        try:
            parent_corr_id = current_correlation_id.get()
            parent_step_id = current_step_id.get()
            canonical = is_canonical_owner(OWNER_HTTP)
            start_time = time.perf_counter()
            _record_inflight_start(worker, correlation_id, start_time, request)
        except Exception as exc:
            log_telemetry_warning("Failed to initialize httpx sync telemetry", exc)
            parent_corr_id = None
            parent_step_id = None
            canonical = True
            start_time = 0.0

        status = "ERROR"
        http_status: int | None = None
        error_class: str | None = None
        retry_after: str | None = None
        proto_ver = _worker_protocol_version(worker)
        dc = get_active_directive_client(worker) if (canonical and proto_ver != "1.0") else None
        active_request = request

        try:
            for reissue_idx in range(DEFAULT_MAX_DIRECTIVE_REISSUES + 1):
                error_class = None
                http_status = None
                retry_after = None
                caught_exc: Exception | None = None
                response: Any = None
                try:
                    # REQ-2.5: forward request, args, and kwargs unchanged unless a directive created active_request.
                    response = orig_sync_send(self, active_request, *args, **kwargs)
                    try:
                        status_code = getattr(response, "status_code", 200)
                        is_int_code = isinstance(status_code, int) and not isinstance(status_code, bool)
                        status = "ERROR" if (is_int_code and status_code >= 400) else "SUCCESS"
                    except Exception:
                        status = "SUCCESS"
                    http_status, retry_after = _extract_response_metadata(response)
                    if (
                        dc is None
                        or not canonical
                        or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                        or not is_recoverable_protocol_failure(http_status, None)
                    ):
                        return response
                except Exception as exc:
                    status = "ERROR"
                    caught_exc = exc
                    try:
                        error_class = _classify_httpx_exception(exc, mod)
                        err_resp = getattr(exc, "response", None)
                        if err_resp is not None:
                            http_status, retry_after = _extract_response_metadata(err_resp)
                    except Exception as inner_exc:
                        log_telemetry_warning("Failed to classify httpx sync exception", inner_exc)
                    if (
                        dc is None
                        or not canonical
                        or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                        or not is_recoverable_protocol_failure(http_status, error_class)
                    ):
                        raise
                except BaseException as exc:
                    status = "ERROR"
                    error_class = type(exc).__name__ or "BaseException"
                    raise

                # Canonical owner only (REQ-2.4): request at most one directive for this failure.
                _, host, path = _extract_request_details(active_request)
                provider = infer_provider(host)
                cur_model = _extract_httpx_model(active_request)
                directive = dc.request_directive_sync(
                    {
                        "kind": "protocol_recovery",
                        "correlation_id": correlation_id,
                        "operation_class": OP_CLASS_READ_ONLY,
                        "error_class": error_class,
                        "http_status": http_status,
                        "retry_after": retry_after,
                        "model": cur_model,
                        "provider": provider,
                        "transport": "httpx",
                        "attempt": reissue_idx + 1,
                        "operation_context": {
                            "step_id": parent_step_id,
                            "parent_correlation_id": parent_corr_id,
                            "node_name": get_current_node_name(),
                            "graph_run_id": get_current_graph_run_id(),
                            "host": host,
                            "path": path,
                        },
                    }
                )
                if directive is None or directive.is_fallback:
                    if caught_exc is not None:
                        raise caught_exc
                    return response

                if directive.action == "RETRY":
                    delay_sec = clamp_retry_delay_sec(directive.parameters)
                    if delay_sec > 0.0:
                        time.sleep(delay_sec)
                    continue

                if directive.action in {"FALLBACK_MODEL", "STEER"}:
                    rewritten = _apply_httpx_directive_rewrite(
                        mod,
                        active_request,
                        directive,
                        provider=provider,
                        host=host,
                        current_model=cur_model,
                    )
                    if rewritten is None:
                        if caught_exc is not None:
                            raise caught_exc
                        return response
                    active_request = rewritten
                    continue

                if caught_exc is not None:
                    raise caught_exc
                return response
            return response
        finally:
            _record_inflight_end(worker, correlation_id)
            try:
                duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                _emit_httpx_telemetry(
                    active_request,
                    status,
                    duration_ms,
                    parent_corr_id,
                    parent_step_id,
                    correlation_id=correlation_id,
                    http_status=http_status,
                    error_class=error_class,
                    retry_after=retry_after,
                    canonical_owner=canonical,
                    worker=worker,
                )
            except Exception as exc:
                log_telemetry_warning("Failed to finalize httpx sync telemetry", exc)

    @functools.wraps(orig_async_send)
    async def patched_async_send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        worker = _ACTIVE_WORKER
        correlation_id = str(uuid.uuid4())
        try:
            parent_corr_id = current_correlation_id.get()
            parent_step_id = current_step_id.get()
            canonical = is_canonical_owner(OWNER_HTTP)
            start_time = time.perf_counter()
            _record_inflight_start(worker, correlation_id, start_time, request)
        except Exception as exc:
            log_telemetry_warning("Failed to initialize httpx async telemetry", exc)
            parent_corr_id = None
            parent_step_id = None
            canonical = True
            start_time = 0.0

        status = "ERROR"
        http_status: int | None = None
        error_class: str | None = None
        retry_after: str | None = None
        proto_ver = _worker_protocol_version(worker)
        dc = get_active_directive_client(worker) if (canonical and proto_ver != "1.0") else None
        active_request = request

        try:
            for reissue_idx in range(DEFAULT_MAX_DIRECTIVE_REISSUES + 1):
                error_class = None
                http_status = None
                retry_after = None
                caught_exc: Exception | None = None
                response: Any = None
                try:
                    # REQ-2.5, REQ-2.6: await original async send without blocking event loop or mutating payload.
                    response = await orig_async_send(self, active_request, *args, **kwargs)
                    try:
                        status_code = getattr(response, "status_code", 200)
                        is_int_code = isinstance(status_code, int) and not isinstance(status_code, bool)
                        status = "ERROR" if (is_int_code and status_code >= 400) else "SUCCESS"
                    except Exception:
                        status = "SUCCESS"
                    http_status, retry_after = _extract_response_metadata(response)
                    if (
                        dc is None
                        or not canonical
                        or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                        or not is_recoverable_protocol_failure(http_status, None)
                    ):
                        return response
                except Exception as exc:
                    status = "ERROR"
                    caught_exc = exc
                    try:
                        error_class = _classify_httpx_exception(exc, mod)
                        err_resp = getattr(exc, "response", None)
                        if err_resp is not None:
                            http_status, retry_after = _extract_response_metadata(err_resp)
                    except Exception as inner_exc:
                        log_telemetry_warning("Failed to classify httpx async exception", inner_exc)
                    if (
                        dc is None
                        or not canonical
                        or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                        or not is_recoverable_protocol_failure(http_status, error_class)
                    ):
                        raise
                except BaseException as exc:
                    status = "ERROR"
                    error_class = type(exc).__name__ or "BaseException"
                    raise

                _, host, path = _extract_request_details(active_request)
                provider = infer_provider(host)
                cur_model = _extract_httpx_model(active_request)
                directive = await dc.request_directive_async(
                    {
                        "kind": "protocol_recovery",
                        "correlation_id": correlation_id,
                        "operation_class": OP_CLASS_READ_ONLY,
                        "error_class": error_class,
                        "http_status": http_status,
                        "retry_after": retry_after,
                        "model": cur_model,
                        "provider": provider,
                        "transport": "httpx",
                        "attempt": reissue_idx + 1,
                        "operation_context": {
                            "step_id": parent_step_id,
                            "parent_correlation_id": parent_corr_id,
                            "node_name": get_current_node_name(),
                            "graph_run_id": get_current_graph_run_id(),
                            "host": host,
                            "path": path,
                        },
                    }
                )
                if directive is None or directive.is_fallback:
                    if caught_exc is not None:
                        raise caught_exc
                    return response

                if directive.action == "RETRY":
                    delay_sec = clamp_retry_delay_sec(directive.parameters)
                    if delay_sec > 0.0:
                        await asyncio.sleep(delay_sec)
                    continue

                if directive.action in {"FALLBACK_MODEL", "STEER"}:
                    rewritten = _apply_httpx_directive_rewrite(
                        mod,
                        active_request,
                        directive,
                        provider=provider,
                        host=host,
                        current_model=cur_model,
                    )
                    if rewritten is None:
                        if caught_exc is not None:
                            raise caught_exc
                        return response
                    active_request = rewritten
                    continue

                if caught_exc is not None:
                    raise caught_exc
                return response
            return response
        finally:
            _record_inflight_end(worker, correlation_id)
            try:
                duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                _emit_httpx_telemetry(
                    active_request,
                    status,
                    duration_ms,
                    parent_corr_id,
                    parent_step_id,
                    correlation_id=correlation_id,
                    http_status=http_status,
                    error_class=error_class,
                    retry_after=retry_after,
                    canonical_owner=canonical,
                    worker=worker,
                )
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
    """Restore original Client.send and AsyncClient.send methods and clear in-flight table."""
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

    with _INFLIGHT_LOCK:
        _INFLIGHT_REQUESTS.clear()
