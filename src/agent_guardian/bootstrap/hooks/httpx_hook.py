"""Idempotent sync and async HTTPX Client.send interception hook (REQ-2.1, REQ-2.5, REQ-2.6, REQ-7.1, REQ-8.5, SRS 3.2.2)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import json
import os
import sys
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
    get_current_tool_name,
    get_current_tool_operation_class,
    get_current_tool_operation_id,
    in_sdk_context,
    in_tool_context,
    is_canonical_owner,
)
from agent_guardian.bootstrap.directive_client import (
    DEFAULT_MAX_DIRECTIVE_REISSUES,
    Directive,
    GuardianRunAborted,
    MAX_LLM_GATE_TIMEOUT_SEC,
    OP_CLASS_READ_ONLY,
    STEER_MESSAGE_PREFIX,
    clamp_retry_delay_sec,
    extract_steer_message,
    get_active_directive_client,
    is_recoverable_protocol_failure,
    normalize_operation_class,
    validate_same_provider_fallback,
)
from agent_guardian.bootstrap.fingerprint import (
    MAX_FINGERPRINT_BODY_BYTES,
    build_request_preview,
    compute_request_fingerprint,
    extract_response_output_sample,
    is_llm_endpoint_path,
)
from agent_guardian.bootstrap.hook_report import (
    ARMED_HOOK_REASON,
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
    HOOK_STATE_SKIPPED,
    HookStatus,
    check_module_available,
    detect_package_version,
    report_late_hook_failure,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    DEFAULT_MAX_OUTPUT_CHARS,
    parse_max_output_chars,
)
from agent_guardian.bootstrap.lazy_import import when_imported
from agent_guardian.bootstrap.safety import log_telemetry_warning, safe_telemetry
from agent_guardian.contract import MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1


_PATCH_LOCK = threading.Lock()
_IS_PATCHED = False
_ARMED = False
_WATCH_REGISTERED: set[str] = set()
_DETECTED_VERSION: str | None = None
_ORIGINAL_SENDS: list[tuple[Any, Any, Any]] = []
_ACTIVE_WORKER: Any = None
_EXPLICIT_MAX_OUTPUT_CHARS: int | None = None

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


def _resolve_max_output_chars() -> int:
    """Resolve bounded output_sample truncation limit for direct HTTP responses."""
    if _EXPLICIT_MAX_OUTPUT_CHARS is not None:
        bound = _EXPLICIT_MAX_OUTPUT_CHARS
    else:
        bound = parse_max_output_chars(
            os.environ.get("GUARDIAN_MAX_OUTPUT_CHARS"),
            default=DEFAULT_MAX_OUTPUT_CHARS,
        )
    return min(max(1, int(bound)), MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1)


def _extract_httpx_body_bytes(request: Any) -> bytes | None:
    """Return materialized request body bytes without consuming streaming request bodies."""
    try:
        raw = getattr(request, "__dict__", {}).get("_content")
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw[:MAX_FINGERPRINT_BODY_BYTES])
        if isinstance(raw, memoryview):
            return bytes(raw[:MAX_FINGERPRINT_BODY_BYTES])
    except Exception:
        pass
    return None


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


def _is_chat_completions_path(path: str | None) -> bool:
    """Return True when an HTTP path targets a /chat/completions endpoint."""
    return isinstance(path, str) and path.rstrip("/").endswith("/chat/completions")


_LLM_GATE_ALLOW_ACTIONS = frozenset({"CONTINUE", "OBSERVE_ONLY", "APPROVE"})
_LLM_GATE_ABORT_ACTIONS = frozenset({"ABORT", "TERMINATE"})


def _apply_httpx_directive_rewrite(
    mod: Any,
    request: Any,
    directive: Directive,
    *,
    provider: str,
    host: str,
    current_model: str | None,
    steer_prefix: str = "",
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
        steer_msg, steer_err = extract_steer_message(directive.parameters, prefix=steer_prefix)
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


def _apply_httpx_llm_gate_directive(
    mod: Any,
    request: Any,
    directive: Directive | None,
    *,
    corr_id: str,
    provider: str,
    host: str,
    current_model: str | None,
) -> Any:
    """Apply advisory pre-call llm_gate directive to a direct httpx /chat/completions request."""
    if directive is None or directive.is_fallback:
        return request
    if directive.action in _LLM_GATE_ALLOW_ACTIONS:
        return request
    if directive.action in _LLM_GATE_ABORT_ACTIONS:
        reason_param = directive.parameters.get("reason")
        reason_str = str(reason_param).strip() if isinstance(reason_param, str) and reason_param.strip() else None
        raise GuardianRunAborted(
            action=directive.action,
            reason=reason_str,
            correlation_id=corr_id,
            model=current_model,
        )
    if directive.action == "STEER":
        rewritten = _apply_httpx_directive_rewrite(
            mod,
            request,
            directive,
            provider=provider,
            host=host,
            current_model=current_model,
            steer_prefix=STEER_MESSAGE_PREFIX,
        )
        return rewritten if rewritten is not None else request
    log_telemetry_warning(
        f"Ignoring unsupported llm_gate directive action {directive.action!r} in httpx hook"
    )
    return request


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
    response: Any = None,
    is_stream_request: bool = False,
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

    arguments: dict[str, Any] = {
        "method": method,
        "host": host,
        "path": path,
    }
    output_sample = ""

    if proto_ver == "1.1" and resolved_canonical and not is_llm_endpoint_path(path):
        try:
            url_str = str(getattr(request, "url", "") or "")
            body_bytes = _extract_httpx_body_bytes(request)
            arguments["request_fingerprint"] = compute_request_fingerprint(method, url_str, body_bytes)
            arguments["request_preview"] = build_request_preview(url_str, body_bytes)
            if response is not None:
                output_sample = extract_response_output_sample(
                    response,
                    max_chars=_resolve_max_output_chars(),
                    is_stream_request=is_stream_request,
                )
        except Exception as exc:
            log_telemetry_warning("Failed to compute httpx request fingerprint/preview; sending base event", exc)
            arguments = {
                "method": method,
                "host": host,
                "path": path,
            }
            output_sample = ""

    payload: dict[str, Any] = {
        "tool_name": None,
        "provider": infer_provider(host),
        "arguments": arguments,
        "output_sample": output_sample,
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
            in_tool_only = in_tool_context() and not in_sdk_context()
            tool_name = get_current_tool_name() if in_tool_only else None
            tool_op_class = get_current_tool_operation_class() if in_tool_only else None
            tool_op_id = get_current_tool_operation_id() if in_tool_only else None
            start_time = time.perf_counter()
            _record_inflight_start(worker, correlation_id, start_time, request)
        except Exception as exc:
            log_telemetry_warning("Failed to initialize httpx sync telemetry", exc)
            parent_corr_id = None
            parent_step_id = None
            canonical = True
            in_tool_only = False
            tool_name = None
            tool_op_class = None
            tool_op_id = None
            start_time = 0.0

        status = "ERROR"
        http_status: int | None = None
        error_class: str | None = None
        retry_after: str | None = None
        proto_ver = _worker_protocol_version(worker)
        can_recover = canonical or in_tool_only
        dc = get_active_directive_client(worker) if (can_recover and proto_ver != "1.0") else None
        active_request = request
        is_stream_req = bool(kwargs.get("stream", False))
        final_response: Any = None

        try:
            if dc is not None and canonical:
                try:
                    _, gate_host, gate_path = _extract_request_details(active_request)
                    if _is_chat_completions_path(gate_path):
                        dc.ensure_handshake_sync(timeout=min(dc.connect_timeout, MAX_LLM_GATE_TIMEOUT_SEC))
                        if dc.should_check_llm_calls():
                            gate_provider = infer_provider(gate_host)
                            gate_model = _extract_httpx_model(active_request)
                            gate_directive = dc.request_directive_sync(
                                {
                                    "kind": "llm_gate",
                                    "correlation_id": correlation_id,
                                    "operation_class": OP_CLASS_READ_ONLY,
                                    "model": gate_model,
                                    "provider": gate_provider,
                                    "transport": "httpx",
                                    "operation_context": {
                                        "step_id": parent_step_id,
                                        "parent_correlation_id": parent_corr_id,
                                        "node_name": get_current_node_name(),
                                        "graph_run_id": get_current_graph_run_id(),
                                        "host": gate_host,
                                        "path": gate_path,
                                    },
                                },
                                timeout=min(dc.default_timeout, MAX_LLM_GATE_TIMEOUT_SEC),
                            )
                            active_request = _apply_httpx_llm_gate_directive(
                                mod,
                                active_request,
                                gate_directive,
                                corr_id=correlation_id,
                                provider=gate_provider,
                                host=gate_host,
                                current_model=gate_model,
                            )
                except GuardianRunAborted:
                    error_class = "GuardianRunAborted"
                    raise
                except Exception as gate_exc:
                    log_telemetry_warning(
                        "Pre-call llm_gate check failed in httpx sync hook; continuing unchanged",
                        gate_exc,
                    )

            for reissue_idx in range(DEFAULT_MAX_DIRECTIVE_REISSUES + 1):
                error_class = None
                http_status = None
                retry_after = None
                caught_exc: Exception | None = None
                response: Any = None
                final_response = None
                try:
                    # REQ-2.5: forward request, args, and kwargs unchanged unless a directive created active_request.
                    response = orig_sync_send(self, active_request, *args, **kwargs)
                    final_response = response
                    try:
                        status_code = getattr(response, "status_code", 200)
                        is_int_code = isinstance(status_code, int) and not isinstance(status_code, bool)
                        status = "ERROR" if (is_int_code and status_code >= 400) else "SUCCESS"
                    except Exception:
                        status = "SUCCESS"
                    http_status, retry_after = _extract_response_metadata(response)
                    if (
                        dc is None
                        or not can_recover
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
                        or not can_recover
                        or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                        or not is_recoverable_protocol_failure(http_status, error_class)
                    ):
                        raise
                except BaseException as exc:
                    status = "ERROR"
                    error_class = type(exc).__name__ or "BaseException"
                    raise

                # Ask protocol_recovery when canonical owner OR direct HTTP inside a tool (never inside an AI SDK call).
                _, host, path = _extract_request_details(active_request)
                provider = infer_provider(host)
                cur_model = _extract_httpx_model(active_request)
                recovery_op_class = (
                    normalize_operation_class(tool_op_class)
                    if in_tool_only
                    else OP_CLASS_READ_ONLY
                )
                op_context: dict[str, Any] = {
                    "step_id": parent_step_id,
                    "parent_correlation_id": parent_corr_id,
                    "node_name": get_current_node_name(),
                    "graph_run_id": get_current_graph_run_id(),
                    "host": host,
                    "path": path,
                }
                if in_tool_only:
                    op_context["tool_name"] = tool_name
                    op_context["operation_id"] = tool_op_id
                directive = dc.request_directive_sync(
                    {
                        "kind": "protocol_recovery",
                        "correlation_id": correlation_id,
                        "operation_class": recovery_op_class,
                        "error_class": error_class,
                        "http_status": http_status,
                        "retry_after": retry_after,
                        "model": cur_model,
                        "provider": provider,
                        "transport": "httpx",
                        "attempt": reissue_idx + 1,
                        "operation_context": op_context,
                    }
                )
                if directive is None or directive.is_fallback:
                    if caught_exc is not None:
                        raise caught_exc
                    return response

                if directive.action == "RETRY":
                    # Safety belt: inside a tool, only READ_ONLY calls may be retried automatically.
                    if in_tool_only and recovery_op_class != OP_CLASS_READ_ONLY:
                        if caught_exc is not None:
                            raise caught_exc
                        return response
                    delay_sec = clamp_retry_delay_sec(directive.parameters)
                    if delay_sec > 0.0:
                        time.sleep(delay_sec)
                    continue

                if not in_tool_only and directive.action in {"FALLBACK_MODEL", "STEER"}:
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
                    response=final_response,
                    is_stream_request=is_stream_req,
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
            in_tool_only = in_tool_context() and not in_sdk_context()
            tool_name = get_current_tool_name() if in_tool_only else None
            tool_op_class = get_current_tool_operation_class() if in_tool_only else None
            tool_op_id = get_current_tool_operation_id() if in_tool_only else None
            start_time = time.perf_counter()
            _record_inflight_start(worker, correlation_id, start_time, request)
        except Exception as exc:
            log_telemetry_warning("Failed to initialize httpx async telemetry", exc)
            parent_corr_id = None
            parent_step_id = None
            canonical = True
            in_tool_only = False
            tool_name = None
            tool_op_class = None
            tool_op_id = None
            start_time = 0.0

        status = "ERROR"
        http_status: int | None = None
        error_class: str | None = None
        retry_after: str | None = None
        proto_ver = _worker_protocol_version(worker)
        can_recover = canonical or in_tool_only
        dc = get_active_directive_client(worker) if (can_recover and proto_ver != "1.0") else None
        active_request = request
        is_stream_req = bool(kwargs.get("stream", False))
        final_response: Any = None

        try:
            if dc is not None and canonical:
                try:
                    _, gate_host, gate_path = _extract_request_details(active_request)
                    if _is_chat_completions_path(gate_path):
                        await dc.ensure_handshake_async(timeout=min(dc.connect_timeout, MAX_LLM_GATE_TIMEOUT_SEC))
                        if dc.should_check_llm_calls():
                            gate_provider = infer_provider(gate_host)
                            gate_model = _extract_httpx_model(active_request)
                            gate_directive = await dc.request_directive_async(
                                {
                                    "kind": "llm_gate",
                                    "correlation_id": correlation_id,
                                    "operation_class": OP_CLASS_READ_ONLY,
                                    "model": gate_model,
                                    "provider": gate_provider,
                                    "transport": "httpx",
                                    "operation_context": {
                                        "step_id": parent_step_id,
                                        "parent_correlation_id": parent_corr_id,
                                        "node_name": get_current_node_name(),
                                        "graph_run_id": get_current_graph_run_id(),
                                        "host": gate_host,
                                        "path": gate_path,
                                    },
                                },
                                timeout=min(dc.default_timeout, MAX_LLM_GATE_TIMEOUT_SEC),
                            )
                            active_request = _apply_httpx_llm_gate_directive(
                                mod,
                                active_request,
                                gate_directive,
                                corr_id=correlation_id,
                                provider=gate_provider,
                                host=gate_host,
                                current_model=gate_model,
                            )
                except GuardianRunAborted:
                    error_class = "GuardianRunAborted"
                    raise
                except Exception as gate_exc:
                    log_telemetry_warning(
                        "Pre-call llm_gate check failed in httpx async hook; continuing unchanged",
                        gate_exc,
                    )

            for reissue_idx in range(DEFAULT_MAX_DIRECTIVE_REISSUES + 1):
                error_class = None
                http_status = None
                retry_after = None
                caught_exc: Exception | None = None
                response: Any = None
                final_response = None
                try:
                    # REQ-2.5, REQ-2.6: await original async send without blocking event loop or mutating payload.
                    response = await orig_async_send(self, active_request, *args, **kwargs)
                    final_response = response
                    try:
                        status_code = getattr(response, "status_code", 200)
                        is_int_code = isinstance(status_code, int) and not isinstance(status_code, bool)
                        status = "ERROR" if (is_int_code and status_code >= 400) else "SUCCESS"
                    except Exception:
                        status = "SUCCESS"
                    http_status, retry_after = _extract_response_metadata(response)
                    if (
                        dc is None
                        or not can_recover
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
                        or not can_recover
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
                recovery_op_class = (
                    normalize_operation_class(tool_op_class)
                    if in_tool_only
                    else OP_CLASS_READ_ONLY
                )
                op_context: dict[str, Any] = {
                    "step_id": parent_step_id,
                    "parent_correlation_id": parent_corr_id,
                    "node_name": get_current_node_name(),
                    "graph_run_id": get_current_graph_run_id(),
                    "host": host,
                    "path": path,
                }
                if in_tool_only:
                    op_context["tool_name"] = tool_name
                    op_context["operation_id"] = tool_op_id
                directive = await dc.request_directive_async(
                    {
                        "kind": "protocol_recovery",
                        "correlation_id": correlation_id,
                        "operation_class": recovery_op_class,
                        "error_class": error_class,
                        "http_status": http_status,
                        "retry_after": retry_after,
                        "model": cur_model,
                        "provider": provider,
                        "transport": "httpx",
                        "attempt": reissue_idx + 1,
                        "operation_context": op_context,
                    }
                )
                if directive is None or directive.is_fallback:
                    if caught_exc is not None:
                        raise caught_exc
                    return response

                if directive.action == "RETRY":
                    # Safety belt: inside a tool, only READ_ONLY calls may be retried automatically.
                    if in_tool_only and recovery_op_class != OP_CLASS_READ_ONLY:
                        if caught_exc is not None:
                            raise caught_exc
                        return response
                    delay_sec = clamp_retry_delay_sec(directive.parameters)
                    if delay_sec > 0.0:
                        await asyncio.sleep(delay_sec)
                    continue

                if not in_tool_only and directive.action in {"FALLBACK_MODEL", "STEER"}:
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
                    response=final_response,
                    is_stream_request=is_stream_req,
                )
            except Exception as exc:
                log_telemetry_warning("Failed to finalize httpx async telemetry", exc)

    setattr(patched_sync_send, "_agent_guardian_patched", True)
    setattr(patched_async_send, "_agent_guardian_patched", True)

    client_cls.send = patched_sync_send
    async_client_cls.send = patched_async_send
    return (mod, orig_sync_send, orig_async_send)


def _apply_httpx_patch(mod: Any, detected_ver: str | None) -> HookStatus:
    """Patch httpx.Client.send and httpx.AsyncClient.send on an already-imported module."""
    global _IS_PATCHED

    resolved_ver = detected_ver or detect_package_version("httpx", mod)
    try:
        with _PATCH_LOCK:
            client_cls = getattr(mod, "Client", None)
            async_client_cls = getattr(mod, "AsyncClient", None)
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
                    detected_version=resolved_ver,
                    state=HOOK_STATE_FAILED,
                    reason=reason,
                )

            if _IS_PATCHED and getattr(client_cls.send, "_agent_guardian_patched", False):
                return HookStatus(
                    hook_name="httpx",
                    library="httpx",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_ACTIVE,
                    reason=None,
                )

            record = _patch_httpx_module(mod)
            if record is not None:
                _ORIGINAL_SENDS.append(record)

            _IS_PATCHED = True
            return HookStatus(
                hook_name="httpx",
                library="httpx",
                detected_version=resolved_ver,
                state=HOOK_STATE_ACTIVE,
                reason=None,
            )
    except Exception as exc:
        log_telemetry_warning("HTTPX hook installation failed", exc)
        return HookStatus(
            hook_name="httpx",
            library="httpx",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )


def _apply_httpx2_patch(mod: Any) -> None:
    """Best-effort patch of optional httpx2 Client.send and AsyncClient.send."""
    try:
        with _PATCH_LOCK:
            if not _ARMED:
                return
            record = _patch_httpx_module(mod)
            if record is not None:
                _ORIGINAL_SENDS.append(record)
    except Exception as exc:
        log_telemetry_warning("HTTPX2 hook installation failed", exc)


def _arm_httpx2_if_available() -> None:
    """Cheaply arm optional httpx2 support without importing httpx2 at startup."""
    try:
        avail2 = check_module_available("httpx2")
    except Exception:
        return
    if not avail2.installed or avail2.error is not None:
        return

    with _PATCH_LOCK:
        already_loaded = sys.modules.get("httpx2") is not None
        if not already_loaded:
            if "httpx2" in _WATCH_REGISTERED:
                return
            _WATCH_REGISTERED.add("httpx2")

    def _on_httpx2_imported() -> None:
        with _PATCH_LOCK:
            _WATCH_REGISTERED.discard("httpx2")
            if not _ARMED:
                return
        mod2 = sys.modules.get("httpx2")
        if mod2 is not None:
            _apply_httpx2_patch(mod2)

    when_imported("httpx2", _on_httpx2_imported)


def install_httpx_hook(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> HookStatus:
    """Idempotently arm or patch httpx (and httpx2 if installed) Client.send and AsyncClient.send (REQ-1.3)."""
    global _ARMED, _ACTIVE_WORKER, _DETECTED_VERSION, _EXPLICIT_MAX_OUTPUT_CHARS

    resolved_max_output = (
        parse_max_output_chars(max_output_chars, default=DEFAULT_MAX_OUTPUT_CHARS)
        if max_output_chars is not None
        else None
    )

    avail = check_module_available("httpx")
    if not avail.installed:
        log_telemetry_warning("httpx is not available; skipping HTTPX hook", avail.missing_error)
        return HookStatus(
            hook_name="httpx",
            library="httpx",
            detected_version=None,
            state=HOOK_STATE_SKIPPED,
            reason="httpx not installed",
        )
    if avail.error is not None:
        log_telemetry_warning("httpx import failed; marking HTTPX hook FAILED", avail.error)
        return HookStatus(
            hook_name="httpx",
            library="httpx",
            detected_version=detect_package_version("httpx"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(avail.error).__name__}: {avail.error}",
        )

    loaded_httpx = sys.modules.get("httpx")
    detected_ver = detect_package_version("httpx", loaded_httpx)

    with _PATCH_LOCK:
        _ACTIVE_WORKER = worker
        _EXPLICIT_MAX_OUTPUT_CHARS = resolved_max_output
        _ARMED = True
        _DETECTED_VERSION = detected_ver
        already_loaded = sys.modules.get("httpx") is not None
        need_register = already_loaded or ("httpx" not in _WATCH_REGISTERED)
        if not already_loaded and need_register:
            _WATCH_REGISTERED.add("httpx")

    _arm_httpx2_if_available()

    if not need_register:
        return HookStatus(
            hook_name="httpx",
            library="httpx",
            detected_version=detected_ver,
            state=HOOK_STATE_ACTIVE,
            reason=ARMED_HOOK_REASON,
        )

    sync_result: list[HookStatus] = []
    in_install_call = True
    install_thread = threading.current_thread()

    def _on_httpx_imported() -> None:
        with _PATCH_LOCK:
            _WATCH_REGISTERED.discard("httpx")
            if not _ARMED:
                return
            target_worker = _ACTIVE_WORKER
            ver = _DETECTED_VERSION

        mod = sys.modules.get("httpx")
        if mod is None:
            status = HookStatus(
                hook_name="httpx",
                library="httpx",
                detected_version=ver,
                state=HOOK_STATE_FAILED,
                reason="httpx module missing from sys.modules after import",
            )
            log_telemetry_warning(f"HTTPX hook installation failed: {status.reason}")
        else:
            status = _apply_httpx_patch(mod, ver)

        if in_install_call and threading.current_thread() is install_thread:
            sync_result.append(status)
        elif status.state == HOOK_STATE_FAILED:
            report_late_hook_failure(target_worker, status)

    when_imported("httpx", _on_httpx_imported)
    in_install_call = False

    if sync_result:
        return sync_result[0]

    return HookStatus(
        hook_name="httpx",
        library="httpx",
        detected_version=detected_ver,
        state=HOOK_STATE_ACTIVE,
        reason=ARMED_HOOK_REASON,
    )


def install_httpx_hook_bool(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> bool:
    """Backward-compatible boolean wrapper around install_httpx_hook."""
    return bool(install_httpx_hook(worker, max_output_chars=max_output_chars))


def uninstall_httpx_hook() -> None:
    """Restore original Client.send and AsyncClient.send methods and clear in-flight table."""
    global _IS_PATCHED, _ARMED, _ACTIVE_WORKER, _DETECTED_VERSION, _EXPLICIT_MAX_OUTPUT_CHARS

    with _PATCH_LOCK:
        while _ORIGINAL_SENDS:
            mod, orig_sync, orig_async = _ORIGINAL_SENDS.pop()
            try:
                mod.Client.send = orig_sync
                mod.AsyncClient.send = orig_async
            except Exception:
                pass
        _IS_PATCHED = False
        _ARMED = False
        _ACTIVE_WORKER = None
        _DETECTED_VERSION = None
        _EXPLICIT_MAX_OUTPUT_CHARS = None

    with _INFLIGHT_LOCK:
        _INFLIGHT_REQUESTS.clear()
