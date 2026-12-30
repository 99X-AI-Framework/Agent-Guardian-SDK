"""Idempotent synchronous requests.Session.send interception hook (REQ-2.1, REQ-2.3, REQ-2.5, REQ-2.6)."""

from __future__ import annotations

from datetime import datetime, timezone
import functools
import json
import os
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit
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
_ORIGINAL_SEND: Any = None
_PATCHED_SESSION_CLS: Any = None
_ACTIVE_WORKER: Any = None
_EXPLICIT_MAX_OUTPUT_CHARS: int | None = None

_FALLBACK_LOCK = threading.Lock()
_FALLBACK_SEQ = 0
_FALLBACK_STEP = 0

_IDEMPOTENCY_HEADER_NAMES = frozenset({"idempotency-key", "x-idempotency-key"})


def infer_requests_provider(host: str | None, *, protocol_version: str = "1.1") -> str:
    """Infer contract-compliant LLM_CALL provider from host, using 'requests' fallback under v1.1."""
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
    return "httpx" if protocol_version == "1.0" else "requests"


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


def _allocate_step_id(worker: Any, parent_step_id: str | None, is_transport_detail: bool) -> str:
    if parent_step_id:
        return parent_step_id
    if worker is not None and hasattr(worker, "next_step_id") and callable(worker.next_step_id):
        return str(worker.next_step_id())
    return _fallback_next_step_id()


def _extract_prepared_request_details(request: Any) -> tuple[str, str, str, bool]:
    """Extract (method, host[:port], path, idempotency_key_present) without reading secret values."""
    try:
        method = str(getattr(request, "method", "GET") or "GET").upper()
    except Exception:
        method = "GET"

    host = ""
    path = "/"
    try:
        raw_url = str(getattr(request, "url", "") or "")
        parsed = urlsplit(raw_url)
        raw_host = parsed.hostname or ""
        try:
            port = parsed.port
        except ValueError:
            port = None
        if raw_host and port is not None:
            host = f"[{raw_host}]:{port}" if ":" in raw_host else f"{raw_host}:{port}"
        else:
            host = raw_host
        path = parsed.path or "/"
    except Exception:
        host = ""
        path = "/"

    idempotency_present = False
    try:
        headers = getattr(request, "headers", None)
        if headers is not None and hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).strip().lower() in _IDEMPOTENCY_HEADER_NAMES and str(v or "").strip():
                    idempotency_present = True
                    break
    except Exception:
        idempotency_present = False

    return method, host, path, idempotency_present


def _classify_requests_exception(exc: BaseException, requests_mod: Any) -> str:
    """Classify requests transport failures, checking Timeout before ConnectionError (ConnectTimeout MRO)."""
    req_exc = getattr(requests_mod, "exceptions", None) if requests_mod is not None else None
    if req_exc is None:
        req_exc = sys.modules.get("requests.exceptions")
    if req_exc is not None:
        timeout_cls = getattr(req_exc, "Timeout", None)
        if timeout_cls is not None and isinstance(exc, timeout_cls):
            return "Timeout"
        ssl_cls = getattr(req_exc, "SSLError", None)
        if ssl_cls is not None and isinstance(exc, ssl_cls):
            return "SSLError"
        conn_cls = getattr(req_exc, "ConnectionError", None)
        if conn_cls is not None and isinstance(exc, conn_cls):
            return "ConnectionError"
    return type(exc).__name__ or "RequestException"


def _extract_response_metadata(response: Any) -> tuple[int | None, str | None]:
    """Extract (http_status, retry_after) from a requests.Response without consuming body streams."""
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
        if headers is not None and hasattr(headers, "get"):
            raw_ra = headers.get("Retry-After")
            if raw_ra is not None:
                stripped = str(raw_ra).strip()
                if stripped:
                    retry_after = stripped
    except Exception:
        retry_after = None

    return http_status, retry_after


def _worker_protocol_version(worker: Any) -> str:
    ver = getattr(worker, "protocol_version", None)
    if isinstance(ver, str) and ver in {"1.0", "1.1"}:
        return ver
    return "1.1"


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


def _extract_requests_body_bytes(request: Any) -> bytes | None:
    """Return materialized PreparedRequest body bytes without consuming streaming bodies."""
    try:
        body = getattr(request, "body", None)
        if isinstance(body, (bytes, bytearray)):
            return bytes(body[:MAX_FINGERPRINT_BODY_BYTES])
        if isinstance(body, memoryview):
            return bytes(body[:MAX_FINGERPRINT_BODY_BYTES])
        if isinstance(body, str):
            return body.encode("utf-8", errors="replace")[:MAX_FINGERPRINT_BODY_BYTES]
    except Exception:
        pass
    return None


def _read_requests_json_body(request: Any) -> dict[str, Any] | None:
    try:
        body = getattr(request, "body", None)
        if isinstance(body, (bytes, bytearray)):
            raw_text = body.decode("utf-8")
        elif isinstance(body, str):
            raw_text = body
        else:
            return None
        if not raw_text:
            return None
        parsed = json.loads(raw_text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _extract_requests_model(request: Any) -> str | None:
    body = _read_requests_json_body(request)
    if body is None:
        return None
    val = body.get("model")
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def _is_chat_completions_path(path: str | None) -> bool:
    """Return True when an HTTP path targets a /chat/completions endpoint."""
    return isinstance(path, str) and path.rstrip("/").endswith("/chat/completions")


_LLM_GATE_ALLOW_ACTIONS = frozenset({"CONTINUE", "OBSERVE_ONLY", "APPROVE"})
_LLM_GATE_ABORT_ACTIONS = frozenset({"ABORT", "TERMINATE"})


def _apply_requests_directive_rewrite(
    request: Any,
    directive: Directive,
    *,
    provider: str,
    host: str,
    current_model: str | None,
    steer_prefix: str = "",
) -> Any | None:
    """Clone PreparedRequest with FALLBACK_MODEL or STEER applied, or return None on refusal (REQ-2.5, REQ-7.3)."""
    body = _read_requests_json_body(request)
    if body is None:
        log_telemetry_warning(f"Cannot apply {directive.action} to non-JSON requests body")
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
            log_telemetry_warning(f"Refused FALLBACK_MODEL directive in requests hook: {refusal}")
            return None
        updated_body = {**body, "model": new_model}
    elif directive.action == "STEER":
        steer_msg, steer_err = extract_steer_message(directive.parameters, prefix=steer_prefix)
        msgs = body.get("messages")
        if steer_msg is None or not isinstance(msgs, list):
            log_telemetry_warning(
                f"Refused STEER directive in requests hook: {steer_err or 'messages list missing'}"
            )
            return None
        updated_body = {**body, "messages": [*msgs, steer_msg]}
    else:
        return None

    try:
        new_bytes = json.dumps(updated_body).encode("utf-8")
        cloned = request.copy() if hasattr(request, "copy") and callable(request.copy) else request
        cloned.body = new_bytes
        if hasattr(cloned, "headers") and cloned.headers is not None:
            cloned.headers["Content-Length"] = str(len(new_bytes))
        return cloned
    except Exception as exc:
        log_telemetry_warning(f"Failed to construct rewritten requests PreparedRequest for {directive.action}", exc)
        return None


def _apply_requests_llm_gate_directive(
    request: Any,
    directive: Directive | None,
    *,
    corr_id: str,
    provider: str,
    host: str,
    current_model: str | None,
) -> Any:
    """Apply advisory pre-call llm_gate directive to a direct requests /chat/completions call."""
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
        rewritten = _apply_requests_directive_rewrite(
            request,
            directive,
            provider=provider,
            host=host,
            current_model=current_model,
            steer_prefix=STEER_MESSAGE_PREFIX,
        )
        return rewritten if rewritten is not None else request
    log_telemetry_warning(
        f"Ignoring unsupported llm_gate directive action {directive.action!r} in requests hook"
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
def _emit_requests_telemetry(
    request: Any,
    *,
    status: str,
    http_status: int | None,
    error_class: str | None,
    retry_after: str | None,
    duration_ms: int,
    parent_corr_id: str | None,
    parent_step_id: str | None,
    canonical_owner: bool | None = None,
    correlation_id: str | None = None,
    response: Any = None,
    is_stream_request: bool = False,
) -> None:
    worker = _ACTIVE_WORKER
    if worker is None:
        return

    proto_ver = _worker_protocol_version(worker)
    method, host, path, idempotency_present = _extract_prepared_request_details(request)
    if canonical_owner is None:
        resolved_canonical = parent_corr_id is None
    else:
        resolved_canonical = bool(canonical_owner)
    is_transport_detail = not resolved_canonical
    step_id = _allocate_step_id(worker, parent_step_id, is_transport_detail)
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
            body_bytes = _extract_requests_body_bytes(request)
            arguments["request_fingerprint"] = compute_request_fingerprint(method, url_str, body_bytes)
            arguments["request_preview"] = build_request_preview(url_str, body_bytes)
            if response is not None:
                output_sample = extract_response_output_sample(
                    response,
                    max_chars=_resolve_max_output_chars(),
                    is_stream_request=is_stream_request,
                )
        except Exception as exc:
            log_telemetry_warning("Failed to compute requests fingerprint/preview; sending base event", exc)
            arguments = {
                "method": method,
                "host": host,
                "path": path,
            }
            output_sample = ""

    payload: dict[str, Any] = {
        "tool_name": None,
        "provider": infer_requests_provider(host, protocol_version=proto_ver),
        "arguments": arguments,
        "output_sample": output_sample,
        "status": status,
        "duration_ms": max(0, int(duration_ms)),
        "is_transport_detail": is_transport_detail,
    }
    if proto_ver != "1.0":
        payload["transport"] = "requests"
        payload["canonical_owner"] = resolved_canonical
        payload["http_status"] = http_status
        payload["error_class"] = error_class
        payload["retry_after"] = retry_after
        payload["idempotency_key_present"] = idempotency_present

    _build_and_dispatch(
        worker,
        protocol_version=proto_ver,
        payload=payload,
        step_id=step_id,
        correlation_id=resolved_corr_id,
        parent_correlation_id=parent_corr_id,
    )


def _apply_requests_patch(detected_ver: str | None) -> HookStatus:
    """Patch requests.sessions.Session.send (or requests.Session.send) after import."""
    global _IS_PATCHED, _ORIGINAL_SEND, _PATCHED_SESSION_CLS

    requests_mod = sys.modules.get("requests")
    sessions_mod = sys.modules.get("requests.sessions")
    resolved_ver = detected_ver or detect_package_version("requests", requests_mod)

    try:
        with _PATCH_LOCK:
            session_cls = getattr(sessions_mod, "Session", None) if sessions_mod is not None else None
            if session_cls is None and requests_mod is not None:
                session_cls = getattr(requests_mod, "Session", None)
            if session_cls is None or not hasattr(session_cls, "send"):
                reason = "requests.Session.send attribute missing"
                log_telemetry_warning(f"requests hook installation failed: {reason}")
                return HookStatus(
                    hook_name="requests",
                    library="requests",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_FAILED,
                    reason=reason,
                )

            if _IS_PATCHED and getattr(session_cls.send, "_agent_guardian_patched", False):
                return HookStatus(
                    hook_name="requests",
                    library="requests",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_ACTIVE,
                    reason=None,
                )

            orig_send = session_cls.send

            @functools.wraps(orig_send)
            def patched_send(self: Any, request: Any, **kwargs: Any) -> Any:
                try:
                    parent_corr_id = current_correlation_id.get()
                    parent_step_id = current_step_id.get()
                    canonical = is_canonical_owner(OWNER_HTTP)
                    in_tool_only = in_tool_context() and not in_sdk_context()
                    tool_name = get_current_tool_name() if in_tool_only else None
                    tool_op_class = get_current_tool_operation_class() if in_tool_only else None
                    tool_op_id = get_current_tool_operation_id() if in_tool_only else None
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize requests telemetry", exc)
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
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                can_recover = canonical or in_tool_only
                dc = get_active_directive_client(worker_ref) if (can_recover and proto_ver != "1.0") else None
                corr_id = str(uuid.uuid4())
                active_request = request
                is_stream_req = bool(kwargs.get("stream", False))
                final_response: Any = None

                try:
                    if dc is not None and canonical:
                        try:
                            _, gate_host, gate_path, _ = _extract_prepared_request_details(active_request)
                            if _is_chat_completions_path(gate_path):
                                dc.ensure_handshake_sync(timeout=min(dc.connect_timeout, MAX_LLM_GATE_TIMEOUT_SEC))
                                if dc.should_check_llm_calls():
                                    gate_provider = infer_requests_provider(gate_host, protocol_version=proto_ver)
                                    gate_model = _extract_requests_model(active_request)
                                    gate_directive = dc.request_directive_sync(
                                        {
                                            "kind": "llm_gate",
                                            "correlation_id": corr_id,
                                            "operation_class": OP_CLASS_READ_ONLY,
                                            "model": gate_model,
                                            "provider": gate_provider,
                                            "transport": "requests",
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
                                    active_request = _apply_requests_llm_gate_directive(
                                        active_request,
                                        gate_directive,
                                        corr_id=corr_id,
                                        provider=gate_provider,
                                        host=gate_host,
                                        current_model=gate_model,
                                    )
                        except GuardianRunAborted:
                            error_class = "GuardianRunAborted"
                            raise
                        except Exception as gate_exc:
                            log_telemetry_warning(
                                "Pre-call llm_gate check failed in requests hook; continuing unchanged",
                                gate_exc,
                            )

                    for reissue_idx in range(DEFAULT_MAX_DIRECTIVE_REISSUES + 1):
                        error_class = None
                        http_status = None
                        retry_after = None
                        caught_exc: BaseException | None = None
                        response: Any = None
                        final_response = None
                        try:
                            # REQ-2.5: forward request and kwargs unchanged unless a directive created active_request.
                            response = orig_send(self, active_request, **kwargs)
                            final_response = response
                            http_status, retry_after = _extract_response_metadata(response)
                            status = "ERROR" if (http_status is not None and http_status >= 400) else "SUCCESS"
                            if (
                                dc is None
                                or not can_recover
                                or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                                or not is_recoverable_protocol_failure(http_status, None)
                            ):
                                return response
                        except BaseException as exc:
                            status = "ERROR"
                            caught_exc = exc
                            error_class = _classify_requests_exception(exc, sys.modules.get("requests"))
                            err_resp = getattr(exc, "response", None)
                            if err_resp is not None:
                                http_status, retry_after = _extract_response_metadata(err_resp)
                            if (
                                dc is None
                                or not can_recover
                                or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                                or not isinstance(exc, Exception)
                                or not is_recoverable_protocol_failure(http_status, error_class)
                            ):
                                raise

                        _, host, path, _ = _extract_prepared_request_details(active_request)
                        provider = infer_requests_provider(host, protocol_version=proto_ver)
                        cur_model = _extract_requests_model(active_request)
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
                                "correlation_id": corr_id,
                                "operation_class": recovery_op_class,
                                "error_class": error_class,
                                "http_status": http_status,
                                "retry_after": retry_after,
                                "model": cur_model,
                                "provider": provider,
                                "transport": "requests",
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
                            rewritten = _apply_requests_directive_rewrite(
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
                    try:
                        duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                        _emit_requests_telemetry(
                            active_request,
                            status=status,
                            http_status=http_status,
                            error_class=error_class,
                            retry_after=retry_after,
                            duration_ms=duration_ms,
                            parent_corr_id=parent_corr_id,
                            parent_step_id=parent_step_id,
                            canonical_owner=canonical,
                            correlation_id=corr_id,
                            response=final_response,
                            is_stream_request=is_stream_req,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to finalize requests telemetry", exc)

            setattr(patched_send, "_agent_guardian_patched", True)
            session_cls.send = patched_send
            _ORIGINAL_SEND = orig_send
            _PATCHED_SESSION_CLS = session_cls
            _IS_PATCHED = True
            return HookStatus(
                hook_name="requests",
                library="requests",
                detected_version=resolved_ver,
                state=HOOK_STATE_ACTIVE,
                reason=None,
            )
    except Exception as exc:
        log_telemetry_warning("requests hook installation failed", exc)
        return HookStatus(
            hook_name="requests",
            library="requests",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )


def install_requests_hook(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> HookStatus:
    """Idempotently arm or patch requests.Session.send (REQ-1.3, REQ-2.1, REQ-2.3, REQ-2.5, REQ-2.6)."""
    global _ARMED, _ACTIVE_WORKER, _DETECTED_VERSION, _EXPLICIT_MAX_OUTPUT_CHARS

    resolved_max_output = (
        parse_max_output_chars(max_output_chars, default=DEFAULT_MAX_OUTPUT_CHARS)
        if max_output_chars is not None
        else None
    )

    avail = check_module_available("requests")
    if not avail.installed:
        log_telemetry_warning("requests is not available; skipping requests hook", avail.missing_error)
        return HookStatus(
            hook_name="requests",
            library="requests",
            detected_version=None,
            state=HOOK_STATE_SKIPPED,
            reason="requests not installed",
        )
    if avail.error is not None:
        log_telemetry_warning("requests import failed; marking requests hook FAILED", avail.error)
        return HookStatus(
            hook_name="requests",
            library="requests",
            detected_version=detect_package_version("requests"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(avail.error).__name__}: {avail.error}",
        )

    loaded_requests = sys.modules.get("requests")
    detected_ver = detect_package_version("requests", loaded_requests)
    is_pkg = bool(
        (avail.spec is not None and getattr(avail.spec, "submodule_search_locations", None))
        or (loaded_requests is not None and hasattr(loaded_requests, "__path__"))
    )
    watch_target = "requests.sessions" if is_pkg else "requests"
    if loaded_requests is not None and sys.modules.get("requests.sessions") is None and hasattr(loaded_requests, "Session"):
        watch_target = "requests"

    with _PATCH_LOCK:
        _ACTIVE_WORKER = worker
        _EXPLICIT_MAX_OUTPUT_CHARS = resolved_max_output
        _ARMED = True
        _DETECTED_VERSION = detected_ver
        already_loaded = sys.modules.get(watch_target) is not None
        need_register = already_loaded or (watch_target not in _WATCH_REGISTERED)
        if not already_loaded and need_register:
            _WATCH_REGISTERED.add(watch_target)

    if not need_register:
        return HookStatus(
            hook_name="requests",
            library="requests",
            detected_version=detected_ver,
            state=HOOK_STATE_ACTIVE,
            reason=ARMED_HOOK_REASON,
        )

    sync_result: list[HookStatus] = []
    in_install_call = True
    install_thread = threading.current_thread()

    def _on_requests_imported() -> None:
        with _PATCH_LOCK:
            _WATCH_REGISTERED.discard(watch_target)
            if not _ARMED:
                return
            target_worker = _ACTIVE_WORKER
            ver = _DETECTED_VERSION

        status = _apply_requests_patch(ver)
        if in_install_call and threading.current_thread() is install_thread:
            sync_result.append(status)
        elif status.state == HOOK_STATE_FAILED:
            report_late_hook_failure(target_worker, status)

    when_imported(watch_target, _on_requests_imported)
    in_install_call = False

    if sync_result:
        return sync_result[0]

    return HookStatus(
        hook_name="requests",
        library="requests",
        detected_version=detected_ver,
        state=HOOK_STATE_ACTIVE,
        reason=ARMED_HOOK_REASON,
    )


def install_requests_hook_bool(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> bool:
    """Backward-compatible boolean wrapper around install_requests_hook."""
    return bool(install_requests_hook(worker, max_output_chars=max_output_chars))


def uninstall_requests_hook() -> None:
    """Restore original requests.Session.send method."""
    global _IS_PATCHED, _ARMED, _ORIGINAL_SEND, _PATCHED_SESSION_CLS, _ACTIVE_WORKER
    global _DETECTED_VERSION, _EXPLICIT_MAX_OUTPUT_CHARS

    with _PATCH_LOCK:
        if _IS_PATCHED and _PATCHED_SESSION_CLS is not None and _ORIGINAL_SEND is not None:
            try:
                _PATCHED_SESSION_CLS.send = _ORIGINAL_SEND
            except Exception:
                pass
        _IS_PATCHED = False
        _ARMED = False
        _ORIGINAL_SEND = None
        _PATCHED_SESSION_CLS = None
        _ACTIVE_WORKER = None
        _DETECTED_VERSION = None
        _EXPLICIT_MAX_OUTPUT_CHARS = None
