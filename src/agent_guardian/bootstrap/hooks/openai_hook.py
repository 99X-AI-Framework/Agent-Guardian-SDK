"""Idempotent OpenAI Python SDK chat.completions.create hook with canonical ownership.

SRS references: REQ-1.3, REQ-2.1, REQ-2.2, REQ-2.3, REQ-2.4, REQ-2.5, REQ-2.6,
REQ-3.4, REQ-4.1, REQ-4.2, REQ-6.4, SRS 4.3, SRS 5.3.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import functools
import hashlib
import json
import os
import re
import sys
import threading
import time
from typing import Any
import uuid

from agent_guardian.bootstrap.context import (
    OWNER_SDK,
    current_correlation_id,
    current_step_id,
    get_current_graph_run_id,
    get_current_node_name,
    is_canonical_owner,
    sdk_request_context,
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
    validate_same_provider_fallback,
)
from agent_guardian.bootstrap.hook_report import (
    ARMED_HOOK_REASON,
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
    HOOK_STATE_SKIPPED,
    HOOK_STATE_UNSUPPORTED,
    OPENAI_HOOK_NAME,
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


SUPPORTED_OPENAI_MIN_VERSION = (1, 0, 0)
SUPPORTED_OPENAI_MAX_VERSION_EXCLUSIVE = (4, 0, 0)
SUPPORTED_OPENAI_RANGE = ">=1.0.0,<4.0.0"

_PROMPT_PREVIEW_MAX_CHARS = 120
_IDEMPOTENCY_HEADER_NAMES = frozenset({"idempotency-key", "x-idempotency-key"})
_VERSION_COMPONENT_RE = re.compile(r"^(\d+)")
_WHITESPACE_RE = re.compile(r"\s+")

_EXCEPTION_STATUS_FALLBACK: dict[str, int] = {
    "BadRequestError": 400,
    "AuthenticationError": 401,
    "PermissionDeniedError": 403,
    "NotFoundError": 404,
    "ConflictError": 409,
    "UnprocessableEntityError": 422,
    "RateLimitError": 429,
    "InternalServerError": 500,
}

_PATCH_LOCK = threading.Lock()
_IS_PATCHED = False
_ARMED = False
_WATCH_REGISTERED: set[str] = set()
_DETECTED_VERSION: str | None = None
_ORIGINAL_SYNC_CREATE: Any = None
_ORIGINAL_ASYNC_CREATE: Any = None
_PATCHED_SYNC_CLS: Any = None
_PATCHED_ASYNC_CLS: Any = None
_ACTIVE_WORKER: Any = None
_MAX_OUTPUT_SAMPLE_LEN = DEFAULT_MAX_OUTPUT_CHARS

_FALLBACK_LOCK = threading.Lock()
_FALLBACK_SEQ = 0
_FALLBACK_STEP = 0


def parse_version_tuple(raw_version: str | None) -> tuple[int, int, int] | None:
    """Parse 'X.Y.Z' (including pre/post suffixes such as '1.52.0rc1') into an integer 3-tuple."""
    if not isinstance(raw_version, str) or not raw_version.strip():
        return None
    parts = raw_version.strip().split(".")
    nums: list[int] = []
    for part in parts[:3]:
        match = _VERSION_COMPONENT_RE.match(part.strip())
        if match is None:
            break
        nums.append(int(match.group(1)))
    if not nums:
        return None
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def is_supported_openai_version(raw_version: str | None) -> bool:
    """Return True when *raw_version* falls within SUPPORTED_OPENAI_RANGE (>=1.0.0,<4.0.0)."""
    parsed = parse_version_tuple(raw_version)
    if parsed is None:
        return False
    return SUPPORTED_OPENAI_MIN_VERSION <= parsed < SUPPORTED_OPENAI_MAX_VERSION_EXCLUSIVE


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


def _allocate_step_id(worker: Any, parent_step_id: str | None) -> str:
    if parent_step_id:
        return parent_step_id
    if worker is not None and hasattr(worker, "next_step_id") and callable(worker.next_step_id):
        return str(worker.next_step_id())
    return _fallback_next_step_id()


def _worker_protocol_version(worker: Any) -> str:
    ver = getattr(worker, "protocol_version", None)
    if isinstance(ver, str) and ver in {"1.0", "1.1"}:
        return ver
    return "1.1"


def _canonicalize_for_hash(value: Any) -> Any:
    """Convert arbitrary SDK message structures into deterministic JSON-serializable primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _canonicalize_for_hash(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_hash(item) for item in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return _canonicalize_for_hash(value.model_dump())
        except Exception:
            return str(value)
    return str(value)


def _extract_message_text(msg: Any) -> tuple[str, str]:
    """Return (role, text_snippet) from an OpenAI message dict or model object."""
    if isinstance(msg, dict):
        role = str(msg.get("role") or "user")
        content = msg.get("content")
    else:
        role = str(getattr(msg, "role", None) or "user")
        content = getattr(msg, "content", None)

    if isinstance(content, str):
        return role, content
    if isinstance(content, (list, tuple)):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
            elif isinstance(part, str):
                chunks.append(part)
        return role, " ".join(chunks)
    return role, ""


def _summarize_messages(messages: Any) -> tuple[int, str, str]:
    """Compute (messages_count, prompt_hash, bounded_redaction_friendly_preview) without raw prompt dumps.

    REQ-4.1, REQ-4.2, SRS 5.3: never emit raw message arrays or unbounded prompt text; emit a
    SHA-256 digest plus a short single-line plain-text preview that M2's Supervisor redactor can
    scan with standard secret patterns.
    """
    if messages is None:
        empty_hash = hashlib.sha256(b"[]").hexdigest()
        return 0, empty_hash, ""

    try:
        msg_list = list(messages) if not isinstance(messages, (str, bytes, dict)) else [messages]
    except Exception:
        msg_list = [messages]

    canonical_obj = _canonicalize_for_hash(msg_list)
    serialized = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    prompt_hash = hashlib.sha256(serialized).hexdigest()

    preview = ""
    if msg_list:
        role, text = _extract_message_text(msg_list[-1])
        collapsed = _WHITESPACE_RE.sub(" ", text).strip()
        raw_preview = f"{role}: {collapsed}" if collapsed else role
        if len(raw_preview) > _PROMPT_PREVIEW_MAX_CHARS:
            preview = raw_preview[: _PROMPT_PREVIEW_MAX_CHARS - 3] + "..."
        else:
            preview = raw_preview

    return len(msg_list), prompt_hash, preview


def _build_sdk_arguments(call_kwargs: dict[str, Any]) -> tuple[dict[str, Any], str | None, bool]:
    """Extract safe SDK request metadata, requested model, and idempotency-key boolean (SRS 4.3)."""
    raw_model = call_kwargs.get("model")
    requested_model = str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else None

    msg_count, prompt_hash, prompt_preview = _summarize_messages(call_kwargs.get("messages"))
    args: dict[str, Any] = {
        "endpoint": "chat.completions.create",
        "messages_count": msg_count,
        "prompt_hash": prompt_hash,
        "prompt_preview": prompt_preview,
    }

    temp = call_kwargs.get("temperature")
    if isinstance(temp, (int, float)) and not isinstance(temp, bool):
        args["temperature"] = float(temp)

    top_p = call_kwargs.get("top_p")
    if isinstance(top_p, (int, float)) and not isinstance(top_p, bool):
        args["top_p"] = float(top_p)

    for int_key in ("max_tokens", "max_completion_tokens", "n"):
        val = call_kwargs.get(int_key)
        if isinstance(val, int) and not isinstance(val, bool):
            args[int_key] = val

    stream_val = call_kwargs.get("stream")
    if isinstance(stream_val, bool):
        args["stream"] = stream_val

    tools_val = call_kwargs.get("tools")
    if isinstance(tools_val, (list, tuple)):
        args["tools_count"] = len(tools_val)

    resp_fmt = call_kwargs.get("response_format")
    if isinstance(resp_fmt, (dict, type)):
        args["has_response_format"] = True

    idempotency_present = False
    extra_headers = call_kwargs.get("extra_headers")
    if isinstance(extra_headers, dict):
        for k, v in extra_headers.items():
            if str(k).strip().lower() in _IDEMPOTENCY_HEADER_NAMES and str(v or "").strip():
                idempotency_present = True
                break

    return args, requested_model, idempotency_present


def _extract_completion_metadata(
    response: Any,
    *,
    requested_model: str | None,
    is_streaming: bool,
    max_output_chars: int,
) -> tuple[str | None, str, dict[str, int] | None, int]:
    """Extract (model, bounded_output_sample, token_usage, http_status) without consuming streams."""
    resp_model = getattr(response, "model", None)
    resolved_model = (
        str(resp_model).strip()
        if isinstance(resp_model, str) and resp_model.strip()
        else requested_model
    )

    bound = min(max(1, int(max_output_chars)), MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1)
    output_sample = ""
    if not is_streaming and response is not None:
        try:
            choices = getattr(response, "choices", None)
            if isinstance(choices, (list, tuple)) and choices:
                first_msg = getattr(choices[0], "message", None)
                content = getattr(first_msg, "content", None)
                if isinstance(content, str) and content:
                    output_sample = content[:bound]
                else:
                    tool_calls = getattr(first_msg, "tool_calls", None)
                    if isinstance(tool_calls, (list, tuple)) and tool_calls:
                        names: list[str] = []
                        for tc in tool_calls[:5]:
                            fn = getattr(tc, "function", None)
                            name = getattr(fn, "name", None)
                            if isinstance(name, str) and name:
                                names.append(name)
                        summary = f"[tool_calls: {', '.join(names) or len(tool_calls)}]"
                        output_sample = summary[:bound]
        except Exception:
            output_sample = ""

    token_usage: dict[str, int] | None = None
    try:
        usage = getattr(response, "usage", None)
        if usage is not None:
            extracted_usage: dict[str, int] = {}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                val = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    extracted_usage[key] = val
            if extracted_usage:
                token_usage = extracted_usage
    except Exception:
        token_usage = None

    return resolved_model, output_sample, token_usage, 200


def _classify_openai_exception(exc: BaseException) -> tuple[str, int | None, str | None]:
    """Extract (error_class, http_status, retry_after) from an OpenAI SDK exception (REQ-2.1, REQ-7.1)."""
    error_class = type(exc).__name__ or "OpenAIError"
    http_status: int | None = None
    retry_after: str | None = None

    try:
        code = getattr(exc, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599:
            http_status = code
    except Exception:
        http_status = None

    err_resp = getattr(exc, "response", None)
    if http_status is None and err_resp is not None:
        try:
            resp_code = getattr(err_resp, "status_code", None)
            if isinstance(resp_code, int) and not isinstance(resp_code, bool) and 100 <= resp_code <= 599:
                http_status = resp_code
        except Exception:
            pass

    if http_status is None:
        http_status = _EXCEPTION_STATUS_FALLBACK.get(error_class)

    headers_obj = getattr(err_resp, "headers", None) if err_resp is not None else getattr(exc, "headers", None)
    if headers_obj is not None and hasattr(headers_obj, "items"):
        try:
            for k, v in headers_obj.items():
                if str(k).strip().lower() == "retry-after":
                    stripped = str(v or "").strip()
                    if stripped:
                        retry_after = stripped
                        break
        except Exception:
            retry_after = None

    return error_class, http_status, retry_after


_LLM_GATE_ALLOW_ACTIONS = frozenset({"CONTINUE", "OBSERVE_ONLY", "APPROVE"})
_LLM_GATE_ABORT_ACTIONS = frozenset({"ABORT", "TERMINATE"})


def _apply_openai_llm_gate_directive(
    directive: Directive | None,
    active_kwargs: dict[str, Any],
    *,
    corr_id: str,
    model: str | None,
) -> tuple[dict[str, Any], bool]:
    """Handle advisory pre-call llm_gate directive for OpenAI calls; return (kwargs, was_steered)."""
    if directive is None or directive.is_fallback:
        return active_kwargs, False
    if directive.action in _LLM_GATE_ALLOW_ACTIONS:
        return active_kwargs, False
    if directive.action in _LLM_GATE_ABORT_ACTIONS:
        reason_param = directive.parameters.get("reason")
        reason_str = str(reason_param).strip() if isinstance(reason_param, str) and reason_param.strip() else None
        raise GuardianRunAborted(
            action=directive.action,
            reason=reason_str,
            correlation_id=corr_id,
            model=model,
        )
    if directive.action == "STEER":
        steer_msg, steer_err = extract_steer_message(
            directive.parameters,
            prefix=STEER_MESSAGE_PREFIX,
        )
        cur_msgs = active_kwargs.get("messages")
        if steer_msg is None or not isinstance(cur_msgs, (list, tuple)):
            log_telemetry_warning(
                f"Refused STEER llm_gate directive in OpenAI hook: {steer_err or 'messages list missing'}"
            )
            return active_kwargs, False
        return {**active_kwargs, "messages": [*list(cur_msgs), steer_msg]}, True
    log_telemetry_warning(
        f"Ignoring unsupported llm_gate directive action {directive.action!r} in OpenAI hook"
    )
    return active_kwargs, False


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
def _emit_openai_telemetry(
    worker: Any,
    *,
    protocol_version: str,
    sdk_arguments: dict[str, Any],
    model: str | None,
    output_sample: str,
    token_usage: dict[str, int] | None,
    status: str,
    http_status: int | None,
    error_class: str | None,
    retry_after: str | None,
    idempotency_present: bool,
    canonical_owner: bool,
    duration_ms: int,
    step_id: str,
    correlation_id: str,
    parent_corr_id: str | None,
) -> None:
    if worker is None or protocol_version == "1.0":
        return

    payload: dict[str, Any] = {
        "tool_name": None,
        "provider": "sdk:openai",
        "transport": "sdk",
        "model": model,
        "canonical_owner": bool(canonical_owner),
        "http_status": http_status,
        "error_class": error_class,
        "retry_after": retry_after,
        "idempotency_key_present": bool(idempotency_present),
        "token_usage": token_usage,
        "arguments": sdk_arguments,
        "output_sample": output_sample,
        "status": status,
        "duration_ms": max(0, int(duration_ms)),
        "is_transport_detail": not bool(canonical_owner),
    }

    _build_and_dispatch(
        worker,
        protocol_version=protocol_version,
        payload=payload,
        step_id=step_id,
        correlation_id=correlation_id,
        parent_correlation_id=parent_corr_id,
    )


def _apply_openai_patch(detected_ver: str | None) -> HookStatus:
    """Patch OpenAI Completions.create and AsyncCompletions.create after submodule import."""
    global _IS_PATCHED, _ORIGINAL_SYNC_CREATE, _ORIGINAL_ASYNC_CREATE
    global _PATCHED_SYNC_CLS, _PATCHED_ASYNC_CLS

    resolved_ver = detected_ver or detect_package_version("openai", sys.modules.get("openai"))
    try:
        from openai.resources.chat.completions import AsyncCompletions, Completions
    except Exception as exc:
        log_telemetry_warning("OpenAI Completions resource import failed", exc)
        return HookStatus(
            hook_name=OPENAI_HOOK_NAME,
            library="openai",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )

    try:
        with _PATCH_LOCK:
            if not hasattr(Completions, "create") or not hasattr(AsyncCompletions, "create"):
                reason = "Completions.create or AsyncCompletions.create missing"
                log_telemetry_warning(f"OpenAI hook installation failed: {reason}")
                return HookStatus(
                    hook_name=OPENAI_HOOK_NAME,
                    library="openai",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_FAILED,
                    reason=reason,
                )

            if _IS_PATCHED and getattr(Completions.create, "_agent_guardian_patched", False):
                return HookStatus(
                    hook_name=OPENAI_HOOK_NAME,
                    library="openai",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_ACTIVE,
                    reason=None,
                )

            orig_sync_create = Completions.create
            orig_async_create = AsyncCompletions.create

            @functools.wraps(orig_sync_create)
            def patched_sync_create(self: Any, *args: Any, **kwargs: Any) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                # Under frozen protocol 1.0, pass straight through so HTTP fallback emits v1.0 LLM_CALL.
                if worker_ref is None or proto_ver == "1.0":
                    return orig_sync_create(self, *args, **kwargs)

                try:
                    parent_corr_id = current_correlation_id.get()
                    parent_step_id = current_step_id.get()
                    canonical = is_canonical_owner(OWNER_SDK)
                    corr_id = str(uuid.uuid4())
                    step_id = _allocate_step_id(worker_ref, parent_step_id)
                    sdk_args, requested_model, idem_present = _build_sdk_arguments(kwargs)
                    is_streaming = bool(kwargs.get("stream") is True)
                    bound = _MAX_OUTPUT_SAMPLE_LEN
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize OpenAI sync telemetry", exc)
                    parent_corr_id = None
                    canonical = True
                    corr_id = str(uuid.uuid4())
                    step_id = "step-1"
                    sdk_args = {"endpoint": "chat.completions.create"}
                    requested_model = None
                    idem_present = False
                    is_streaming = False
                    bound = DEFAULT_MAX_OUTPUT_CHARS
                    start_time = 0.0

                status = "ERROR"
                resolved_model = requested_model
                output_sample = ""
                token_usage: dict[str, int] | None = None
                http_status: int | None = None
                error_class: str | None = None
                retry_after: str | None = None
                dc = get_active_directive_client(worker_ref) if canonical else None
                active_kwargs = kwargs
                client_base_url = str(getattr(getattr(self, "_client", None), "base_url", "") or "")

                try:
                    if dc is not None and canonical:
                        try:
                            dc.ensure_handshake_sync(timeout=min(dc.connect_timeout, MAX_LLM_GATE_TIMEOUT_SEC))
                            if dc.should_check_llm_calls():
                                gate_directive = dc.request_directive_sync(
                                    {
                                        "kind": "llm_gate",
                                        "correlation_id": corr_id,
                                        "operation_class": OP_CLASS_READ_ONLY,
                                        "model": requested_model,
                                        "provider": "sdk:openai",
                                        "transport": "sdk",
                                        "operation_context": {
                                            "step_id": step_id,
                                            "parent_correlation_id": parent_corr_id,
                                            "node_name": get_current_node_name(),
                                            "graph_run_id": get_current_graph_run_id(),
                                            "endpoint": "chat.completions.create",
                                            "base_url": client_base_url,
                                        },
                                    },
                                    timeout=min(dc.default_timeout, MAX_LLM_GATE_TIMEOUT_SEC),
                                )
                                active_kwargs, steered = _apply_openai_llm_gate_directive(
                                    gate_directive,
                                    active_kwargs,
                                    corr_id=corr_id,
                                    model=requested_model,
                                )
                                if steered:
                                    sdk_args, _, idem_present = _build_sdk_arguments(active_kwargs)
                        except GuardianRunAborted:
                            error_class = "GuardianRunAborted"
                            raise
                        except Exception as gate_exc:
                            log_telemetry_warning(
                                "Pre-call llm_gate check failed in OpenAI sync hook; continuing unchanged",
                                gate_exc,
                            )

                    for reissue_idx in range(DEFAULT_MAX_DIRECTIVE_REISSUES + 1):
                        error_class = None
                        http_status = None
                        retry_after = None
                        try:
                            with sdk_request_context(corr_id, step_id):
                                # REQ-2.5: forward arguments unchanged unless an explicit directive modified active_kwargs.
                                response = orig_sync_create(self, *args, **active_kwargs)
                            status = "SUCCESS"
                            try:
                                resolved_model, output_sample, token_usage, http_status = _extract_completion_metadata(
                                    response,
                                    requested_model=requested_model,
                                    is_streaming=is_streaming,
                                    max_output_chars=bound,
                                )
                            except Exception as meta_exc:
                                log_telemetry_warning("Failed to extract OpenAI sync response metadata", meta_exc)
                                http_status = 200
                            return response
                        except BaseException as exc:
                            status = "ERROR"
                            try:
                                error_class, http_status, retry_after = _classify_openai_exception(exc)
                            except Exception as cls_exc:
                                log_telemetry_warning("Failed to classify OpenAI sync exception", cls_exc)
                                error_class = type(exc).__name__ or "OpenAIError"

                            if (
                                dc is None
                                or not canonical
                                or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                                or not isinstance(exc, Exception)
                                or not is_recoverable_protocol_failure(http_status, error_class)
                            ):
                                raise

                            directive = dc.request_directive_sync(
                                {
                                    "kind": "protocol_recovery",
                                    "correlation_id": corr_id,
                                    "operation_class": OP_CLASS_READ_ONLY,
                                    "error_class": error_class,
                                    "http_status": http_status,
                                    "retry_after": retry_after,
                                    "model": requested_model,
                                    "provider": "sdk:openai",
                                    "transport": "sdk",
                                    "attempt": reissue_idx + 1,
                                    "operation_context": {
                                        "step_id": step_id,
                                        "parent_correlation_id": parent_corr_id,
                                        "node_name": get_current_node_name(),
                                        "graph_run_id": get_current_graph_run_id(),
                                        "endpoint": "chat.completions.create",
                                        "base_url": client_base_url,
                                    },
                                }
                            )
                            if directive is None or directive.is_fallback:
                                raise

                            if directive.action == "RETRY":
                                delay_sec = clamp_retry_delay_sec(directive.parameters)
                                if delay_sec > 0.0:
                                    time.sleep(delay_sec)
                                continue

                            if directive.action == "FALLBACK_MODEL":
                                new_model, refusal = validate_same_provider_fallback(
                                    parameters=directive.parameters,
                                    current_provider="sdk:openai",
                                    current_base_url=client_base_url,
                                    current_model=requested_model,
                                )
                                if new_model is None:
                                    log_telemetry_warning(
                                        f"Refused FALLBACK_MODEL directive in OpenAI sync hook: {refusal}"
                                    )
                                    raise
                                active_kwargs = {**active_kwargs, "model": new_model}
                                requested_model = new_model
                                resolved_model = new_model
                                sdk_args, _, idem_present = _build_sdk_arguments(active_kwargs)
                                continue

                            if directive.action == "STEER":
                                # SRS 5.2: prompt steering appends one advisory message; obedience is not guaranteed.
                                steer_msg, steer_err = extract_steer_message(directive.parameters)
                                cur_msgs = active_kwargs.get("messages")
                                if steer_msg is None or not isinstance(cur_msgs, (list, tuple)):
                                    log_telemetry_warning(
                                        f"Refused STEER directive in OpenAI sync hook: {steer_err or 'messages list missing'}"
                                    )
                                    raise
                                active_kwargs = {
                                    **active_kwargs,
                                    "messages": [*list(cur_msgs), steer_msg],
                                }
                                sdk_args, _, idem_present = _build_sdk_arguments(active_kwargs)
                                continue

                            raise
                finally:
                    try:
                        duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                        _emit_openai_telemetry(
                            worker_ref,
                            protocol_version=proto_ver,
                            sdk_arguments=sdk_args,
                            model=resolved_model,
                            output_sample=output_sample,
                            token_usage=token_usage,
                            status=status,
                            http_status=http_status,
                            error_class=error_class,
                            retry_after=retry_after,
                            idempotency_present=idem_present,
                            canonical_owner=canonical,
                            duration_ms=duration_ms,
                            step_id=step_id,
                            correlation_id=corr_id,
                            parent_corr_id=parent_corr_id,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to finalize OpenAI sync telemetry", exc)

            @functools.wraps(orig_async_create)
            async def patched_async_create(self: Any, *args: Any, **kwargs: Any) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                if worker_ref is None or proto_ver == "1.0":
                    return await orig_async_create(self, *args, **kwargs)

                try:
                    parent_corr_id = current_correlation_id.get()
                    parent_step_id = current_step_id.get()
                    canonical = is_canonical_owner(OWNER_SDK)
                    corr_id = str(uuid.uuid4())
                    step_id = _allocate_step_id(worker_ref, parent_step_id)
                    sdk_args, requested_model, idem_present = _build_sdk_arguments(kwargs)
                    is_streaming = bool(kwargs.get("stream") is True)
                    bound = _MAX_OUTPUT_SAMPLE_LEN
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize OpenAI async telemetry", exc)
                    parent_corr_id = None
                    canonical = True
                    corr_id = str(uuid.uuid4())
                    step_id = "step-1"
                    sdk_args = {"endpoint": "chat.completions.create"}
                    requested_model = None
                    idem_present = False
                    is_streaming = False
                    bound = DEFAULT_MAX_OUTPUT_CHARS
                    start_time = 0.0

                status = "ERROR"
                resolved_model = requested_model
                output_sample = ""
                token_usage: dict[str, int] | None = None
                http_status: int | None = None
                error_class: str | None = None
                retry_after: str | None = None
                dc = get_active_directive_client(worker_ref) if canonical else None
                active_kwargs = kwargs
                client_base_url = str(getattr(getattr(self, "_client", None), "base_url", "") or "")

                try:
                    if dc is not None and canonical:
                        try:
                            await dc.ensure_handshake_async(timeout=min(dc.connect_timeout, MAX_LLM_GATE_TIMEOUT_SEC))
                            if dc.should_check_llm_calls():
                                gate_directive = await dc.request_directive_async(
                                    {
                                        "kind": "llm_gate",
                                        "correlation_id": corr_id,
                                        "operation_class": OP_CLASS_READ_ONLY,
                                        "model": requested_model,
                                        "provider": "sdk:openai",
                                        "transport": "sdk",
                                        "operation_context": {
                                            "step_id": step_id,
                                            "parent_correlation_id": parent_corr_id,
                                            "node_name": get_current_node_name(),
                                            "graph_run_id": get_current_graph_run_id(),
                                            "endpoint": "chat.completions.create",
                                            "base_url": client_base_url,
                                        },
                                    },
                                    timeout=min(dc.default_timeout, MAX_LLM_GATE_TIMEOUT_SEC),
                                )
                                active_kwargs, steered = _apply_openai_llm_gate_directive(
                                    gate_directive,
                                    active_kwargs,
                                    corr_id=corr_id,
                                    model=requested_model,
                                )
                                if steered:
                                    sdk_args, _, idem_present = _build_sdk_arguments(active_kwargs)
                        except GuardianRunAborted:
                            error_class = "GuardianRunAborted"
                            raise
                        except Exception as gate_exc:
                            log_telemetry_warning(
                                "Pre-call llm_gate check failed in OpenAI async hook; continuing unchanged",
                                gate_exc,
                            )

                    for reissue_idx in range(DEFAULT_MAX_DIRECTIVE_REISSUES + 1):
                        error_class = None
                        http_status = None
                        retry_after = None
                        try:
                            with sdk_request_context(corr_id, step_id):
                                # REQ-2.5, REQ-2.6: await original coroutine without blocking the event loop.
                                response = await orig_async_create(self, *args, **active_kwargs)
                            status = "SUCCESS"
                            try:
                                resolved_model, output_sample, token_usage, http_status = _extract_completion_metadata(
                                    response,
                                    requested_model=requested_model,
                                    is_streaming=is_streaming,
                                    max_output_chars=bound,
                                )
                            except Exception as meta_exc:
                                log_telemetry_warning("Failed to extract OpenAI async response metadata", meta_exc)
                                http_status = 200
                            return response
                        except BaseException as exc:
                            status = "ERROR"
                            try:
                                error_class, http_status, retry_after = _classify_openai_exception(exc)
                            except Exception as cls_exc:
                                log_telemetry_warning("Failed to classify OpenAI async exception", cls_exc)
                                error_class = type(exc).__name__ or "OpenAIError"

                            if (
                                dc is None
                                or not canonical
                                or reissue_idx >= DEFAULT_MAX_DIRECTIVE_REISSUES
                                or not isinstance(exc, Exception)
                                or not is_recoverable_protocol_failure(http_status, error_class)
                            ):
                                raise

                            directive = await dc.request_directive_async(
                                {
                                    "kind": "protocol_recovery",
                                    "correlation_id": corr_id,
                                    "operation_class": OP_CLASS_READ_ONLY,
                                    "error_class": error_class,
                                    "http_status": http_status,
                                    "retry_after": retry_after,
                                    "model": requested_model,
                                    "provider": "sdk:openai",
                                    "transport": "sdk",
                                    "attempt": reissue_idx + 1,
                                    "operation_context": {
                                        "step_id": step_id,
                                        "parent_correlation_id": parent_corr_id,
                                        "node_name": get_current_node_name(),
                                        "graph_run_id": get_current_graph_run_id(),
                                        "endpoint": "chat.completions.create",
                                        "base_url": client_base_url,
                                    },
                                }
                            )
                            if directive is None or directive.is_fallback:
                                raise

                            if directive.action == "RETRY":
                                delay_sec = clamp_retry_delay_sec(directive.parameters)
                                if delay_sec > 0.0:
                                    await asyncio.sleep(delay_sec)
                                continue

                            if directive.action == "FALLBACK_MODEL":
                                new_model, refusal = validate_same_provider_fallback(
                                    parameters=directive.parameters,
                                    current_provider="sdk:openai",
                                    current_base_url=client_base_url,
                                    current_model=requested_model,
                                )
                                if new_model is None:
                                    log_telemetry_warning(
                                        f"Refused FALLBACK_MODEL directive in OpenAI async hook: {refusal}"
                                    )
                                    raise
                                active_kwargs = {**active_kwargs, "model": new_model}
                                requested_model = new_model
                                resolved_model = new_model
                                sdk_args, _, idem_present = _build_sdk_arguments(active_kwargs)
                                continue

                            if directive.action == "STEER":
                                steer_msg, steer_err = extract_steer_message(directive.parameters)
                                cur_msgs = active_kwargs.get("messages")
                                if steer_msg is None or not isinstance(cur_msgs, (list, tuple)):
                                    log_telemetry_warning(
                                        f"Refused STEER directive in OpenAI async hook: {steer_err or 'messages list missing'}"
                                    )
                                    raise
                                active_kwargs = {
                                    **active_kwargs,
                                    "messages": [*list(cur_msgs), steer_msg],
                                }
                                sdk_args, _, idem_present = _build_sdk_arguments(active_kwargs)
                                continue

                            raise
                finally:
                    try:
                        duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                        _emit_openai_telemetry(
                            worker_ref,
                            protocol_version=proto_ver,
                            sdk_arguments=sdk_args,
                            model=resolved_model,
                            output_sample=output_sample,
                            token_usage=token_usage,
                            status=status,
                            http_status=http_status,
                            error_class=error_class,
                            retry_after=retry_after,
                            idempotency_present=idem_present,
                            canonical_owner=canonical,
                            duration_ms=duration_ms,
                            step_id=step_id,
                            correlation_id=corr_id,
                            parent_corr_id=parent_corr_id,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to finalize OpenAI async telemetry", exc)

            setattr(patched_sync_create, "_agent_guardian_patched", True)
            setattr(patched_async_create, "_agent_guardian_patched", True)

            Completions.create = patched_sync_create  # type: ignore[method-assign]
            AsyncCompletions.create = patched_async_create  # type: ignore[method-assign]
            _ORIGINAL_SYNC_CREATE = orig_sync_create
            _ORIGINAL_ASYNC_CREATE = orig_async_create
            _PATCHED_SYNC_CLS = Completions
            _PATCHED_ASYNC_CLS = AsyncCompletions
            _IS_PATCHED = True
            return HookStatus(
                hook_name=OPENAI_HOOK_NAME,
                library="openai",
                detected_version=resolved_ver,
                state=HOOK_STATE_ACTIVE,
                reason=None,
            )
    except Exception as exc:
        log_telemetry_warning("OpenAI SDK hook installation failed", exc)
        return HookStatus(
            hook_name=OPENAI_HOOK_NAME,
            library="openai",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )


def install_openai_hook(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> HookStatus:
    """Idempotently arm or patch sync and async OpenAI chat.completions.create (REQ-1.3, REQ-2.1..REQ-2.6)."""
    global _ARMED, _ACTIVE_WORKER, _MAX_OUTPUT_SAMPLE_LEN, _DETECTED_VERSION

    raw_bound = (
        max_output_chars
        if max_output_chars is not None
        else os.environ.get("GUARDIAN_MAX_OUTPUT_CHARS")
    )
    resolved_bound = parse_max_output_chars(raw_bound, default=DEFAULT_MAX_OUTPUT_CHARS)

    avail = check_module_available("openai")
    if not avail.installed:
        log_telemetry_warning("openai is not available; skipping OpenAI SDK hook", avail.missing_error)
        return HookStatus(
            hook_name=OPENAI_HOOK_NAME,
            library="openai",
            detected_version=None,
            state=HOOK_STATE_SKIPPED,
            reason="openai not installed",
        )
    if avail.error is not None:
        log_telemetry_warning("openai import failed; marking OpenAI SDK hook FAILED", avail.error)
        return HookStatus(
            hook_name=OPENAI_HOOK_NAME,
            library="openai",
            detected_version=detect_package_version("openai"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(avail.error).__name__}: {avail.error}",
        )

    loaded_openai = sys.modules.get("openai")
    detected_ver = detect_package_version("openai", loaded_openai)
    if not is_supported_openai_version(detected_ver):
        reason = (
            f"openai version {detected_ver or 'unknown'} outside supported range "
            f"{SUPPORTED_OPENAI_RANGE}; falling back to HTTP transport hook"
        )
        log_telemetry_warning(reason)
        return HookStatus(
            hook_name=OPENAI_HOOK_NAME,
            library="openai",
            detected_version=detected_ver,
            state=HOOK_STATE_UNSUPPORTED,
            reason=reason,
        )

    is_pkg = bool(
        (avail.spec is not None and getattr(avail.spec, "submodule_search_locations", None))
        or (loaded_openai is not None and hasattr(loaded_openai, "__path__"))
    )
    watch_target = "openai.resources.chat.completions" if is_pkg else "openai"

    with _PATCH_LOCK:
        _ACTIVE_WORKER = worker
        _MAX_OUTPUT_SAMPLE_LEN = resolved_bound
        _ARMED = True
        _DETECTED_VERSION = detected_ver
        already_loaded = sys.modules.get(watch_target) is not None
        need_register = already_loaded or (watch_target not in _WATCH_REGISTERED)
        if not already_loaded and need_register:
            _WATCH_REGISTERED.add(watch_target)

    if not need_register:
        return HookStatus(
            hook_name=OPENAI_HOOK_NAME,
            library="openai",
            detected_version=detected_ver,
            state=HOOK_STATE_ACTIVE,
            reason=ARMED_HOOK_REASON,
        )

    sync_result: list[HookStatus] = []
    in_install_call = True
    install_thread = threading.current_thread()

    def _on_openai_imported() -> None:
        with _PATCH_LOCK:
            _WATCH_REGISTERED.discard(watch_target)
            if not _ARMED:
                return
            target_worker = _ACTIVE_WORKER
            ver = _DETECTED_VERSION

        status = _apply_openai_patch(ver)
        if in_install_call and threading.current_thread() is install_thread:
            sync_result.append(status)
        elif status.state == HOOK_STATE_FAILED:
            report_late_hook_failure(target_worker, status)

    when_imported(watch_target, _on_openai_imported)
    in_install_call = False

    if sync_result:
        return sync_result[0]

    return HookStatus(
        hook_name=OPENAI_HOOK_NAME,
        library="openai",
        detected_version=detected_ver,
        state=HOOK_STATE_ACTIVE,
        reason=ARMED_HOOK_REASON,
    )


def install_openai_hook_bool(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> bool:
    """Backward-compatible boolean wrapper around install_openai_hook."""
    return bool(install_openai_hook(worker, max_output_chars=max_output_chars))


def uninstall_openai_hook() -> None:
    """Restore original OpenAI Completions.create and AsyncCompletions.create methods."""
    global _IS_PATCHED, _ARMED, _ORIGINAL_SYNC_CREATE, _ORIGINAL_ASYNC_CREATE
    global _PATCHED_SYNC_CLS, _PATCHED_ASYNC_CLS, _ACTIVE_WORKER, _MAX_OUTPUT_SAMPLE_LEN, _DETECTED_VERSION

    with _PATCH_LOCK:
        if _IS_PATCHED:
            try:
                if _PATCHED_SYNC_CLS is not None and _ORIGINAL_SYNC_CREATE is not None:
                    _PATCHED_SYNC_CLS.create = _ORIGINAL_SYNC_CREATE
                if _PATCHED_ASYNC_CLS is not None and _ORIGINAL_ASYNC_CREATE is not None:
                    _PATCHED_ASYNC_CLS.create = _ORIGINAL_ASYNC_CREATE
            except Exception:
                pass
        _IS_PATCHED = False
        _ARMED = False
        _ORIGINAL_SYNC_CREATE = None
        _ORIGINAL_ASYNC_CREATE = None
        _PATCHED_SYNC_CLS = None
        _PATCHED_ASYNC_CLS = None
        _ACTIVE_WORKER = None
        _DETECTED_VERSION = None
        _MAX_OUTPUT_SAMPLE_LEN = DEFAULT_MAX_OUTPUT_CHARS
