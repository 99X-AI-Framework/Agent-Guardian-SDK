"""Stdlib validation for Agent Guardian worker-message contracts (v1.0 frozen and v1.1 additive)."""

from datetime import datetime, timedelta
import re
from typing import Any
from uuid import UUID


SUPPORTED_PROTOCOL_VERSIONS = ("1.0", "1.1")
DEFAULT_PROTOCOL_VERSION = "1.0"

REQUIRED_ENVELOPE_FIELDS = (
    "protocol_version", "message_id", "run_id", "step_id", "correlation_id",
    "parent_correlation_id", "seq", "event_type", "timestamp", "payload",
)
EVENT_TYPES = {"RUN_START", "RUN_END", "HEARTBEAT", "LLM_CALL", "TOOL_EXECUTION"}
EVENT_TYPES_V1_1 = EVENT_TYPES | {"BOOTSTRAP_STATUS", "TOOL_START", "NODE_TRANSITION"}
# TODO(M3/M4): Stage 9 defines bidirectional directive payload schemas for these reserved names (REQ-5.4..REQ-5.10).
RESERVED_DIRECTIVE_EVENT_TYPES = {"DIRECTIVE_REQUEST", "DIRECTIVE"}

STATUSES = {"SUCCESS", "ERROR"}
NODE_STATUSES_V1_1 = {"SUCCESS", "ERROR", "IN_PROGRESS"}
NODE_PHASES_V1_1 = {"enter", "exit", "graph_end"}
HOOK_STATES_V1_1 = {"ACTIVE", "SKIPPED_NOT_INSTALLED", "UNSUPPORTED_VERSION", "FAILED"}
COVERAGE_LABELS_V1_1 = {"FULL", "REDUCED", "UNAVAILABLE"}

LLM_PROVIDERS = {"openrouter", "openai", "local", "httpx"}
LLM_PROVIDERS_V1_1_STATIC = LLM_PROVIDERS | {"requests"}
LLM_SDK_PROVIDER_RE = re.compile(r"^sdk:[A-Za-z0-9_.-]+$")
LLM_TRANSPORTS_V1_1 = {"httpx", "requests", "sdk"}
MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1 = 4096

_V1_0_HEARTBEAT_KEYS = {"dropped_count", "queue_depth"}
_V1_0_CALL_PAYLOAD_KEYS = {
    "tool_name",
    "provider",
    "arguments",
    "output_sample",
    "status",
    "duration_ms",
    "is_transport_detail",
}
_V1_0_LLM_ARG_KEYS = {"method", "host", "path"}

_V1_1_RUN_END_KEYS = {"exit_status", "unsupported_transports"}
_V1_1_HEARTBEAT_KEYS = {"dropped_count", "queue_depth", "inflight_requests", "oldest_inflight_ms"}
_V1_1_BOOTSTRAP_KEYS = {
    "supervision_level",
    "hooks",
    "coverage",
    "checkpointer_detected",
    "unsupported_transports",
}
_V1_1_HOOK_ITEM_KEYS = {"hook_name", "library", "detected_version", "state", "reason"}
_V1_1_TOOL_START_KEYS = {
    "operation_id",
    "tool_name",
    "provider",
    "arguments",
    "started_at",
    "idempotency_key",
    "is_transport_detail",
}
_V1_1_TOOL_EXEC_KEYS = _V1_0_CALL_PAYLOAD_KEYS | {"operation_id", "idempotency_key"}
_V1_1_NODE_TRANSITION_KEYS = {
    "graph_run_id",
    "node_name",
    "phase",
    "state_hash",
    "duration_ms",
    "status",
    "thread_id",
    "checkpoint_id",
}
_V1_1_LLM_CALL_KEYS = _V1_0_CALL_PAYLOAD_KEYS | {
    "transport",
    "http_status",
    "error_class",
    "retry_after",
    "idempotency_key_present",
    "model",
    "canonical_owner",
    "token_usage",
}


def _is_int(v: Any) -> bool:
    """Return whether *v* is an integer but not a boolean."""
    return isinstance(v, int) and not isinstance(v, bool)


def _is_uuid4(v: Any) -> bool:
    if not isinstance(v, str):
        return False
    try:
        return UUID(v).version == 4
    except ValueError:
        return False


def _is_iso8601_utc(v: Any) -> bool:
    """Return whether *v* is an ISO 8601 timestamp with a zero UTC offset."""
    if not isinstance(v, str) or not (v.endswith("Z") or v.endswith("+00:00")):
        return False
    try:
        parsed = datetime.fromisoformat(v[:-1] + "+00:00" if v.endswith("Z") else v)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)


def _is_non_empty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v)


def _is_valid_llm_provider_v1_1(v: Any) -> bool:
    if not isinstance(v, str) or not v:
        return False
    return v in LLM_PROVIDERS_V1_1_STATIC or bool(LLM_SDK_PROVIDER_RE.fullmatch(v))


def _validate_string_list(value: Any, label: str, errors: list[str]) -> None:
    if not isinstance(value, list) or any(not _is_non_empty_str(item) for item in value):
        errors.append(f"{label} must be a list of non-empty strings")


def _validate_common_envelope(d: dict[str, Any], errors: list[str]) -> None:
    unexpected_env = set(d) - set(REQUIRED_ENVELOPE_FIELDS)
    if unexpected_env:
        errors.append(f"Unexpected envelope fields: {sorted(unexpected_env)}")
    for field in ("run_id", "step_id", "timestamp"):
        if not isinstance(d[field], str) or not d[field]:
            errors.append(f"{field} must be a non-empty string")
    for field in ("message_id", "correlation_id"):
        if not _is_uuid4(d[field]):
            errors.append(f"{field} must be a UUID v4 string")
    if d["parent_correlation_id"] is not None and not isinstance(d["parent_correlation_id"], str):
        errors.append("parent_correlation_id must be string or None")
    if not _is_int(d["seq"]) or d["seq"] < 1:
        errors.append("seq must be an integer >= 1")
    if not _is_iso8601_utc(d["timestamp"]):
        errors.append("timestamp must be a valid ISO 8601 UTC timestamp ending in 'Z' or '+00:00'")


def _validate_v1_0_payload(event_type: Any, payload: dict[str, Any], errors: list[str]) -> None:
    """Validate frozen protocol_version '1.0' rules without permitting any v1.1-only fields."""
    if event_type == "RUN_START":
        if payload:
            errors.append("RUN_START payload must be empty")
    elif event_type == "RUN_END":
        unexpected = set(payload) - {"exit_status"}
        if unexpected:
            errors.append("RUN_END payload may only contain exit_status")
        if "exit_status" in payload and not _is_int(payload["exit_status"]):
            errors.append("RUN_END payload exit_status must be an integer")
    elif event_type == "HEARTBEAT":
        unexpected = set(payload) - _V1_0_HEARTBEAT_KEYS
        if unexpected:
            errors.append(f"HEARTBEAT v1.0 payload has unexpected fields: {sorted(unexpected)}")
        for field in ("dropped_count", "queue_depth"):
            if not _is_int(payload.get(field)) or payload.get(field) < 0:
                errors.append(f"HEARTBEAT payload must contain non-negative integer '{field}'")
    else:
        unexpected = set(payload) - _V1_0_CALL_PAYLOAD_KEYS
        if unexpected:
            errors.append(f"{event_type} v1.0 payload has unexpected fields: {sorted(unexpected)}")
        if not isinstance(payload.get("provider"), str) or not payload["provider"]:
            errors.append("payload 'provider' must be a non-empty string")
        if payload.get("status") not in STATUSES:
            errors.append("payload 'status' must be SUCCESS or ERROR")
        if not _is_int(payload.get("duration_ms")) or payload["duration_ms"] < 0:
            errors.append("payload 'duration_ms' must be a non-negative integer")
        if not isinstance(payload.get("is_transport_detail"), bool):
            errors.append("payload 'is_transport_detail' must be a boolean")
        if not isinstance(payload.get("arguments"), dict):
            errors.append("payload 'arguments' must be a dictionary")
        if not isinstance(payload.get("output_sample"), str):
            errors.append("payload 'output_sample' must be a string")

        if event_type == "TOOL_EXECUTION":
            if not isinstance(payload.get("tool_name"), str) or not payload["tool_name"]:
                errors.append("TOOL_EXECUTION payload 'tool_name' must be a non-empty string")
        else:
            if payload.get("tool_name") is not None:
                errors.append("LLM_CALL payload 'tool_name' must be None (null)")
            if payload.get("provider") not in LLM_PROVIDERS:
                errors.append("LLM_CALL payload 'provider' must be openrouter, openai, local, or httpx")
            if payload.get("output_sample") != "":
                errors.append("LLM_CALL payload 'output_sample' must be an empty string")
            arguments = payload.get("arguments")
            if isinstance(arguments, dict):
                unexpected_args = set(arguments) - _V1_0_LLM_ARG_KEYS
                if unexpected_args:
                    errors.append(f"LLM_CALL v1.0 arguments has unexpected fields: {sorted(unexpected_args)}")
                for field in ("method", "host", "path"):
                    if not isinstance(arguments.get(field), str):
                        errors.append(f"LLM_CALL arguments '{field}' must be a string")


def _validate_v1_1_bootstrap_status(payload: dict[str, Any], errors: list[str]) -> None:
    unexpected = set(payload) - _V1_1_BOOTSTRAP_KEYS
    if unexpected:
        errors.append(f"BOOTSTRAP_STATUS payload has unexpected fields: {sorted(unexpected)}")
    level = payload.get("supervision_level")
    if not _is_int(level) or level not in {0, 1, 2, 3}:
        errors.append("BOOTSTRAP_STATUS 'supervision_level' must be an integer in {0, 1, 2, 3}")

    hooks = payload.get("hooks")
    if not isinstance(hooks, list):
        errors.append("BOOTSTRAP_STATUS 'hooks' must be a list")
    else:
        for idx, item in enumerate(hooks):
            if not isinstance(item, dict):
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] must be a dictionary")
                continue
            missing_hook = _V1_1_HOOK_ITEM_KEYS - set(item)
            if missing_hook:
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] missing fields: {sorted(missing_hook)}")
            extra_hook = set(item) - _V1_1_HOOK_ITEM_KEYS
            if extra_hook:
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] unexpected fields: {sorted(extra_hook)}")
            if not _is_non_empty_str(item.get("hook_name")):
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] 'hook_name' must be a non-empty string")
            if not _is_non_empty_str(item.get("library")):
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] 'library' must be a non-empty string")
            if item.get("detected_version") is not None and not _is_non_empty_str(item.get("detected_version")):
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] 'detected_version' must be non-empty string or null")
            if item.get("state") not in HOOK_STATES_V1_1:
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] 'state' must be one of {sorted(HOOK_STATES_V1_1)}")
            if item.get("reason") is not None and not isinstance(item.get("reason"), str):
                errors.append(f"BOOTSTRAP_STATUS hooks[{idx}] 'reason' must be string or null")

    if "coverage" in payload and payload["coverage"] is not None and payload["coverage"] not in COVERAGE_LABELS_V1_1:
        errors.append("BOOTSTRAP_STATUS 'coverage' must be FULL, REDUCED, UNAVAILABLE, or null")
    if "checkpointer_detected" in payload and not isinstance(payload["checkpointer_detected"], bool):
        errors.append("BOOTSTRAP_STATUS 'checkpointer_detected' must be a boolean")
    if "unsupported_transports" in payload:
        _validate_string_list(payload["unsupported_transports"], "BOOTSTRAP_STATUS 'unsupported_transports'", errors)


def _validate_v1_1_tool_start(payload: dict[str, Any], errors: list[str]) -> None:
    unexpected = set(payload) - _V1_1_TOOL_START_KEYS
    if unexpected:
        errors.append(f"TOOL_START payload has unexpected fields: {sorted(unexpected)}")
    for field in ("operation_id", "tool_name", "provider"):
        if not _is_non_empty_str(payload.get(field)):
            errors.append(f"TOOL_START payload '{field}' must be a non-empty string")
    if not isinstance(payload.get("arguments"), dict):
        errors.append("TOOL_START payload 'arguments' must be a dictionary")
    if "started_at" in payload and payload["started_at"] is not None and not _is_iso8601_utc(payload["started_at"]):
        errors.append("TOOL_START payload 'started_at' must be a valid ISO 8601 UTC timestamp or null")
    if "idempotency_key" in payload and payload["idempotency_key"] is not None and not _is_non_empty_str(payload["idempotency_key"]):
        errors.append("TOOL_START payload 'idempotency_key' must be a non-empty string or null")
    if "is_transport_detail" in payload and not isinstance(payload["is_transport_detail"], bool):
        errors.append("TOOL_START payload 'is_transport_detail' must be a boolean")


def _validate_v1_1_node_transition(payload: dict[str, Any], errors: list[str]) -> None:
    unexpected = set(payload) - _V1_1_NODE_TRANSITION_KEYS
    if unexpected:
        errors.append(f"NODE_TRANSITION payload has unexpected fields: {sorted(unexpected)}")
    for req in ("graph_run_id", "node_name", "phase", "state_hash", "duration_ms", "status"):
        if req not in payload:
            errors.append(f"NODE_TRANSITION payload missing required field '{req}'")
    if not _is_non_empty_str(payload.get("graph_run_id")):
        errors.append("NODE_TRANSITION payload 'graph_run_id' must be a non-empty string")

    phase = payload.get("phase")
    if phase not in NODE_PHASES_V1_1:
        errors.append("NODE_TRANSITION payload 'phase' must be 'enter', 'exit', or 'graph_end'")

    node_name = payload.get("node_name")
    if phase == "graph_end":
        if node_name is not None and not _is_non_empty_str(node_name):
            errors.append("NODE_TRANSITION payload 'node_name' must be non-empty string or null for graph_end")
    elif not _is_non_empty_str(node_name):
        errors.append("NODE_TRANSITION payload 'node_name' must be a non-empty string")

    if "state_hash" in payload and payload["state_hash"] is not None and not _is_non_empty_str(payload["state_hash"]):
        errors.append("NODE_TRANSITION payload 'state_hash' must be a non-empty string or null")
    if "duration_ms" in payload and payload["duration_ms"] is not None:
        if not _is_int(payload["duration_ms"]) or payload["duration_ms"] < 0:
            errors.append("NODE_TRANSITION payload 'duration_ms' must be a non-negative integer or null")

    status = payload.get("status")
    if phase in {"exit", "graph_end"}:
        if status not in STATUSES:
            errors.append("NODE_TRANSITION payload 'status' must be SUCCESS or ERROR on exit/graph_end")
    elif status is not None and status not in NODE_STATUSES_V1_1:
        errors.append("NODE_TRANSITION payload 'status' must be SUCCESS, ERROR, IN_PROGRESS, or null")

    for opt_str in ("thread_id", "checkpoint_id"):
        if opt_str in payload and payload[opt_str] is not None and not _is_non_empty_str(payload[opt_str]):
            errors.append(f"NODE_TRANSITION payload '{opt_str}' must be a non-empty string or null")


def _validate_v1_1_payload(event_type: str, payload: dict[str, Any], errors: list[str]) -> None:
    """Validate additive protocol_version '1.1' rules (REQ-5.2, REQ-5.5, REQ-10.5)."""
    if event_type == "RUN_START":
        if payload:
            errors.append("RUN_START payload must be empty")
    elif event_type == "RUN_END":
        unexpected = set(payload) - _V1_1_RUN_END_KEYS
        if unexpected:
            errors.append(f"RUN_END v1.1 payload has unexpected fields: {sorted(unexpected)}")
        if "exit_status" in payload and not _is_int(payload["exit_status"]):
            errors.append("RUN_END payload exit_status must be an integer")
        if "unsupported_transports" in payload:
            _validate_string_list(payload["unsupported_transports"], "RUN_END 'unsupported_transports'", errors)
    elif event_type == "HEARTBEAT":
        unexpected = set(payload) - _V1_1_HEARTBEAT_KEYS
        if unexpected:
            errors.append(f"HEARTBEAT v1.1 payload has unexpected fields: {sorted(unexpected)}")
        for field in ("dropped_count", "queue_depth"):
            if not _is_int(payload.get(field)) or payload.get(field) < 0:
                errors.append(f"HEARTBEAT payload must contain non-negative integer '{field}'")
        if "inflight_requests" in payload:
            if not _is_int(payload["inflight_requests"]) or payload["inflight_requests"] < 0:
                errors.append("HEARTBEAT 'inflight_requests' must be a non-negative integer")
        if "oldest_inflight_ms" in payload and payload["oldest_inflight_ms"] is not None:
            if not _is_int(payload["oldest_inflight_ms"]) or payload["oldest_inflight_ms"] < 0:
                errors.append("HEARTBEAT 'oldest_inflight_ms' must be a non-negative integer or null")
    elif event_type == "BOOTSTRAP_STATUS":
        _validate_v1_1_bootstrap_status(payload, errors)
    elif event_type == "TOOL_START":
        _validate_v1_1_tool_start(payload, errors)
    elif event_type == "NODE_TRANSITION":
        _validate_v1_1_node_transition(payload, errors)
    elif event_type == "TOOL_EXECUTION":
        unexpected = set(payload) - _V1_1_TOOL_EXEC_KEYS
        if unexpected:
            errors.append(f"TOOL_EXECUTION v1.1 payload has unexpected fields: {sorted(unexpected)}")
        if not _is_non_empty_str(payload.get("tool_name")):
            errors.append("TOOL_EXECUTION payload 'tool_name' must be a non-empty string")
        if not _is_non_empty_str(payload.get("provider")):
            errors.append("payload 'provider' must be a non-empty string")
        if payload.get("status") not in STATUSES:
            errors.append("payload 'status' must be SUCCESS or ERROR")
        if not _is_int(payload.get("duration_ms")) or payload["duration_ms"] < 0:
            errors.append("payload 'duration_ms' must be a non-negative integer")
        if not isinstance(payload.get("is_transport_detail"), bool):
            errors.append("payload 'is_transport_detail' must be a boolean")
        if not isinstance(payload.get("arguments"), dict):
            errors.append("payload 'arguments' must be a dictionary")
        if not isinstance(payload.get("output_sample"), str):
            errors.append("payload 'output_sample' must be a string")
        for opt_field in ("operation_id", "idempotency_key"):
            if opt_field in payload and payload[opt_field] is not None and not _is_non_empty_str(payload[opt_field]):
                errors.append(f"TOOL_EXECUTION payload '{opt_field}' must be a non-empty string or null")
    else:  # LLM_CALL
        unexpected = set(payload) - _V1_1_LLM_CALL_KEYS
        if unexpected:
            errors.append(f"LLM_CALL v1.1 payload has unexpected fields: {sorted(unexpected)}")
        if payload.get("tool_name") is not None:
            errors.append("LLM_CALL payload 'tool_name' must be None (null)")
        provider = payload.get("provider")
        if not _is_valid_llm_provider_v1_1(provider):
            errors.append(
                "LLM_CALL v1.1 payload 'provider' must be openrouter, openai, local, httpx, requests, or sdk:<name>"
            )
        if payload.get("status") not in STATUSES:
            errors.append("payload 'status' must be SUCCESS or ERROR")
        if not _is_int(payload.get("duration_ms")) or payload["duration_ms"] < 0:
            errors.append("payload 'duration_ms' must be a non-negative integer")
        if not isinstance(payload.get("is_transport_detail"), bool):
            errors.append("payload 'is_transport_detail' must be a boolean")
        output_sample = payload.get("output_sample")
        if not isinstance(output_sample, str):
            errors.append("payload 'output_sample' must be a string")
        elif len(output_sample) > MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1:
            errors.append(f"LLM_CALL v1.1 'output_sample' exceeds bound ({MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1} chars)")

        transport = payload.get("transport")
        if "transport" in payload and transport not in LLM_TRANSPORTS_V1_1:
            errors.append("LLM_CALL v1.1 'transport' must be 'httpx', 'requests', or 'sdk'")
        if "http_status" in payload and payload["http_status"] is not None:
            hs = payload["http_status"]
            if not _is_int(hs) or hs < 100 or hs > 599:
                errors.append("LLM_CALL v1.1 'http_status' must be an HTTP status integer (100..599) or null")
        if "error_class" in payload and payload["error_class"] is not None and not _is_non_empty_str(payload["error_class"]):
            errors.append("LLM_CALL v1.1 'error_class' must be a non-empty string or null")
        if "retry_after" in payload and payload["retry_after"] is not None and not isinstance(payload["retry_after"], str):
            errors.append("LLM_CALL v1.1 'retry_after' must be a string or null")
        if "idempotency_key_present" in payload and not isinstance(payload["idempotency_key_present"], bool):
            errors.append("LLM_CALL v1.1 'idempotency_key_present' must be a boolean")
        if "model" in payload and payload["model"] is not None and not _is_non_empty_str(payload["model"]):
            errors.append("LLM_CALL v1.1 'model' must be a non-empty string or null")
        if "canonical_owner" in payload and not isinstance(payload["canonical_owner"], bool):
            errors.append("LLM_CALL v1.1 'canonical_owner' must be a boolean")
        if "token_usage" in payload and payload["token_usage"] is not None and not isinstance(payload["token_usage"], dict):
            errors.append("LLM_CALL v1.1 'token_usage' must be a dictionary or null")

        arguments = payload.get("arguments")
        if not isinstance(arguments, dict):
            errors.append("payload 'arguments' must be a dictionary")
        else:
            is_sdk = transport == "sdk" or (isinstance(provider, str) and provider.startswith("sdk:"))
            if not is_sdk:
                for field in ("method", "host", "path"):
                    if not isinstance(arguments.get(field), str):
                        errors.append(f"LLM_CALL arguments '{field}' must be a string")
            else:
                for field in ("method", "host", "path"):
                    if field in arguments and not isinstance(arguments[field], str):
                        errors.append(f"LLM_CALL arguments '{field}' must be a string")


def validate_worker_message(d: dict) -> list[str]:
    """Validate a decoded worker message by dispatching on protocol_version ('1.0' or '1.1')."""
    if not isinstance(d, dict):
        return ["Message must be a dictionary"]

    errors: list[str] = []
    for field in REQUIRED_ENVELOPE_FIELDS:
        if field not in d:
            errors.append(f"Missing required envelope field: '{field}'")
    if errors:
        return errors

    version = d["protocol_version"]
    if version not in SUPPORTED_PROTOCOL_VERSIONS:
        errors.append("protocol_version must be '1.0' or '1.1'")
        return errors

    _validate_common_envelope(d, errors)

    event_type = d["event_type"]
    payload = d["payload"]
    if not isinstance(payload, dict):
        return errors + ["payload must be a dictionary"]

    if version == "1.0":
        if event_type not in EVENT_TYPES:
            errors.append(f"Unknown event_type '{event_type}'")
            return errors
        _validate_v1_0_payload(event_type, payload, errors)
        return errors

    # protocol_version == "1.1"
    if event_type in RESERVED_DIRECTIVE_EVENT_TYPES:
        errors.append(f"event_type '{event_type}' is reserved for Stage 9 directive schema (M3/M4)")
        return errors
    if event_type not in EVENT_TYPES_V1_1:
        errors.append(f"Unknown event_type '{event_type}'")
        return errors

    _validate_v1_1_payload(event_type, payload, errors)
    return errors
