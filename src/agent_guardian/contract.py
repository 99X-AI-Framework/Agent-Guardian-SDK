"""Stdlib validation for the frozen Agent Guardian worker-message contract."""

from datetime import datetime, timedelta
from typing import Any
from uuid import UUID


REQUIRED_ENVELOPE_FIELDS = (
    "protocol_version", "message_id", "run_id", "step_id", "correlation_id",
    "parent_correlation_id", "seq", "event_type", "timestamp", "payload",
)
EVENT_TYPES = {"RUN_START", "RUN_END", "HEARTBEAT", "LLM_CALL", "TOOL_EXECUTION"}
STATUSES = {"SUCCESS", "ERROR"}
LLM_PROVIDERS = {"openrouter", "openai", "local", "httpx"}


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


def validate_worker_message(d: dict) -> list[str]:
    """Validate a decoded worker message, returning all contract violations."""
    if not isinstance(d, dict):
        return ["Message must be a dictionary"]

    errors: list[str] = []
    for field in REQUIRED_ENVELOPE_FIELDS:
        if field not in d:
            errors.append(f"Missing required envelope field: '{field}'")
    if errors:
        return errors

    if d["protocol_version"] != "1.0":
        errors.append("protocol_version must be string '1.0'")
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

    event_type = d["event_type"]
    if event_type not in EVENT_TYPES:
        errors.append(f"Unknown event_type '{event_type}'")
    payload = d["payload"]
    if not isinstance(payload, dict):
        return errors + ["payload must be a dictionary"]
    if event_type not in EVENT_TYPES:
        return errors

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
        for field in ("dropped_count", "queue_depth"):
            if not _is_int(payload.get(field)) or payload.get(field) < 0:
                errors.append(f"HEARTBEAT payload must contain non-negative integer '{field}'")
    else:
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
                for field in ("method", "host", "path"):
                    if not isinstance(arguments.get(field), str):
                        errors.append(f"LLM_CALL arguments '{field}' must be a string")
    return errors
