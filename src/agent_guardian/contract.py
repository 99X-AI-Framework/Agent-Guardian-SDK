"""Agent Guardian Contract Validator.

Enforces data contract rules for incoming worker messages using
pure Python standard library only.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List


REQUIRED_ENVELOPE_FIELDS = [
    "protocol_version",
    "message_id",
    "run_id",
    "step_id",
    "correlation_id",
    "parent_correlation_id",
    "seq",
    "event_type",
    "timestamp",
    "payload",
]

ALLOWED_EVENT_TYPES = {
    "RUN_START",
    "RUN_END",
    "HEARTBEAT",
    "LLM_CALL",
    "TOOL_EXECUTION",
}

ALLOWED_STATUSES = {"SUCCESS", "ERROR"}


def _is_int(v: Any) -> bool:
    """Return True if v is an integer and not a boolean."""
    return isinstance(v, int) and not isinstance(v, bool)


def _is_iso8601_utc(v: Any) -> bool:
    """Parse ISO 8601 timestamp and verify timezone offset is zero (ends in Z or +00:00)."""
    if not isinstance(v, str):
        return False
    if not (v.endswith("Z") or v.endswith("+00:00")):
        return False
    try:
        clean = v[:-1] + "+00:00" if v.endswith("Z") else v
        dt = datetime.fromisoformat(clean)
        return dt.tzinfo is not None and dt.utcoffset() == timezone.utc.utcoffset(None)
    except Exception:
        return False


def validate_worker_message(d: Any) -> List[str]:
    """Validate incoming worker message against contract.

    Returns a list of human-readable error strings.
    Returns an empty list [] if the message is valid.
    """
    errors: List[str] = []

    if not isinstance(d, dict):
        return ["Message must be a dictionary"]

    # 1. Envelope fields presence
    for field in REQUIRED_ENVELOPE_FIELDS:
        if field not in d:
            errors.append(f"Missing required envelope field: '{field}'")

    if errors:
        return errors

    # 2. Envelope field types and constraints
    if not isinstance(d["protocol_version"], str) or d["protocol_version"] != "1.0":
        errors.append("protocol_version must be string '1.0'")

    if not isinstance(d["message_id"], str) or not d["message_id"]:
        errors.append("message_id must be a non-empty string")

    if not isinstance(d["run_id"], str) or not d["run_id"]:
        errors.append("run_id must be a non-empty string")

    if not isinstance(d["step_id"], str) or not d["step_id"]:
        errors.append("step_id must be a non-empty string")

    if not isinstance(d["correlation_id"], str) or not d["correlation_id"]:
        errors.append("correlation_id must be a non-empty string")

    if d["parent_correlation_id"] is not None and not isinstance(d["parent_correlation_id"], str):
        errors.append("parent_correlation_id must be string or None")

    if not _is_int(d["seq"]) or d["seq"] < 1:
        errors.append("seq must be an integer >= 1")

    if not _is_iso8601_utc(d["timestamp"]):
        errors.append("timestamp must be a valid ISO 8601 UTC timestamp ending in 'Z' or '+00:00'")

    event_type = d["event_type"]
    if event_type not in ALLOWED_EVENT_TYPES:
        errors.append(f"Unknown event_type '{event_type}'. Must be one of {sorted(ALLOWED_EVENT_TYPES)}")

    payload = d["payload"]
    if not isinstance(payload, dict):
        errors.append("payload must be a dictionary")
        return errors

    # If event_type is unknown, skip payload specific validation
    if event_type not in ALLOWED_EVENT_TYPES:
        return errors

    # 3. Payload validation per event_type
    if event_type == "RUN_START":
        if len(payload) != 0:
            errors.append("RUN_START payload must be empty")

    elif event_type == "RUN_END":
        if "exit_status" in payload:
            if not _is_int(payload["exit_status"]):
                errors.append("RUN_END payload exit_status must be an integer")
        for key in payload:
            if key != "exit_status":
                errors.append(f"Unexpected key '{key}' in RUN_END payload")

    elif event_type == "HEARTBEAT":
        if "dropped_count" not in payload or not _is_int(payload["dropped_count"]) or payload["dropped_count"] < 0:
            errors.append("HEARTBEAT payload must contain non-negative integer 'dropped_count'")
        if "queue_depth" not in payload or not _is_int(payload["queue_depth"]) or payload["queue_depth"] < 0:
            errors.append("HEARTBEAT payload must contain non-negative integer 'queue_depth'")

    elif event_type in ("TOOL_EXECUTION", "LLM_CALL"):
        # Common call fields
        if not isinstance(payload.get("provider"), str) or not payload["provider"]:
            errors.append("payload 'provider' must be a non-empty string")

        if payload.get("status") not in ALLOWED_STATUSES:
            errors.append(f"payload 'status' must be one of {sorted(ALLOWED_STATUSES)}")

        if not _is_int(payload.get("duration_ms")) or payload["duration_ms"] < 0:
            errors.append("payload 'duration_ms' must be a non-negative integer")

        if not isinstance(payload.get("is_transport_detail"), bool):
            errors.append("payload 'is_transport_detail' must be a boolean")

        if "arguments" not in payload or not isinstance(payload["arguments"], dict):
            errors.append("payload 'arguments' must be a dictionary")

        if not isinstance(payload.get("output_sample"), str):
            errors.append("payload 'output_sample' must be a string")

        # Specific constraints for tool vs llm
        if event_type == "TOOL_EXECUTION":
            if not isinstance(payload.get("tool_name"), str) or not payload["tool_name"]:
                errors.append("TOOL_EXECUTION payload 'tool_name' must be a non-empty string")
        elif event_type == "LLM_CALL":
            if payload.get("tool_name") is not None:
                errors.append("LLM_CALL payload 'tool_name' must be None (null)")

    return errors
