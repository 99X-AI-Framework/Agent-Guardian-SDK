from __future__ import annotations

from typing import Any

from agent_guardian.supervisor.normaliser.hashing import (
    canonical_hash,
    make_arguments_preview,
)
from agent_guardian.supervisor.normaliser.redaction import redact


def normalize(raw: dict[str, Any]) -> dict[str, Any]:
    payload = raw["payload"]
    event_type = raw["event_type"]

    redacted_args = redact(payload.get("arguments", {}))
    redacted_output = redact(payload.get("output_sample", ""))

    arguments_preview = make_arguments_preview(redacted_args, event_type)

    if event_type == "LLM_CALL":
        arguments_hash = None
        output_hash = None
    else:
        arguments_hash = canonical_hash(redacted_args)
        output_hash = canonical_hash(redacted_output)

    is_transport = bool(payload.get("is_transport_detail", False))

    return {
        "protocol_version": raw["protocol_version"],
        "message_id": raw["message_id"],
        "run_id": raw["run_id"],
        "step_id": raw["step_id"],
        "correlation_id": raw["correlation_id"],
        "parent_correlation_id": raw.get("parent_correlation_id"),
        "seq": raw["seq"],
        "event_type": event_type,
        "timestamp": raw["timestamp"],
        "tool_name": payload.get("tool_name"),
        "provider": payload["provider"],
        "arguments_preview": arguments_preview,
        "arguments_hash": arguments_hash,
        "output_hash": output_hash,
        "status": payload["status"],
        "duration_ms": payload["duration_ms"],
        "is_transport_detail": is_transport,
        "detection_flags": [],
    }

