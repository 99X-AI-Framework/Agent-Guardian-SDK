"""Normalize valid worker messages into contract-compliant stored events."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any


SECRET_KEY = re.compile(r"(api[_-]?key|token|secret|password)", re.IGNORECASE)
SECRET_VALUE = re.compile(r"(?i)(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]{8,}|(?:api[_-]?key|token|secret|password)\s*[:=]\s*[^\s,}\]]+)")


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: "[REDACTED]" if SECRET_KEY.search(key) else _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return SECRET_VALUE.sub("[REDACTED]", value) if isinstance(value, str) else value


def normalize(raw: dict[str, Any]) -> dict[str, Any]:
    """Create a redacted stored event from a contract-validated worker message."""
    payload = raw["payload"]
    arguments = _redact(payload["arguments"])
    if raw["event_type"] == "LLM_CALL":
        preview = f"{arguments['method']} {arguments['host']} {arguments['path']}"
        arguments_hash = output_hash = None
    else:
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        preview = canonical[:200]
        arguments_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        output_hash = hashlib.sha256(_redact(payload["output_sample"]).encode("utf-8")).hexdigest()
    envelope = ("protocol_version", "message_id", "run_id", "step_id", "correlation_id", "parent_correlation_id", "seq", "event_type", "timestamp")
    return {**{key: raw[key] for key in envelope}, "tool_name": payload["tool_name"], "provider": payload["provider"], "arguments_preview": preview[:200], "arguments_hash": arguments_hash, "output_hash": output_hash, "status": payload["status"], "duration_ms": payload["duration_ms"], "is_transport_detail": payload["is_transport_detail"], "detection_flags": []}
