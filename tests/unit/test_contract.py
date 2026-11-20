"""Contract validation tests: exactly 27 collected pytest cases."""

import json
from pathlib import Path

import pytest

from agent_guardian.contract import validate_worker_message


EXAMPLES = Path(__file__).resolve().parents[2] / "contract" / "examples"


def valid_message() -> dict:
    return {
        "protocol_version": "1.0", "message_id": "11111111-1111-4111-8111-111111111111", "run_id": "run-1",
        "step_id": "step-1", "correlation_id": "22222222-2222-4222-8222-222222222222",
        "parent_correlation_id": None, "seq": 1, "event_type": "RUN_START",
        "timestamp": "2026-11-18T10:30:00Z", "payload": {},
    }


@pytest.mark.parametrize("name", ["run_start.json", "run_end.json", "heartbeat.json", "tool_execution.json", "llm_call.json"])
def test_examples_are_valid(name):
    assert validate_worker_message(json.loads((EXAMPLES / name).read_text(encoding="utf-8"))) == []


def test_invalid_event_type():
    msg = valid_message(); msg["event_type"] = "OTHER"
    assert any("Unknown event_type" in error for error in validate_worker_message(msg))


@pytest.mark.parametrize("field,value", [
    ("protocol_version", 1), ("message_id", 1), ("run_id", 1), ("step_id", True),
    ("correlation_id", []), ("parent_correlation_id", 1), ("seq", "1"), ("timestamp", 1),
])
def test_wrong_envelope_types(field, value):
    msg = valid_message(); msg[field] = value
    assert validate_worker_message(msg)


def test_missing_required_field():
    msg = valid_message(); del msg["payload"]
    assert "Missing required envelope field: 'payload'" in validate_worker_message(msg)


@pytest.mark.parametrize("payload", [{}, {"dropped_count": 0, "queue_depth": "1"}, {"dropped_count": True, "queue_depth": 0}])
def test_broken_heartbeats(payload):
    msg = valid_message(); msg.update(event_type="HEARTBEAT", payload=payload)
    assert validate_worker_message(msg)


def test_tool_requires_arguments():
    msg = valid_message(); msg.update(event_type="TOOL_EXECUTION", payload={"tool_name": "search", "provider": "custom", "output_sample": "", "status": "SUCCESS", "duration_ms": 1, "is_transport_detail": False})
    assert any("arguments" in error for error in validate_worker_message(msg))


def test_invalid_status():
    msg = valid_message(); msg.update(event_type="TOOL_EXECUTION", payload={"tool_name": "search", "provider": "custom", "arguments": {}, "output_sample": "", "status": "PENDING", "duration_ms": 1, "is_transport_detail": False})
    assert any("status" in error for error in validate_worker_message(msg))


def test_llm_tool_name_and_transport_arguments():
    base = {"tool_name": None, "provider": "openai", "arguments": {"method": "GET", "host": "example.test", "path": "/"}, "output_sample": "", "status": "SUCCESS", "duration_ms": 1, "is_transport_detail": False}
    msg = valid_message(); msg.update(event_type="LLM_CALL", payload={**base, "tool_name": "not-null"})
    assert any("tool_name" in error for error in validate_worker_message(msg))
    for missing in ("method", "host", "path"):
        payload = {**base, "arguments": {**base["arguments"]}}
        del payload["arguments"][missing]
        msg["payload"] = payload
        assert any(missing in error for error in validate_worker_message(msg))


@pytest.mark.parametrize("timestamp", ["2026-11-18", "not-a-date", "2026-11-18T10:30:00+05:30"])
def test_non_utc_timestamps(timestamp):
    msg = valid_message(); msg["timestamp"] = timestamp
    assert any("timestamp" in error for error in validate_worker_message(msg))


def test_seq_must_be_positive():
    msg = valid_message(); msg["seq"] = 0
    assert any("seq" in error for error in validate_worker_message(msg))


def test_run_start_must_be_empty():
    msg = valid_message(); msg["payload"] = {"extra": True}
    assert any("RUN_START" in error for error in validate_worker_message(msg))


def test_run_end_exit_status_must_be_integer():
    msg = valid_message(); msg.update(event_type="RUN_END", payload={"exit_status": "0"})
    assert any("exit_status" in error for error in validate_worker_message(msg))
