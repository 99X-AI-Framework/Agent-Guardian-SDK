"""Unit tests for agent_guardian.contract.

Validates all 5 worker event types, envelope constraints, payload structures,
and edge-case handling across exactly 27 test cases.
"""

import json
from pathlib import Path
import pytest

from agent_guardian.contract import validate_worker_message


EXAMPLES_DIR = Path(__file__).resolve().parent.parent.parent / "contract" / "examples"


def _make_valid_envelope():
    return {
        "protocol_version": "1.0",
        "message_id": "11111111-2222-3333-4444-555555555555",
        "run_id": "run-test-001",
        "step_id": "step-1",
        "correlation_id": "corr-001",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": "RUN_START",
        "timestamp": "2026-11-18T10:30:00Z",
        "payload": {},
    }


# 1. Loads all 5 worker examples from contract/examples/ (5 tests)
@pytest.mark.parametrize(
    "filename",
    [
        "run_start.json",
        "run_end.json",
        "heartbeat.json",
        "tool_execution.json",
        "llm_call.json",
    ],
)
def test_worker_examples_are_valid(filename):
    file_path = EXAMPLES_DIR / filename
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    errors = validate_worker_message(data)
    assert errors == [], f"Validation failed for {filename}: {errors}"


# 2. Unknown event type fails (1 test)
def test_unknown_event_type_fails():
    msg = _make_valid_envelope()
    msg["event_type"] = "INVALID_EVENT"
    errors = validate_worker_message(msg)
    assert any("Unknown event_type" in e for e in errors)


# 3. Wrong envelope types fail (8 tests)
@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("protocol_version", 1.0),
        ("message_id", 12345),
        ("run_id", 999),
        ("step_id", True),
        ("correlation_id", ["corr-1"]),
        ("parent_correlation_id", 123),
        ("seq", "one"),
        ("timestamp", 1700000000),
    ],
)
def test_wrong_envelope_types_fail(field, bad_value):
    msg = _make_valid_envelope()
    msg[field] = bad_value
    errors = validate_worker_message(msg)
    assert len(errors) > 0


# 4. Missing required field fails (1 test)
def test_missing_required_field_fails():
    msg = _make_valid_envelope()
    del msg["payload"]
    errors = validate_worker_message(msg)
    assert any("Missing required envelope field: 'payload'" in e for e in errors)


# 5. Broken heartbeat payloads fail (3 tests)
@pytest.mark.parametrize(
    "bad_payload",
    [
        {},  # empty dict
        {"dropped_count": 0, "queue_depth": "10"},  # string queue_depth
        {"dropped_count": True, "queue_depth": 5},  # boolean dropped_count
    ],
)
def test_broken_heartbeat_payloads_fail(bad_payload):
    msg = _make_valid_envelope()
    msg["event_type"] = "HEARTBEAT"
    msg["payload"] = bad_payload
    errors = validate_worker_message(msg)
    assert len(errors) > 0


# 6. Tool execution requires arguments (1 test)
def test_tool_execution_requires_arguments():
    msg = _make_valid_envelope()
    msg["event_type"] = "TOOL_EXECUTION"
    msg["payload"] = {
        "tool_name": "search",
        "provider": "custom",
        # arguments missing
        "output_sample": "result",
        "status": "SUCCESS",
        "duration_ms": 100,
        "is_transport_detail": False,
    }
    errors = validate_worker_message(msg)
    assert any("arguments" in e for e in errors)


# 7. Invalid tool status fails (1 test)
def test_invalid_tool_status_fails():
    msg = _make_valid_envelope()
    msg["event_type"] = "TOOL_EXECUTION"
    msg["payload"] = {
        "tool_name": "search",
        "provider": "custom",
        "arguments": {"q": "test"},
        "output_sample": "result",
        "status": "PENDING",  # invalid status
        "duration_ms": 100,
        "is_transport_detail": False,
    }
    errors = validate_worker_message(msg)
    assert any("status" in e for e in errors)


# 8. LLM tool name must be null (1 test)
def test_llm_tool_name_must_be_null():
    msg = _make_valid_envelope()
    msg["event_type"] = "LLM_CALL"
    msg["payload"] = {
        "tool_name": "wrong",  # must be null
        "provider": "openai",
        "arguments": {"prompt": "hi"},
        "output_sample": "hello",
        "status": "SUCCESS",
        "duration_ms": 200,
        "is_transport_detail": False,
    }
    errors = validate_worker_message(msg)
    assert any("tool_name" in e for e in errors)


# 9. Timestamp must be ISO 8601 UTC (3 tests)
@pytest.mark.parametrize(
    "bad_timestamp",
    [
        "2026-11-18",  # date only
        "not-a-timestamp",  # invalid format
        "2026-11-18T10:30:00+05:30",  # non-UTC offset
    ],
)
def test_timestamp_must_be_iso8601_utc(bad_timestamp):
    msg = _make_valid_envelope()
    msg["timestamp"] = bad_timestamp
    errors = validate_worker_message(msg)
    assert any("timestamp" in e for e in errors)


# 10. Seq must be positive (1 test)
def test_seq_must_be_positive():
    msg = _make_valid_envelope()
    msg["seq"] = 0
    errors = validate_worker_message(msg)
    assert any("seq" in e for e in errors)


# 11. Run start payload must be empty (1 test)
def test_run_start_payload_must_be_empty():
    msg = _make_valid_envelope()
    msg["event_type"] = "RUN_START"
    msg["payload"] = {"extra": "data"}
    errors = validate_worker_message(msg)
    assert any("RUN_START payload must be empty" in e for e in errors)


# 12. Run end payload validation (1 test)
def test_run_end_payload_validation():
    msg = _make_valid_envelope()
    msg["event_type"] = "RUN_END"
    msg["payload"] = {"exit_status": "not_an_int"}
    errors = validate_worker_message(msg)
    assert any("exit_status" in e for e in errors)
