from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from agent_guardian.supervisor.normaliser.hashing import canonical_hash
from agent_guardian.supervisor.normaliser.normalise import normalize

CONTRACT_EXAMPLES = Path(__file__).resolve().parents[2] / "contract" / "examples"


def test_normalize_tool_execution_matches_contract():
    raw = json.loads(
        (CONTRACT_EXAMPLES / "tool_execution.json").read_text(encoding="utf-8")
    )
    stored = normalize(raw)

    expected_keys = {
        "protocol_version",
        "message_id",
        "run_id",
        "step_id",
        "correlation_id",
        "parent_correlation_id",
        "seq",
        "event_type",
        "timestamp",
        "tool_name",
        "provider",
        "arguments_preview",
        "arguments_hash",
        "output_hash",
        "status",
        "duration_ms",
        "is_transport_detail",
        "detection_flags",
    }
    assert set(stored.keys()) == expected_keys
    assert stored["protocol_version"] == "1.0"
    assert stored["event_type"] == "TOOL_EXECUTION"
    assert stored["tool_name"] == "search_database"
    assert stored["provider"] == "langchain"
    assert isinstance(stored["arguments_preview"], str)
    assert len(stored["arguments_preview"]) <= 200
    assert isinstance(stored["arguments_hash"], str)
    assert len(stored["arguments_hash"]) == 64
    assert isinstance(stored["output_hash"], str)
    assert len(stored["output_hash"]) == 64
    assert stored["status"] == "SUCCESS"
    assert stored["duration_ms"] == 125
    assert stored["is_transport_detail"] is False
    assert stored["detection_flags"] == []


def test_normalize_llm_call_matches_contract():
    raw = json.loads(
        (CONTRACT_EXAMPLES / "llm_call.json").read_text(encoding="utf-8")
    )
    stored = normalize(raw)

    expected_keys = {
        "protocol_version",
        "message_id",
        "run_id",
        "step_id",
        "correlation_id",
        "parent_correlation_id",
        "seq",
        "event_type",
        "timestamp",
        "tool_name",
        "provider",
        "arguments_preview",
        "arguments_hash",
        "output_hash",
        "status",
        "duration_ms",
        "is_transport_detail",
        "detection_flags",
    }
    assert set(stored.keys()) == expected_keys
    assert stored["event_type"] == "LLM_CALL"
    assert stored["tool_name"] is None
    assert stored["arguments_hash"] is None
    assert stored["output_hash"] is None
    assert stored["arguments_preview"] == "POST api.openai.com /v1/chat/completions"
    assert stored["is_transport_detail"] is False
    assert stored["detection_flags"] == []


def test_normalize_scrubs_secrets_before_hashing_and_preview():
    raw = {
        "protocol_version": "1.0",
        "message_id": "msg-001",
        "run_id": "run-001",
        "step_id": "step-1",
        "correlation_id": "corr-001",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-20T10:00:00Z",
        "payload": {
            "tool_name": "fetch_data",
            "provider": "custom",
            "arguments": {
                "api_key": "sk-topsecret12345678901234567890",
                "query": "hello",
            },
            "output_sample": "Result with Bearer secrettoken123",
            "status": "SUCCESS",
            "duration_ms": 50,
            "is_transport_detail": False,
        },
    }
    stored = normalize(raw)

    assert "sk-topsecret" not in stored["arguments_preview"]
    assert "[REDACTED]" in stored["arguments_preview"]
    expected_args_hash = canonical_hash({"api_key": "[REDACTED]", "query": "hello"})
    assert stored["arguments_hash"] == expected_args_hash
    expected_out_hash = canonical_hash("Result with Bearer [REDACTED]")
    assert stored["output_hash"] == expected_out_hash


def test_normalize_never_mutates_caller_input():
    raw = {
        "protocol_version": "1.0",
        "message_id": "msg-001",
        "run_id": "run-001",
        "step_id": "step-1",
        "correlation_id": "corr-001",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-20T10:00:00Z",
        "payload": {
            "tool_name": "fetch",
            "provider": "custom",
            "arguments": {"key": "value"},
            "output_sample": "ok",
            "status": "SUCCESS",
            "duration_ms": 10,
            "is_transport_detail": False,
        },
    }
    snapshot = copy.deepcopy(raw)
    _ = normalize(raw)
    assert raw == snapshot

