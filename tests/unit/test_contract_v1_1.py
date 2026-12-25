"""Unit tests for the additive v1.1 worker-message contract and v1.0 strictness (REQ-5.2, REQ-5.5, REQ-10.5)."""

from __future__ import annotations

import json
from pathlib import Path
import queue

import pytest

from agent_guardian.bootstrap.worker import Worker
from agent_guardian.contract import (
    MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1,
    RESERVED_DIRECTIVE_EVENT_TYPES,
    SUPPORTED_PROTOCOL_VERSIONS,
    validate_worker_message,
)
from agent_guardian.supervisor.tcp_server import IngestServer


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_V1_1 = ROOT / "contract" / "examples" / "v1_1"
SCHEMA_V1_1 = ROOT / "contract" / "worker_message.v1_1.schema.json"


def _base_envelope(version: str = "1.1", event_type: str = "RUN_START", payload: dict | None = None) -> dict:
    return {
        "protocol_version": version,
        "message_id": "11111111-1111-4111-8111-111111111111",
        "run_id": "run-v11-test",
        "step_id": "step-1",
        "correlation_id": "22222222-2222-4222-8222-222222222222",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": event_type,
        "timestamp": "2026-12-25T10:00:00Z",
        "payload": payload if payload is not None else {},
    }


def test_v1_1_schema_file_and_reserved_names_present():
    schema = json.loads(SCHEMA_V1_1.read_text(encoding="utf-8"))
    assert schema["properties"]["protocol_version"] == {"const": "1.1"}
    assert SUPPORTED_PROTOCOL_VERSIONS == ("1.0", "1.1")
    assert RESERVED_DIRECTIVE_EVENT_TYPES == {"DIRECTIVE_REQUEST", "DIRECTIVE"}


@pytest.mark.parametrize(
    "name",
    [
        "run_start.json",
        "bootstrap_status.json",
        "node_transition.json",
        "llm_call_sdk.json",
        "llm_call_http.json",
        "tool_start.json",
        "tool_execution.json",
        "heartbeat.json",
        "run_end.json",
    ],
)
def test_v1_1_example_files_are_valid(name: str):
    msg = json.loads((EXAMPLES_V1_1 / name).read_text(encoding="utf-8"))
    assert msg["protocol_version"] == "1.1"
    assert validate_worker_message(msg) == []


@pytest.mark.parametrize("bad_version", ["0.9", "1.2", "2.0", "", None, 1.1, True])
def test_unknown_protocol_versions_are_rejected(bad_version):
    msg = _base_envelope(version="1.1")
    msg["protocol_version"] = bad_version
    errors = validate_worker_message(msg)
    assert errors
    assert any("protocol_version" in err for err in errors)


@pytest.mark.parametrize("reserved_type", ["DIRECTIVE_REQUEST", "DIRECTIVE"])
def test_reserved_stage_9_directive_event_types_rejected_until_stage_9(reserved_type: str):
    msg_11 = _base_envelope(version="1.1", event_type=reserved_type, payload={})
    errs_11 = validate_worker_message(msg_11)
    assert any("reserved" in err for err in errs_11)

    msg_10 = _base_envelope(version="1.0", event_type=reserved_type, payload={})
    errs_10 = validate_worker_message(msg_10)
    assert any("Unknown event_type" in err for err in errs_10)


def test_bootstrap_status_v1_1_valid_and_invalid():
    valid_payload = {
        "supervision_level": 1,
        "coverage": "REDUCED",
        "checkpointer_detected": False,
        "unsupported_transports": ["aiohttp"],
        "hooks": [
            {
                "hook_name": "httpx",
                "library": "httpx",
                "detected_version": "0.28.1",
                "state": "ACTIVE",
                "reason": None,
            },
            {
                "hook_name": "langgraph",
                "library": "langgraph",
                "detected_version": "0.0.1",
                "state": "UNSUPPORTED_VERSION",
                "reason": "Requires >=1.0",
            },
        ],
    }
    assert validate_worker_message(_base_envelope("1.1", "BOOTSTRAP_STATUS", valid_payload)) == []

    # Invalid supervision_level
    bad_level = {**valid_payload, "supervision_level": 5}
    assert any("supervision_level" in e for e in validate_worker_message(_base_envelope("1.1", "BOOTSTRAP_STATUS", bad_level)))

    # Boolean disguised as int supervision_level
    bool_level = {**valid_payload, "supervision_level": True}
    assert any("supervision_level" in e for e in validate_worker_message(_base_envelope("1.1", "BOOTSTRAP_STATUS", bool_level)))

    # Invalid hook state
    bad_hook = {
        **valid_payload,
        "hooks": [
            {
                "hook_name": "httpx",
                "library": "httpx",
                "detected_version": "0.28.1",
                "state": "BOGUS",
                "reason": None,
            }
        ],
    }
    assert any("state" in e for e in validate_worker_message(_base_envelope("1.1", "BOOTSTRAP_STATUS", bad_hook)))

    # Unexpected top-level payload key
    extra_key = {**valid_payload, "unexpected": 123}
    assert any("unexpected" in e for e in validate_worker_message(_base_envelope("1.1", "BOOTSTRAP_STATUS", extra_key)))


def test_tool_start_v1_1_valid_and_invalid():
    minimal = {
        "operation_id": "op-1",
        "tool_name": "search",
        "provider": "langchain",
        "arguments": {"q": "test"},
    }
    assert validate_worker_message(_base_envelope("1.1", "TOOL_START", minimal)) == []

    bad_missing_op = {**minimal, "operation_id": ""}
    assert any("operation_id" in e for e in validate_worker_message(_base_envelope("1.1", "TOOL_START", bad_missing_op)))

    bad_ts = {**minimal, "started_at": "2026-12-25T10:00:00+05:30"}
    assert any("started_at" in e for e in validate_worker_message(_base_envelope("1.1", "TOOL_START", bad_ts)))

    bad_extra = {**minimal, "output_sample": "should-not-be-on-start"}
    assert any("unexpected" in e for e in validate_worker_message(_base_envelope("1.1", "TOOL_START", bad_extra)))


def test_node_transition_v1_1_valid_and_invalid():
    enter_payload = {
        "graph_run_id": "g-1",
        "node_name": "agent",
        "phase": "enter",
        "state_hash": "a" * 64,
        "duration_ms": None,
        "status": "IN_PROGRESS",
    }
    assert validate_worker_message(_base_envelope("1.1", "NODE_TRANSITION", enter_payload)) == []

    graph_end_payload = {
        "graph_run_id": "g-1",
        "node_name": None,
        "phase": "graph_end",
        "state_hash": "b" * 64,
        "duration_ms": 420,
        "status": "SUCCESS",
    }
    assert validate_worker_message(_base_envelope("1.1", "NODE_TRANSITION", graph_end_payload)) == []

    # Invalid: phase='enter' may not have node_name=None
    bad_enter_node = {**enter_payload, "node_name": None}
    assert any("node_name" in e for e in validate_worker_message(_base_envelope("1.1", "NODE_TRANSITION", bad_enter_node)))

    # Invalid: phase='exit' requires status SUCCESS or ERROR (not None)
    bad_exit_status = {**enter_payload, "phase": "exit", "duration_ms": 10, "status": None}
    assert any("status" in e for e in validate_worker_message(_base_envelope("1.1", "NODE_TRANSITION", bad_exit_status)))

    # Invalid phase
    bad_phase = {**enter_payload, "phase": "pause"}
    assert any("phase" in e for e in validate_worker_message(_base_envelope("1.1", "NODE_TRANSITION", bad_phase)))


def test_llm_call_v1_1_extensions_and_invalid_cases():
    base_http = {
        "tool_name": None,
        "provider": "requests",
        "transport": "requests",
        "http_status": 503,
        "error_class": "ConnectionError",
        "retry_after": "5",
        "idempotency_key_present": True,
        "model": "gpt-4o-mini",
        "canonical_owner": False,
        "arguments": {"method": "POST", "host": "api.openai.com", "path": "/v1/chat/completions"},
        "output_sample": "partial preview",
        "status": "ERROR",
        "duration_ms": 50,
        "is_transport_detail": True,
    }
    assert validate_worker_message(_base_envelope("1.1", "LLM_CALL", base_http)) == []

    # Invalid provider 'sdk:' without SDK name
    bad_sdk_provider = {**base_http, "provider": "sdk:"}
    assert any("provider" in e for e in validate_worker_message(_base_envelope("1.1", "LLM_CALL", bad_sdk_provider)))

    # Invalid transport enum
    bad_transport = {**base_http, "transport": "aiohttp"}
    assert any("transport" in e for e in validate_worker_message(_base_envelope("1.1", "LLM_CALL", bad_transport)))

    # Invalid http_status out of range
    bad_status_code = {**base_http, "http_status": 999}
    assert any("http_status" in e for e in validate_worker_message(_base_envelope("1.1", "LLM_CALL", bad_status_code)))

    # Output sample exceeding v1.1 bound
    oversized_sample = {**base_http, "output_sample": "x" * (MAX_LLM_OUTPUT_SAMPLE_CHARS_V1_1 + 1)}
    assert any("output_sample" in e for e in validate_worker_message(_base_envelope("1.1", "LLM_CALL", oversized_sample)))

    # Non-SDK HTTP LLM_CALL missing 'host' in arguments is still rejected
    missing_host = {**base_http, "arguments": {"method": "POST", "path": "/v1/chat/completions"}}
    assert any("host" in e for e in validate_worker_message(_base_envelope("1.1", "LLM_CALL", missing_host)))


def test_tool_execution_heartbeat_and_run_end_v1_1_invalid_cases():
    bad_tool_exec = {
        "tool_name": "search",
        "provider": "langchain",
        "arguments": {},
        "output_sample": "ok",
        "status": "SUCCESS",
        "duration_ms": 5,
        "is_transport_detail": False,
        "operation_id": "",
    }
    assert any("operation_id" in e for e in validate_worker_message(_base_envelope("1.1", "TOOL_EXECUTION", bad_tool_exec)))

    bad_hb = {"dropped_count": 0, "queue_depth": 0, "inflight_requests": -1}
    assert any("inflight_requests" in e for e in validate_worker_message(_base_envelope("1.1", "HEARTBEAT", bad_hb)))

    bad_run_end = {"exit_status": 0, "unsupported_transports": [""]}
    assert any("unsupported_transports" in e for e in validate_worker_message(_base_envelope("1.1", "RUN_END", bad_run_end)))


@pytest.mark.parametrize(
    ("event_type", "v1_1_only_mutation"),
    [
        ("BOOTSTRAP_STATUS", {"supervision_level": 1, "hooks": []}),
        ("TOOL_START", {"operation_id": "op-1", "tool_name": "t", "provider": "p", "arguments": {}}),
        (
            "NODE_TRANSITION",
            {
                "graph_run_id": "g-1",
                "node_name": "n",
                "phase": "exit",
                "state_hash": "h",
                "duration_ms": 1,
                "status": "SUCCESS",
            },
        ),
        (
            "LLM_CALL",
            {
                "tool_name": None,
                "provider": "requests",
                "arguments": {"method": "GET", "host": "example.com", "path": "/"},
                "output_sample": "",
                "status": "SUCCESS",
                "duration_ms": 10,
                "is_transport_detail": False,
            },
        ),
        (
            "LLM_CALL",
            {
                "tool_name": None,
                "provider": "sdk:openai",
                "arguments": {"method": "POST", "host": "api.openai.com", "path": "/v1/chat/completions"},
                "output_sample": "",
                "status": "SUCCESS",
                "duration_ms": 10,
                "is_transport_detail": False,
            },
        ),
        (
            "LLM_CALL",
            {
                "tool_name": None,
                "provider": "openai",
                "arguments": {"method": "POST", "host": "api.openai.com", "path": "/v1/chat/completions"},
                "output_sample": "non-empty-in-v1-0",
                "status": "SUCCESS",
                "duration_ms": 10,
                "is_transport_detail": False,
            },
        ),
        (
            "LLM_CALL",
            {
                "tool_name": None,
                "provider": "openai",
                "transport": "httpx",
                "arguments": {"method": "POST", "host": "api.openai.com", "path": "/v1/chat/completions"},
                "output_sample": "",
                "status": "SUCCESS",
                "duration_ms": 10,
                "is_transport_detail": False,
            },
        ),
        (
            "LLM_CALL",
            {
                "tool_name": None,
                "provider": "openai",
                "http_status": 200,
                "arguments": {"method": "POST", "host": "api.openai.com", "path": "/v1/chat/completions"},
                "output_sample": "",
                "status": "SUCCESS",
                "duration_ms": 10,
                "is_transport_detail": False,
            },
        ),
        (
            "LLM_CALL",
            {
                "tool_name": None,
                "provider": "openai",
                "canonical_owner": True,
                "arguments": {"method": "POST", "host": "api.openai.com", "path": "/v1/chat/completions"},
                "output_sample": "",
                "status": "SUCCESS",
                "duration_ms": 10,
                "is_transport_detail": False,
            },
        ),
        (
            "TOOL_EXECUTION",
            {
                "tool_name": "search",
                "provider": "langchain",
                "arguments": {},
                "output_sample": "ok",
                "status": "SUCCESS",
                "duration_ms": 10,
                "is_transport_detail": False,
                "operation_id": "op-1",
            },
        ),
        ("HEARTBEAT", {"dropped_count": 0, "queue_depth": 0, "inflight_requests": 1}),
        ("RUN_END", {"exit_status": 0, "unsupported_transports": ["aiohttp"]}),
    ],
)
def test_v1_0_messages_with_v1_1_only_types_or_fields_are_still_rejected(
    event_type: str,
    v1_1_only_mutation: dict,
):
    msg_v1_0 = _base_envelope(version="1.0", event_type=event_type, payload=v1_1_only_mutation)
    assert validate_worker_message(msg_v1_0) != []

    # Confirm the exact same payload IS valid under protocol_version "1.1"
    msg_v1_1 = _base_envelope(version="1.1", event_type=event_type, payload=v1_1_only_mutation)
    assert validate_worker_message(msg_v1_1) == []


def test_worker_protocol_version_selection_from_env_and_default(monkeypatch, capsys):
    received: queue.Queue[bytes] = queue.Queue(maxsize=100)
    server = IngestServer(0, received)
    server.start()
    try:
        port = server.server_address[1]

        # 1. Default when GUARDIAN_PROTOCOL_VERSION is unset -> "1.0"
        monkeypatch.delenv("GUARDIAN_PROTOCOL_VERSION", raising=False)
        w_default = Worker(port=port, run_id="run-proto-default")
        assert w_default.protocol_version == "1.0"
        env_10 = w_default.build_envelope("RUN_START", {})
        assert env_10["protocol_version"] == "1.0"
        assert validate_worker_message(env_10) == []
        w_default.shutdown()

        # 2. GUARDIAN_PROTOCOL_VERSION="1.1" -> "1.1" envelopes including BOOTSTRAP_STATUS step-0
        monkeypatch.setenv("GUARDIAN_PROTOCOL_VERSION", "1.1")
        w_11 = Worker(port=port, run_id="run-proto-11")
        assert w_11.protocol_version == "1.1"
        boot_env = w_11.build_envelope(
            "BOOTSTRAP_STATUS",
            {"supervision_level": 1, "hooks": []},
        )
        assert boot_env["protocol_version"] == "1.1"
        assert boot_env["step_id"] == "step-0"
        assert validate_worker_message(boot_env) == []
        w_11.shutdown()

        # 3. Unknown GUARDIAN_PROTOCOL_VERSION warns and falls back safely to "1.0"
        monkeypatch.setenv("GUARDIAN_PROTOCOL_VERSION", "9.9")
        w_bad = Worker(port=port, run_id="run-proto-fallback")
        assert w_bad.protocol_version == "1.0"
        assert "[Agent Guardian Warning]" in capsys.readouterr().err
        w_bad.shutdown()
    finally:
        server.stop()
