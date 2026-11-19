"""Deterministically generate fixtures/sample_events.jsonl.

Generates exactly 21 records across 3 runs:
1. normal-001: standard execution flow (RUN_START, HEARTBEAT, LLM, TOOL, HEARTBEAT, LLM, RUN_END)
2. loop-001: loop condition (RUN_START, HEARTBEAT, 3x identical TOOL with 'alpha', flagged on 3rd, HEARTBEAT, RUN_END)
3. nohb-001: unhealthy run that stops sending heartbeats (RUN_START, HEARTBEAT, LLM, TOOL, HEARTBEAT, LLM, TOOL - no RUN_END)
"""

import json
from pathlib import Path


OUTPUT_FILE = Path(__file__).resolve().parent / "sample_events.jsonl"


def generate_events():
    events = []

    # -------------------------------------------------------------
    # Run 1: normal-001 (7 events)
    # -------------------------------------------------------------
    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000001",
        "run_id": "normal-001",
        "step_id": "step-0",
        "correlation_id": "corr-norm-001",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": "RUN_START",
        "timestamp": "2026-11-18T10:00:00Z",
        "payload": {},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000002",
        "run_id": "normal-001",
        "step_id": "step-1",
        "correlation_id": "corr-norm-002",
        "parent_correlation_id": None,
        "seq": 2,
        "event_type": "HEARTBEAT",
        "timestamp": "2026-11-18T10:00:05Z",
        "payload": {"dropped_count": 0, "queue_depth": 0},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000003",
        "run_id": "normal-001",
        "step_id": "step-2",
        "correlation_id": "corr-norm-003",
        "parent_correlation_id": None,
        "seq": 3,
        "event_type": "LLM_CALL",
        "timestamp": "2026-11-18T10:00:07Z",
        "payload": {
            "tool_name": None,
            "provider": "openai",
            "arguments": {"prompt": "Find population of Tokyo"},
            "output_sample": "I need to call search_database for Tokyo population.",
            "status": "SUCCESS",
            "duration_ms": 320,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000004",
        "run_id": "normal-001",
        "step_id": "step-3",
        "correlation_id": "corr-norm-004",
        "parent_correlation_id": "corr-norm-003",
        "seq": 4,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-18T10:00:09Z",
        "payload": {
            "tool_name": "search_database",
            "provider": "langchain",
            "arguments": {"query": "Tokyo population", "api_key": "[REDACTED]"},
            "output_sample": "Tokyo population is approximately 14 million.",
            "status": "SUCCESS",
            "duration_ms": 150,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000005",
        "run_id": "normal-001",
        "step_id": "step-4",
        "correlation_id": "corr-norm-005",
        "parent_correlation_id": None,
        "seq": 5,
        "event_type": "HEARTBEAT",
        "timestamp": "2026-11-18T10:00:10Z",
        "payload": {"dropped_count": 0, "queue_depth": 0},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000006",
        "run_id": "normal-001",
        "step_id": "step-5",
        "correlation_id": "corr-norm-006",
        "parent_correlation_id": None,
        "seq": 6,
        "event_type": "LLM_CALL",
        "timestamp": "2026-11-18T10:00:12Z",
        "payload": {
            "tool_name": None,
            "provider": "openai",
            "arguments": {"prompt": "Summarize result"},
            "output_sample": "Tokyo's population is around 14 million people.",
            "status": "SUCCESS",
            "duration_ms": 280,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000007",
        "run_id": "normal-001",
        "step_id": "step-6",
        "correlation_id": "corr-norm-007",
        "parent_correlation_id": None,
        "seq": 7,
        "event_type": "RUN_END",
        "timestamp": "2026-11-18T10:00:15Z",
        "payload": {"exit_status": 0},
        "detection_flags": [],
    })

    # -------------------------------------------------------------
    # Run 2: loop-001 (7 events)
    # -------------------------------------------------------------
    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000008",
        "run_id": "loop-001",
        "step_id": "step-0",
        "correlation_id": "corr-loop-001",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": "RUN_START",
        "timestamp": "2026-11-18T10:05:00Z",
        "payload": {},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000009",
        "run_id": "loop-001",
        "step_id": "step-1",
        "correlation_id": "corr-loop-002",
        "parent_correlation_id": None,
        "seq": 2,
        "event_type": "HEARTBEAT",
        "timestamp": "2026-11-18T10:05:05Z",
        "payload": {"dropped_count": 0, "queue_depth": 0},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000010",
        "run_id": "loop-001",
        "step_id": "step-2",
        "correlation_id": "corr-loop-003",
        "parent_correlation_id": None,
        "seq": 3,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-18T10:05:06Z",
        "payload": {
            "tool_name": "search_database",
            "provider": "langchain",
            "arguments": {"query": "alpha", "api_key": "[REDACTED]"},
            "output_sample": "{\"results\": [\"alpha\", \"beta\", \"gamma\"]}",
            "status": "SUCCESS",
            "duration_ms": 110,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000011",
        "run_id": "loop-001",
        "step_id": "step-3",
        "correlation_id": "corr-loop-004",
        "parent_correlation_id": None,
        "seq": 4,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-18T10:05:07Z",
        "payload": {
            "tool_name": "search_database",
            "provider": "langchain",
            "arguments": {"query": "alpha", "api_key": "[REDACTED]"},
            "output_sample": "{\"results\": [\"alpha\", \"beta\", \"gamma\"]}",
            "status": "SUCCESS",
            "duration_ms": 105,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000012",
        "run_id": "loop-001",
        "step_id": "step-4",
        "correlation_id": "corr-loop-005",
        "parent_correlation_id": None,
        "seq": 5,
        "event_type": "HEARTBEAT",
        "timestamp": "2026-11-18T10:05:10Z",
        "payload": {"dropped_count": 0, "queue_depth": 0},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000013",
        "run_id": "loop-001",
        "step_id": "step-5",
        "correlation_id": "corr-loop-006",
        "parent_correlation_id": None,
        "seq": 6,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-18T10:05:11Z",
        "payload": {
            "tool_name": "search_database",
            "provider": "langchain",
            "arguments": {"query": "alpha", "api_key": "[REDACTED]"},
            "output_sample": "{\"results\": [\"alpha\", \"beta\", \"gamma\"]}",
            "status": "SUCCESS",
            "duration_ms": 108,
            "is_transport_detail": False,
        },
        "detection_flags": ["EXACT_LOOP"],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000014",
        "run_id": "loop-001",
        "step_id": "step-6",
        "correlation_id": "corr-loop-007",
        "parent_correlation_id": None,
        "seq": 7,
        "event_type": "RUN_END",
        "timestamp": "2026-11-18T10:05:15Z",
        "payload": {"exit_status": 0},
        "detection_flags": [],
    })

    # -------------------------------------------------------------
    # Run 3: nohb-001 (7 events - no RUN_END, halts heartbeats)
    # -------------------------------------------------------------
    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000015",
        "run_id": "nohb-001",
        "step_id": "step-0",
        "correlation_id": "corr-nohb-001",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": "RUN_START",
        "timestamp": "2026-11-18T10:10:00Z",
        "payload": {},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000016",
        "run_id": "nohb-001",
        "step_id": "step-1",
        "correlation_id": "corr-nohb-002",
        "parent_correlation_id": None,
        "seq": 2,
        "event_type": "HEARTBEAT",
        "timestamp": "2026-11-18T10:10:05Z",
        "payload": {"dropped_count": 0, "queue_depth": 0},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000017",
        "run_id": "nohb-001",
        "step_id": "step-2",
        "correlation_id": "corr-nohb-003",
        "parent_correlation_id": None,
        "seq": 3,
        "event_type": "LLM_CALL",
        "timestamp": "2026-11-18T10:10:08Z",
        "payload": {
            "tool_name": None,
            "provider": "openai",
            "arguments": {"prompt": "Initial prompt"},
            "output_sample": "Searching for first result",
            "status": "SUCCESS",
            "duration_ms": 250,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000018",
        "run_id": "nohb-001",
        "step_id": "step-3",
        "correlation_id": "corr-nohb-004",
        "parent_correlation_id": "corr-nohb-003",
        "seq": 4,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-18T10:10:10Z",
        "payload": {
            "tool_name": "search_database",
            "provider": "langchain",
            "arguments": {"query": "long task", "api_key": "[REDACTED]"},
            "output_sample": "In progress...",
            "status": "SUCCESS",
            "duration_ms": 190,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000019",
        "run_id": "nohb-001",
        "step_id": "step-4",
        "correlation_id": "corr-nohb-005",
        "parent_correlation_id": None,
        "seq": 5,
        "event_type": "HEARTBEAT",
        "timestamp": "2026-11-18T10:10:15Z",
        "payload": {"dropped_count": 0, "queue_depth": 0},
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000020",
        "run_id": "nohb-001",
        "step_id": "step-5",
        "correlation_id": "corr-nohb-006",
        "parent_correlation_id": None,
        "seq": 6,
        "event_type": "LLM_CALL",
        "timestamp": "2026-11-18T10:10:18Z",
        "payload": {
            "tool_name": None,
            "provider": "openai",
            "arguments": {"prompt": "Next step"},
            "output_sample": "Running another tool call",
            "status": "SUCCESS",
            "duration_ms": 300,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    events.append({
        "protocol_version": "1.0",
        "message_id": "00000000-0000-4000-8000-000000000021",
        "run_id": "nohb-001",
        "step_id": "step-6",
        "correlation_id": "corr-nohb-007",
        "parent_correlation_id": "corr-nohb-006",
        "seq": 7,
        "event_type": "TOOL_EXECUTION",
        "timestamp": "2026-11-18T10:10:20Z",
        "payload": {
            "tool_name": "search_database",
            "provider": "langchain",
            "arguments": {"query": "long task 2", "api_key": "[REDACTED]"},
            "output_sample": "Done.",
            "status": "SUCCESS",
            "duration_ms": 140,
            "is_transport_detail": False,
        },
        "detection_flags": [],
    })

    return events


def main():
    events = generate_events()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    print(f"Generated {len(events)} sample events to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
