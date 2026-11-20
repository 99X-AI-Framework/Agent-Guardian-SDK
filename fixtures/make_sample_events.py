"""Generate the explicitly tagged 21-line replay fixture."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


OUTPUT_FILE = Path(__file__).with_name("sample_events.jsonl")
HASH_A = "a" * 64
HASH_B = "b" * 64


def _timestamp(base: datetime, seconds: int) -> str:
    return (base + timedelta(seconds=seconds)).isoformat(timespec="seconds").replace("+00:00", "Z")


def _lifecycle(event_type: str, run_id: str, timestamp: str, payload: dict) -> dict:
    return {"record_kind": "run_lifecycle", "event_type": event_type, "run_id": run_id, "timestamp": timestamp, "payload": payload}


def _stored(run_id: str, seq: int, event_type: str, timestamp: str, *, correlation_id: str, parent: str | None = None, tool_name: str | None = None, provider: str = "langchain", preview: str = "{}", arguments_hash: str | None = HASH_A, output_hash: str | None = HASH_B, transport: bool = False, flags: list[str] | None = None) -> dict:
    """Build a stored-event record excluding its database-assigned row_id."""
    run_code = {"normal-001": 1, "loop-001": 2, "nohb-001": 3}[run_id]
    return {"record_kind": "stored_event", "data": {
        "protocol_version": "1.0", "message_id": f"00000000-0000-4000-8000-{run_code:04d}{seq:08d}",
        "run_id": run_id, "step_id": f"step-{seq}", "correlation_id": correlation_id,
        "parent_correlation_id": parent, "seq": seq, "event_type": event_type,
        "timestamp": timestamp, "tool_name": tool_name, "provider": provider,
        "arguments_preview": preview[:200], "arguments_hash": arguments_hash,
        "output_hash": output_hash, "status": "SUCCESS", "duration_ms": 25 + seq,
        "is_transport_detail": transport, "detection_flags": flags or [],
    }}


def _transport(run_id: str, seq: int, timestamp: str, parent: str, provider: str = "local") -> dict:
    run_code = {"normal-001": 1, "loop-001": 2, "nohb-001": 3}[run_id]
    correlation = f"00000000-0000-4000-8001-{run_code:04d}{seq:08d}"
    return _stored(run_id, seq, "LLM_CALL", timestamp, correlation_id=correlation, parent=parent, provider=provider, preview="GET 127.0.0.1 /search", arguments_hash=None, output_hash=None, transport=True)


def generate_events(now: datetime | None = None) -> list[dict]:
    """Return the 21 tagged records; ``now`` makes tests deterministic."""
    now = now or datetime.now(timezone.utc)
    normal = now - timedelta(minutes=3)
    loop = now - timedelta(minutes=2)
    nohb = now - timedelta(seconds=30)
    records: list[dict] = []

    # normal-001: 9 records
    records += [
        _lifecycle("RUN_START", "normal-001", _timestamp(normal, 0), {}),
        _lifecycle("HEARTBEAT", "normal-001", _timestamp(normal, 1), {"dropped_count": 0, "queue_depth": 0}),
        _stored("normal-001", 3, "LLM_CALL", _timestamp(normal, 2), correlation_id="00000000-0000-4000-8001-000100000003", provider="openrouter", preview="POST openrouter.ai /api/v1/chat/completions", arguments_hash=None, output_hash=None),
        _stored("normal-001", 4, "TOOL_EXECUTION", _timestamp(normal, 3), correlation_id="00000000-0000-4000-8001-000100000004", tool_name="search_database", preview='{"api_key":"[REDACTED]","query":"agent guardian"}'),
        _transport("normal-001", 5, _timestamp(normal, 4), "00000000-0000-4000-8001-000100000004"),
        _lifecycle("HEARTBEAT", "normal-001", _timestamp(normal, 5), {"dropped_count": 0, "queue_depth": 0}),
        _stored("normal-001", 7, "LLM_CALL", _timestamp(normal, 6), correlation_id="00000000-0000-4000-8001-000100000007", provider="openrouter", preview="POST openrouter.ai /api/v1/chat/completions", arguments_hash=None, output_hash=None),
        _lifecycle("HEARTBEAT", "normal-001", _timestamp(normal, 7), {"dropped_count": 0, "queue_depth": 0}),
        _lifecycle("RUN_END", "normal-001", _timestamp(normal, 8), {"exit_status": 0}),
    ]

    # loop-001: 9 records; all tools intentionally have the same hashes.
    records += [_lifecycle("RUN_START", "loop-001", _timestamp(loop, 0), {}), _lifecycle("HEARTBEAT", "loop-001", _timestamp(loop, 1), {"dropped_count": 0, "queue_depth": 0})]
    for index, seq in enumerate((3, 5, 7), start=1):
        correlation = f"00000000-0000-4000-8002-000{index}0000000{seq}"
        records.append(_stored("loop-001", seq, "TOOL_EXECUTION", _timestamp(loop, seq), correlation_id=correlation, tool_name="search_database", preview='{"api_key":"[REDACTED]","query":"alpha"}', flags=["EXACT_LOOP"] if index == 3 else []))
        records.append(_transport("loop-001", seq + 1, _timestamp(loop, seq + 1), correlation))
    records.append(_lifecycle("RUN_END", "loop-001", _timestamp(loop, 9), {"exit_status": 0}))

    # nohb-001: one heartbeat is deliberately 30 seconds behind this run's event.
    records += [
        _lifecycle("RUN_START", "nohb-001", _timestamp(nohb, 0), {}),
        _lifecycle("HEARTBEAT", "nohb-001", _timestamp(nohb, 0), {"dropped_count": 0, "queue_depth": 0}),
        _stored("nohb-001", 3, "TOOL_EXECUTION", _timestamp(nohb, 20), correlation_id="00000000-0000-4000-8003-000300000003", tool_name="search_database", preview='{"api_key":"[REDACTED]","query":"stale worker"}'),
    ]
    assert len(records) == 21
    return records


def main() -> None:
    records = generate_events()
    OUTPUT_FILE.write_text("".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records), encoding="utf-8")
    print(f"Generated {len(records)} records in {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
