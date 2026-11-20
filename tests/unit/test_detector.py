from __future__ import annotations

from collections import deque
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from agent_guardian.supervisor.detection.detector import detect


def _make_event(
    tool_name: str = "search_database",
    arguments_hash: str = "hash_arg_1",
    output_hash: str = "hash_out_1",
    is_transport_detail: bool = False,
    detection_flags: list | None = None,
    event_type: str = "TOOL_EXECUTION",
) -> dict:
    return {
        "protocol_version": "1.0",
        "message_id": "msg-id",
        "run_id": "run-001",
        "step_id": "step-1",
        "correlation_id": "corr-id",
        "parent_correlation_id": None,
        "seq": 1,
        "event_type": event_type,
        "timestamp": "2026-11-20T10:00:00Z",
        "tool_name": tool_name,
        "provider": "custom",
        "arguments_preview": "preview",
        "arguments_hash": arguments_hash,
        "output_hash": output_hash,
        "status": "SUCCESS",
        "duration_ms": 50,
        "is_transport_detail": is_transport_detail,
        "detection_flags": list(detection_flags or []),
    }


def test_two_identical_events_no_flag():
    window: deque[dict] = deque(maxlen=10)

    e1 = _make_event()
    r1 = detect(e1, window)
    assert r1["detection_flags"] == []
    window.append(r1)

    e2 = _make_event()
    r2 = detect(e2, window)
    assert r2["detection_flags"] == []


def test_three_identical_events_triggers_exact_loop():
    window: deque[dict] = deque(maxlen=10)

    e1 = _make_event()
    window.append(detect(e1, window))

    e2 = _make_event()
    window.append(detect(e2, window))

    e3 = _make_event()
    r3 = detect(e3, window)
    assert r3["detection_flags"] == ["EXACT_LOOP"]


def test_fourth_identical_event_streak():
    window: deque[dict] = deque(maxlen=10)

    e1 = _make_event()
    window.append(detect(e1, window))

    e2 = _make_event()
    window.append(detect(e2, window))

    e3 = _make_event()
    window.append(detect(e3, window))

    e4 = _make_event()
    r4 = detect(e4, window)
    assert r4["detection_flags"] == ["EXACT_LOOP"]


def test_advancing_pagination_no_flag():
    window: deque[dict] = deque(maxlen=10)

    e1 = _make_event(arguments_hash="page1_hash", output_hash="out1_hash")
    window.append(detect(e1, window))

    e2 = _make_event(arguments_hash="page2_hash", output_hash="out2_hash")
    window.append(detect(e2, window))

    e3 = _make_event(arguments_hash="page3_hash", output_hash="out3_hash")
    r3 = detect(e3, window)
    assert r3["detection_flags"] == []


def test_nested_transport_detail_ignored():
    window: deque[dict] = deque(maxlen=10)

    e1 = _make_event()
    window.append(detect(e1, window))

    e2 = _make_event()
    window.append(detect(e2, window))

    # Nested transport detail event (e.g. HTTP call inside tool)
    nested = _make_event(is_transport_detail=True)
    r_nested = detect(nested, window)
    assert r_nested["detection_flags"] == []
    # Supervisor does not append is_transport_detail=True events to window

    # Third top-level event completes the loop streak
    e3 = _make_event()
    r3 = detect(e3, window)
    assert r3["detection_flags"] == ["EXACT_LOOP"]


def test_statelessness_across_separate_deques_and_no_mutation():
    deque_a: deque[dict] = deque(maxlen=10)
    e1 = _make_event()
    deque_a.append(detect(e1, deque_a))
    e2 = _make_event()
    deque_a.append(detect(e2, deque_a))

    deque_b: deque[dict] = deque(maxlen=10)
    e_test = _make_event()

    initial_len_b = len(deque_b)
    r_b = detect(e_test, deque_b)
    assert r_b["detection_flags"] == []
    assert len(deque_b) == initial_len_b  # window not mutated

    initial_len_a = len(deque_a)
    r_a = detect(e_test, deque_a)
    assert r_a["detection_flags"] == ["EXACT_LOOP"]
    assert len(deque_a) == initial_len_a  # window not mutated

