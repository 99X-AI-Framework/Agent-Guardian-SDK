"""Detection of three consecutive identical high-level tool invocations."""

from collections import deque


def detect(event: dict, window: deque) -> dict:
    if event["event_type"] == "TOOL_EXECUTION" and not event["is_transport_detail"]:
        recent = list(window)[-2:]
        if len(recent) == 2 and all(item["tool_name"] == event["tool_name"] and item["arguments_hash"] == event["arguments_hash"] for item in recent):
            event["detection_flags"] = ["EXACT_LOOP"]
    return event
