from __future__ import annotations

from collections import deque
from typing import Any


def detect(event: dict[str, Any], window: deque[dict[str, Any]]) -> dict[str, Any]:
    out = dict(event)
    out["detection_flags"] = list(event.get("detection_flags", []))

    if (
        out.get("event_type") != "TOOL_EXECUTION"
        or bool(out.get("is_transport_detail"))
        or not out.get("tool_name")
        or out.get("arguments_hash") is None
        or out.get("output_hash") is None
    ):
        return out

    if len(window) >= 2:
        prev1 = window[-1]
        prev2 = window[-2]
        if (
            prev1.get("tool_name") == out["tool_name"]
            and prev1.get("arguments_hash") == out["arguments_hash"]
            and prev1.get("output_hash") == out["output_hash"]
            and prev2.get("tool_name") == out["tool_name"]
            and prev2.get("arguments_hash") == out["arguments_hash"]
            and prev2.get("output_hash") == out["output_hash"]
        ):
            if "EXACT_LOOP" not in out["detection_flags"]:
                out["detection_flags"].append("EXACT_LOOP")

    return out

