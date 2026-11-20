"""Send framed fixture traffic to a local Agent Guardian ingest server."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import socket
import time
import uuid

from agent_guardian.supervisor.tcp_server import encode


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _message(run_id: str, seq: int, event_type: str, payload: dict) -> dict:
    return {
        "protocol_version": "1.0", "message_id": str(uuid.uuid4()), "run_id": run_id,
        "step_id": "step-0" if event_type in {"RUN_START", "RUN_END", "HEARTBEAT"} else f"step-{seq}",
        "correlation_id": str(uuid.uuid4()), "parent_correlation_id": None, "seq": seq,
        "event_type": event_type, "timestamp": _timestamp(), "payload": payload,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit framed Agent Guardian worker messages.")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--run-id", default="fake-worker-run")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--bad", action="store_true", help="Send an invalid zero-length frame after RUN_START.")
    args = parser.parse_args(argv)
    with socket.create_connection(("127.0.0.1", args.port), timeout=5) as sock:
        sequence = 1
        sock.sendall(encode(_message(args.run_id, sequence, "RUN_START", {})))
        sequence += 1
        if args.bad:
            sock.sendall(b"\x00\x00\x00\x00")
            return 0
        for _ in range(args.count):
            payload = {"tool_name": "search_database", "provider": "fake", "arguments": {"query": "agent guardian"}, "output_sample": "ok", "status": "SUCCESS", "duration_ms": 1, "is_transport_detail": False}
            sock.sendall(encode(_message(args.run_id, sequence, "TOOL_EXECUTION", payload)))
            sequence += 1
            if args.delay:
                time.sleep(args.delay)
        sock.sendall(encode(_message(args.run_id, sequence, "HEARTBEAT", {"dropped_count": 0, "queue_depth": 0})))
        sequence += 1
        sock.sendall(encode(_message(args.run_id, sequence, "RUN_END", {"exit_status": 0})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
