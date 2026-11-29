"""Optional loopback port utility for Agent Guardian CLI and tests."""

from __future__ import annotations

import socket


def find_free_loopback_port() -> int:
    """Return an ephemeral available TCP port bound to 127.0.0.1.

    Note: The CLI launcher spawns Supervisor with `--port 0` directly to eliminate
    TOCTOU port races; this helper is provided for test harnesses and utilities.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
