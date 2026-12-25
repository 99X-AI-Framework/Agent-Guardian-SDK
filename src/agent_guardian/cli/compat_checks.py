"""Compatibility checks for unsupported interpreter modes, embedded binaries, and custom transports (REQ-1.5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


_PYTHON_BASENAME_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?w?|py)(?:\.exe)?$", re.IGNORECASE)
_PYTHON_WRAPPER_NAMES = frozenset({"uv", "uv.exe", "poetry", "poetry.exe"})

ISOLATED_FLAG_CHARS = ("I", "E", "S")
EMBEDDED_INTERPRETER_REASON = "embedded or non-Python interpreter: zero-code bootstrap unsupported"


@dataclass(frozen=True)
class CompatCheckResult:
    """Pre-launch command and environment compatibility analysis (REQ-1.5)."""

    is_python_interpreter: bool
    isolated_flags: tuple[str, ...]
    unsupported_reason: str | None = None
    safepath_note: str | None = None

    @property
    def is_supported_launch(self) -> bool:
        return len(self.isolated_flags) == 0


def is_python_executable_name(executable: str) -> bool:
    """Return True if executable basename looks like a standard CPython/py launcher binary."""
    if not executable:
        return False
    basename = Path(executable).name
    return bool(_PYTHON_BASENAME_RE.fullmatch(basename))


def extract_python_argv(command: Sequence[str]) -> tuple[bool, list[str]]:
    """Determine whether command invokes Python (directly or via uv/poetry) and return Python's own argv tail."""
    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        return False, []

    first_base = Path(cmd[0]).name.lower()
    if is_python_executable_name(cmd[0]):
        return True, cmd[1:]

    # Recognise `uv run ...` and `poetry run ...` Python environment runners.
    if first_base in _PYTHON_WRAPPER_NAMES and len(cmd) >= 2 and cmd[1] == "run":
        for idx in range(2, len(cmd)):
            if is_python_executable_name(cmd[idx]):
                return True, cmd[idx + 1 :]
            if not cmd[idx].startswith("-"):
                break
        return True, []

    return False, []


def detect_isolated_python_flags(python_args: Sequence[str]) -> tuple[str, ...]:
    """Inspect Python interpreter options before -c/-m/script for -I, -E, or -S (including combined -IS)."""
    found: list[str] = []

    def _record(flag: str) -> None:
        if flag not in found:
            found.append(flag)

    i = 0
    n = len(python_args)
    while i < n:
        tok = python_args[i]
        if tok == "--" or tok == "-" or not tok.startswith("-"):
            break

        if tok == "--check-hash-based-pycs":
            i += 2
            continue
        if tok.startswith("--"):
            i += 1
            continue

        # Short option or combined short option cluster (e.g. -I, -IS, -uE, -X, -m, -c)
        chars = tok[1:]
        stop_scanning = False
        consumed_next = False
        for pos, ch in enumerate(chars):
            if ch in ISOLATED_FLAG_CHARS:
                _record(f"-{ch}")
            elif ch in {"X", "W"}:
                # -X and -W consume either the remainder of this token or the next argv element.
                if pos == len(chars) - 1:
                    consumed_next = True
                break
            elif ch in {"c", "m"}:
                # -c <code...> and -m <module...> terminate Python interpreter options; remaining args belong to target.
                stop_scanning = True
                break

        if stop_scanning:
            break
        i += 2 if consumed_next else 1

    return tuple(found)


def inspect_command_compatibility(
    command: Sequence[str],
    env: Mapping[str, str] | None = None,
) -> CompatCheckResult:
    """REQ-1.5: Check target command & env before launch for isolated mode, PYTHONSAFEPATH, or non-Python binaries.

    Note: PYTHONNOUSERSITE is compatible because Guardian injects via PYTHONPATH rather than user-site.
    PYTHONSAFEPATH (Python 3.11+) omits the script directory from sys.path[0] while keeping PYTHONPATH active.
    """
    is_python, py_args = extract_python_argv(command)
    isolated = detect_isolated_python_flags(py_args) if is_python else ()

    safepath_note: str | None = None
    if env is not None and str(env.get("PYTHONSAFEPATH") or "").strip():
        safepath_note = (
            "[Agent Guardian] Note: PYTHONSAFEPATH is set; Guardian PYTHONPATH bootstrap remains supported."
        )

    unsupported_reason: str | None = None
    if isolated:
        flags_display = ", ".join(isolated)
        unsupported_reason = f"isolated interpreter mode ({flags_display}): bootstrap cannot load"

    return CompatCheckResult(
        is_python_interpreter=is_python,
        isolated_flags=isolated,
        unsupported_reason=unsupported_reason,
        safepath_note=safepath_note,
    )


def detect_unsupported_transports(modules: Mapping[str, Any] | None = None) -> list[str]:
    """REQ-1.5: Lightweight O(1) sys.modules check for known unhooked HTTP/RPC transport libraries.

    Reports:
    - aiohttp
    - urllib3 (only when imported directly without requests)
    - pycurl
    - curl_cffi
    - grpc (grpc / grpcio)
    """
    mods = sys.modules if modules is None else modules
    detected: list[str] = []

    if mods.get("aiohttp") is not None:
        detected.append("aiohttp")
    if mods.get("urllib3") is not None and mods.get("requests") is None:
        detected.append("urllib3")
    if mods.get("pycurl") is not None:
        detected.append("pycurl")
    if mods.get("curl_cffi") is not None:
        detected.append("curl_cffi")
    if mods.get("grpc") is not None or mods.get("grpcio") is not None:
        detected.append("grpc")

    return detected


def format_unsupported_mode_line(reason: str) -> str:
    """Format the standardized REQ-1.5 unsupported-mode diagnostic line."""
    return f"[Agent Guardian] Unsupported: {reason}"


def format_unsupported_transports_warning(transports: Sequence[str]) -> str:
    """Format a warning listing unsupported custom transports detected in the worker (REQ-1.5)."""
    joined = ", ".join(transports)
    return (
        f"[Agent Guardian] Warning: unsupported transport(s) detected: {joined} "
        "(traffic over custom transports is not supervised)"
    )
