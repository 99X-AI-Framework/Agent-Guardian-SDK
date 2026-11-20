"""ContextVar-based correlation and step tracking across sync and async execution."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator


current_correlation_id: ContextVar[str | None] = ContextVar(
    "current_correlation_id",
    default=None,
)

current_step_id: ContextVar[str | None] = ContextVar(
    "current_step_id",
    default=None,
)


def get_current_correlation_id() -> str | None:
    """Return the active tool correlation_id, or None if at top level."""
    return current_correlation_id.get()


def get_current_step_id() -> str | None:
    """Return the active parent step_id, or None if at top level."""
    return current_step_id.get()


def in_tool_context() -> bool:
    """Return True when executing inside an active tool_context block."""
    return current_correlation_id.get() is not None


@contextmanager
def tool_context(
    correlation_id: str | None,
    step_id: str | None = None,
) -> Iterator[tuple[str | None, str | None]]:
    """Bind correlation_id and step_id for the duration of a tool execution."""
    token_corr = current_correlation_id.set(correlation_id)
    token_step = current_step_id.set(step_id)
    try:
        yield correlation_id, step_id
    finally:
        current_correlation_id.reset(token_corr)
        current_step_id.reset(token_step)
