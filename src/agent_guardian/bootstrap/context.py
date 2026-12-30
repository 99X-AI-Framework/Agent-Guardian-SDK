"""ContextVar-based correlation, step tracking, and canonical ownership across sync and async execution.

Supports the 4-layer execution chain: node -> tool -> sdk -> http.
SRS references: REQ-2.2, REQ-2.3, REQ-2.4, REQ-2.6, REQ-3.1, REQ-3.4.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Iterator


OWNER_NODE = "node"
OWNER_TOOL = "tool"
OWNER_SDK = "sdk"
OWNER_HTTP = "http"

current_correlation_id: ContextVar[str | None] = ContextVar(
    "current_correlation_id",
    default=None,
)

current_step_id: ContextVar[str | None] = ContextVar(
    "current_step_id",
    default=None,
)

current_owner: ContextVar[str | None] = ContextVar(
    "current_owner",
    default=None,
)

current_graph_run_id: ContextVar[str | None] = ContextVar(
    "current_graph_run_id",
    default=None,
)

current_node_correlation_id: ContextVar[str | None] = ContextVar(
    "current_node_correlation_id",
    default=None,
)

current_node_name: ContextVar[str | None] = ContextVar(
    "current_node_name",
    default=None,
)

current_tool_correlation_id: ContextVar[str | None] = ContextVar(
    "current_tool_correlation_id",
    default=None,
)

current_tool_name: ContextVar[str | None] = ContextVar(
    "current_tool_name",
    default=None,
)

current_tool_operation_class: ContextVar[str | None] = ContextVar(
    "current_tool_operation_class",
    default=None,
)

current_tool_operation_id: ContextVar[str | None] = ContextVar(
    "current_tool_operation_id",
    default=None,
)

current_sdk_correlation_id: ContextVar[str | None] = ContextVar(
    "current_sdk_correlation_id",
    default=None,
)

current_sdk_step_id: ContextVar[str | None] = ContextVar(
    "current_sdk_step_id",
    default=None,
)


def _safe_reset(var: ContextVar[Any], token: Token[Any]) -> None:
    """Reset a ContextVar token safely even if an async generator closes in a different Context."""
    try:
        var.reset(token)
    except ValueError:
        pass


def get_current_correlation_id() -> str | None:
    """Return the active enclosing correlation_id (SDK, tool, or node), or None if at top level."""
    return current_correlation_id.get()


def get_current_step_id() -> str | None:
    """Return the active parent step_id, or None if at top level."""
    return current_step_id.get()


def get_current_owner() -> str | None:
    """Return the active request/tool owner ('sdk', 'tool', or None)."""
    return current_owner.get()


def get_current_graph_run_id() -> str | None:
    """Return the active LangGraph graph_run_id, or None when outside a graph run."""
    return current_graph_run_id.get()


def get_current_node_correlation_id() -> str | None:
    """Return the active LangGraph node correlation_id, or None when outside a node."""
    return current_node_correlation_id.get()


def get_current_node_name() -> str | None:
    """Return the active LangGraph node name, or None when outside a node."""
    return current_node_name.get()


def get_current_sdk_correlation_id() -> str | None:
    """Return the active SDK request correlation_id, or None when outside sdk_request_context."""
    return current_sdk_correlation_id.get()


def get_current_tool_name() -> str | None:
    """Return the active enclosing tool name, or None when outside tool_context."""
    return current_tool_name.get()


def get_current_tool_operation_class() -> str | None:
    """Return the active enclosing tool operation class, or None when outside tool_context."""
    return current_tool_operation_class.get()


def get_current_tool_operation_id() -> str | None:
    """Return the active enclosing tool operation_id, or None when outside tool_context."""
    return current_tool_operation_id.get()


def in_node_context() -> bool:
    """Return True when executing inside an active LangGraph node_context block."""
    return current_node_correlation_id.get() is not None


def in_tool_context() -> bool:
    """Return True when executing inside an active tool_context block."""
    return current_tool_correlation_id.get() is not None


def in_sdk_context() -> bool:
    """Return True when executing inside an active sdk_request_context block."""
    return current_sdk_correlation_id.get() is not None


def is_canonical_owner(layer: str | None = None) -> bool:
    """Return whether *layer* is the canonical owner of the current logical operation (REQ-2.2, REQ-2.4).

    Note: A LangGraph node_context is a graph execution container (parent correlation scope), NOT a
    tool or protocol owner, so direct tool, SDK, or HTTP calls inside a node remain canonical owners
    while inheriting the node's correlation_id as parent_correlation_id.
    """
    if layer == OWNER_SDK:
        return current_sdk_correlation_id.get() is None
    if layer == OWNER_TOOL:
        return current_tool_correlation_id.get() is None
    return current_sdk_correlation_id.get() is None and current_tool_correlation_id.get() is None


@contextmanager
def graph_run_context(graph_run_id: str | None) -> Iterator[str | None]:
    """Bind graph_run_id for the duration of a LangGraph Pregel execution (REQ-3.1)."""
    token_graph = current_graph_run_id.set(graph_run_id)
    try:
        yield graph_run_id
    finally:
        _safe_reset(current_graph_run_id, token_graph)


@contextmanager
def node_context(
    correlation_id: str | None,
    step_id: str | None = None,
    *,
    node_name: str | None = None,
) -> Iterator[tuple[str | None, str | None]]:
    """Bind node correlation_id and step_id as parent scope for tools, SDKs, and HTTP calls (REQ-3.1)."""
    token_corr = current_correlation_id.set(correlation_id)
    token_step = current_step_id.set(step_id)
    token_node_corr = current_node_correlation_id.set(correlation_id)
    token_node_name = current_node_name.set(node_name)
    try:
        yield correlation_id, step_id
    finally:
        _safe_reset(current_node_name, token_node_name)
        _safe_reset(current_node_correlation_id, token_node_corr)
        _safe_reset(current_step_id, token_step)
        _safe_reset(current_correlation_id, token_corr)


@contextmanager
def tool_context(
    correlation_id: str | None,
    step_id: str | None = None,
    *,
    tool_name: str | None = None,
    operation_class: str | None = None,
    operation_id: str | None = None,
) -> Iterator[tuple[str | None, str | None]]:
    """Bind correlation_id, step_id, tool metadata, and owner='tool' for the duration of a tool execution."""
    token_corr = current_correlation_id.set(correlation_id)
    token_step = current_step_id.set(step_id)
    token_tool_corr = current_tool_correlation_id.set(correlation_id)
    token_tool_name = current_tool_name.set(tool_name)
    token_tool_op_class = current_tool_operation_class.set(operation_class)
    token_tool_op_id = current_tool_operation_id.set(operation_id)
    next_owner = OWNER_TOOL if correlation_id is not None else current_owner.get()
    token_owner = current_owner.set(next_owner)
    try:
        yield correlation_id, step_id
    finally:
        _safe_reset(current_owner, token_owner)
        _safe_reset(current_tool_operation_id, token_tool_op_id)
        _safe_reset(current_tool_operation_class, token_tool_op_class)
        _safe_reset(current_tool_name, token_tool_name)
        _safe_reset(current_tool_correlation_id, token_tool_corr)
        _safe_reset(current_step_id, token_step)
        _safe_reset(current_correlation_id, token_corr)


@contextmanager
def sdk_request_context(
    correlation_id: str | None,
    step_id: str | None = None,
) -> Iterator[tuple[str | None, str | None]]:
    """Bind correlation_id, step_id, and owner='sdk' for a provider SDK request (REQ-2.2, REQ-2.3)."""
    token_corr = current_correlation_id.set(correlation_id)
    token_step = current_step_id.set(step_id)
    token_sdk_corr = current_sdk_correlation_id.set(correlation_id)
    token_sdk_step = current_sdk_step_id.set(step_id)
    next_owner = OWNER_SDK if correlation_id is not None else current_owner.get()
    token_owner = current_owner.set(next_owner)
    try:
        yield correlation_id, step_id
    finally:
        _safe_reset(current_owner, token_owner)
        _safe_reset(current_sdk_step_id, token_sdk_step)
        _safe_reset(current_sdk_correlation_id, token_sdk_corr)
        _safe_reset(current_step_id, token_step)
        _safe_reset(current_correlation_id, token_corr)
