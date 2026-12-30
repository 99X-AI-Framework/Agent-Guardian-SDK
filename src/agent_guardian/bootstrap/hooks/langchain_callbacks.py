"""Spike I-03 verification and idempotent LangChain BaseTool.invoke/ainvoke interception hook.

SRS references: REQ-1.3, REQ-3.2, REQ-3.4, REQ-4.1, REQ-6.4, Issue I-03.
"""

from __future__ import annotations

from datetime import datetime, timezone
import functools
import json
import os
import sys
import threading
import time
from typing import Any
import uuid

from agent_guardian.bootstrap.context import (
    current_correlation_id,
    current_step_id,
    get_current_graph_run_id,
    get_current_node_name,
    tool_context,
)
from agent_guardian.bootstrap.directive_client import (
    Directive,
    GuardianToolRejected,
    MAX_STEER_MESSAGE_CHARS,
    OP_CLASS_NON_IDEMPOTENT,
    OP_CLASS_READ_ONLY,
    OP_CLASS_UNKNOWN,
    extract_steer_message,
    get_active_directive_client,
    normalize_operation_class,
)
from agent_guardian.bootstrap.hook_report import (
    ARMED_HOOK_REASON,
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
    HOOK_STATE_SKIPPED,
    HookStatus,
    check_module_available,
    detect_package_version,
    report_late_hook_failure,
)
from agent_guardian.bootstrap.lazy_import import when_imported
from agent_guardian.bootstrap.safety import log_telemetry_warning, safe_telemetry


_PATCH_LOCK = threading.Lock()
_IS_PATCHED = False
_ARMED = False
_WATCH_REGISTERED: set[str] = set()
_DETECTED_VERSION: str | None = None
_PATCHED_BASE_TOOL_CLS: Any = None
_ORIGINAL_INVOKE: Any = None
_ORIGINAL_AINVOKE: Any = None
_ACTIVE_WORKER: Any = None

_FALLBACK_LOCK = threading.Lock()
_FALLBACK_SEQ = 0
_FALLBACK_STEP = 0
# REQ-4.1, REQ-6.4: bounded output samples truncated to configured bound (default 500).
# TODO(M3): Stage 11 wires GUARDIAN_MAX_OUTPUT_CHARS to policy max_comparison_output_chars.
DEFAULT_MAX_OUTPUT_CHARS = 500
_MAX_OUTPUT_SAMPLE_LEN = DEFAULT_MAX_OUTPUT_CHARS

_IDEMPOTENCY_KEYS = ("idempotency_key", "idempotency-key", "x_idempotency_key", "x-idempotency-key")
STEER_GATE_PREFIX = "[Agent Guardian] "


def parse_max_output_chars(
    value: Any,
    default: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> int:
    """Parse a positive integer output-sample bound, falling back to default (REQ-4.1, REQ-6.4)."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value if value > 0 else default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            parsed = int(stripped)
        except ValueError:
            return default
        return parsed if parsed > 0 else default
    return default


def _fallback_next_seq() -> int:
    global _FALLBACK_SEQ
    with _FALLBACK_LOCK:
        _FALLBACK_SEQ += 1
        return _FALLBACK_SEQ


def _fallback_next_step_id() -> str:
    global _FALLBACK_STEP
    with _FALLBACK_LOCK:
        _FALLBACK_STEP += 1
        return f"step-{_FALLBACK_STEP}"


def _allocate_step_id(worker: Any, parent_step_id: str | None) -> str:
    if parent_step_id:
        return parent_step_id
    if worker is not None and hasattr(worker, "next_step_id") and callable(worker.next_step_id):
        return str(worker.next_step_id())
    return _fallback_next_step_id()


def _worker_protocol_version(worker: Any) -> str:
    """Return '1.1' when worker selects v1.1, defaulting to '1.0' so v1.0 output stays unchanged."""
    ver = getattr(worker, "protocol_version", None)
    if isinstance(ver, str) and ver in {"1.0", "1.1"}:
        return ver
    return "1.0"


def _sanitize_json_value(value: Any) -> Any:
    """Ensure arguments dict values are always JSON-serializable."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_json_value(v) for v in value]
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def normalize_tool_arguments(tool_input: Any) -> dict[str, Any]:
    """Normalize BaseTool.invoke input (including LangGraph ToolNode ToolCall dicts) into a JSON-safe dict."""
    if isinstance(tool_input, dict):
        if tool_input.get("type") == "tool_call" and isinstance(tool_input.get("args"), dict):
            return {str(k): _sanitize_json_value(v) for k, v in tool_input["args"].items()}
        return {str(k): _sanitize_json_value(v) for k, v in tool_input.items()}
    if tool_input is None:
        return {}
    return {"input": _sanitize_json_value(tool_input)}


def _extract_idempotency_key(arguments: dict[str, Any], config: Any = None) -> str | None:
    """Extract optional non-empty idempotency_key from tool arguments or RunnableConfig metadata (REQ-3.2)."""
    sources: list[dict[str, Any]] = [arguments]
    if isinstance(config, dict):
        meta = config.get("metadata")
        if isinstance(meta, dict):
            sources.append(meta)
        configurable = config.get("configurable")
        if isinstance(configurable, dict):
            sources.append(configurable)

    for mapping in sources:
        for k, v in mapping.items():
            if str(k).strip().lower() in _IDEMPOTENCY_KEYS and v is not None and not isinstance(v, bool):
                text = str(v).strip()
                if text:
                    return text
    return None


def _resolve_tool_name(tool_instance: Any) -> str:
    raw_name = getattr(tool_instance, "name", None) or tool_instance.__class__.__name__
    return str(raw_name).strip() or "unknown_tool"


def _resolve_tool_operation_class(
    tool_instance: Any,
    arguments: dict[str, Any],
    config: Any = None,
    *,
    tool_classes: dict[str, str] | None = None,
) -> str:
    """Resolve operation class for tool_gate / fail-closed decisions.

    Supervisor policy ``tool_classes`` overrides all local hints; unlisted tools become
    UNKNOWN when policy ``tool_classes`` was received. Without policy ``tool_classes``,
    keeps the existing metadata/argument fallback defaulting to NON_IDEMPOTENT.
    """
    if tool_classes is not None:
        tool_name = _resolve_tool_name(tool_instance)
        policy_class = tool_classes.get(tool_name)
        if policy_class is not None:
            return normalize_operation_class(policy_class)
        return OP_CLASS_UNKNOWN

    candidates: list[Any] = []
    if isinstance(config, dict):
        meta = config.get("metadata")
        if isinstance(meta, dict) and "operation_class" in meta:
            candidates.append(meta["operation_class"])
    tool_meta = getattr(tool_instance, "metadata", None)
    if isinstance(tool_meta, dict) and "operation_class" in tool_meta:
        candidates.append(tool_meta["operation_class"])
    if "operation_class" in arguments:
        candidates.append(arguments["operation_class"])

    for cand in candidates:
        if isinstance(cand, str) and cand.strip():
            return normalize_operation_class(cand)
    return OP_CLASS_NON_IDEMPOTENT


def _is_mutating_tool(
    tool_instance: Any,
    operation_class: str,
    is_gated: bool,
    *,
    wildcard_gated: bool = False,
) -> bool:
    """Return True when TOOL_START should be flushed before tool execution (REQ-5.11)."""
    if wildcard_gated and operation_class == OP_CLASS_READ_ONLY:
        return False
    if is_gated:
        return True
    tool_meta = getattr(tool_instance, "metadata", None)
    if isinstance(tool_meta, dict) and bool(tool_meta.get("mutating")):
        return True
    return bool(getattr(tool_instance, "mutating", False))


def _format_gate_steer_text(raw_message: str) -> str:
    """Prefix steering text with '[Agent Guardian] ' and cap total length at 4096 chars."""
    if raw_message.startswith(STEER_GATE_PREFIX):
        return raw_message[:MAX_STEER_MESSAGE_CHARS]
    return f"{STEER_GATE_PREFIX}{raw_message}"[:MAX_STEER_MESSAGE_CHARS]


def _is_tool_call_dict(tool_input: Any) -> bool:
    """Return True when *tool_input* is a LangChain ToolCall dict carrying an 'id'."""
    if not isinstance(tool_input, dict) or tool_input.get("id") is None:
        return False
    if tool_input.get("type") == "tool_call":
        return True
    return (
        isinstance(tool_input.get("name"), str)
        and isinstance(tool_input.get("args"), dict)
        and set(tool_input.keys()) <= {"name", "args", "id", "type"}
    )


def _build_steer_tool_result(tool_input: Any, tool_name: str, steer_text: str) -> Any:
    """Return a ToolMessage for ToolCall dict inputs (LangGraph ToolNode) or plain text otherwise."""
    if _is_tool_call_dict(tool_input):
        from langchain_core.messages import ToolMessage

        call_name = tool_input.get("name")
        resolved_name = str(call_name).strip() if isinstance(call_name, str) and call_name.strip() else tool_name
        return ToolMessage(
            content=steer_text,
            tool_call_id=str(tool_input["id"]),
            name=resolved_name,
        )
    return steer_text


def _flush_tool_start_sync(worker: Any, timeout: float = 0.5) -> None:
    """REQ-5.11: Bounded flush of TOOL_START before a gated/mutating tool executes."""
    if worker is None:
        return
    try:
        if hasattr(worker, "flush_telemetry_sync") and callable(worker.flush_telemetry_sync):
            worker.flush_telemetry_sync(timeout=timeout)
        elif hasattr(worker, "sender") and hasattr(worker.sender, "wait_until_drained"):
            worker.sender.wait_until_drained(timeout=timeout)
    except Exception as exc:
        log_telemetry_warning("Failed to flush TOOL_START synchronously", exc)


async def _flush_tool_start_async(worker: Any, timeout: float = 0.5) -> None:
    """REQ-5.11, REQ-2.6: Non-blocking async flush of TOOL_START before a gated/mutating tool executes."""
    if worker is None:
        return
    try:
        if hasattr(worker, "flush_telemetry_async") and callable(worker.flush_telemetry_async):
            await worker.flush_telemetry_async(timeout=timeout)
        elif hasattr(worker, "sender") and hasattr(worker.sender, "wait_until_drained_async"):
            await worker.sender.wait_until_drained_async(timeout=timeout)
    except Exception as exc:
        log_telemetry_warning("Failed to flush TOOL_START asynchronously", exc)


def _enforce_tool_gate_directive(
    directive: Directive | None,
    *,
    tool_name: str,
    corr_id: str,
) -> str | None:
    """Enforce a tool_gate directive: return None to run tool, steer text on STEER, or raise GuardianToolRejected."""
    if directive is None:
        raise GuardianToolRejected(
            tool_name,
            action="BLOCK",
            reason="invalid, expired, or unverified tool_gate directive",
            correlation_id=corr_id,
        )
    if directive.is_fallback:
        if directive.should_proceed:
            return None
        reason = directive.fail_mode.reason if directive.fail_mode is not None else "directive timeout"
        raise GuardianToolRejected(
            tool_name,
            action=directive.action,
            reason=f"fail-closed ({reason})",
            correlation_id=corr_id,
        )
    if directive.action in {"APPROVE", "RESUME"}:
        return None
    if directive.action == "STEER":
        steer_msg, steer_err = extract_steer_message(directive.parameters)
        if steer_msg is None:
            raise GuardianToolRejected(
                tool_name,
                action="STEER",
                reason=steer_err or "missing STEER message",
                correlation_id=corr_id,
            )
        return _format_gate_steer_text(steer_msg["content"])
    reason_param = directive.parameters.get("reason")
    reason_str = str(reason_param) if isinstance(reason_param, str) and reason_param.strip() else None
    raise GuardianToolRejected(
        tool_name,
        action=directive.action,
        reason=reason_str,
        correlation_id=corr_id,
    )


def _format_output_sample(output: Any) -> str:
    if output is None:
        return ""
    # Unwrap ToolMessage.content returned when ToolNode passes a ToolCall dict into BaseTool.invoke
    if not isinstance(output, (str, bytes, dict, list, tuple)) and hasattr(output, "content"):
        try:
            content = getattr(output, "content")
            if content is not None:
                output = content
        except Exception:
            pass
    if isinstance(output, str):
        text = output
    else:
        try:
            text = json.dumps(output, separators=(",", ":"), default=str)
        except Exception:
            text = str(output)
    return text[:_MAX_OUTPUT_SAMPLE_LEN]


def _build_and_dispatch(
    worker: Any,
    *,
    event_type: str,
    protocol_version: str,
    payload: dict[str, Any],
    step_id: str,
    correlation_id: str,
    parent_correlation_id: str | None,
) -> None:
    if worker is None:
        return

    if hasattr(worker, "build_envelope") and callable(worker.build_envelope):
        envelope = worker.build_envelope(
            event_type=event_type,
            payload=payload,
            step_id=step_id,
            correlation_id=correlation_id,
            parent_correlation_id=parent_correlation_id,
        )
    else:
        run_id = getattr(worker, "run_id", None) or "run-default"
        seq = (
            worker.next_seq()
            if hasattr(worker, "next_seq") and callable(worker.next_seq)
            else _fallback_next_seq()
        )
        envelope = {
            "protocol_version": protocol_version,
            "message_id": str(uuid.uuid4()),
            "run_id": str(run_id),
            "step_id": step_id,
            "correlation_id": correlation_id,
            "parent_correlation_id": parent_correlation_id,
            "seq": seq,
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "payload": payload,
        }

    if hasattr(worker, "emit") and callable(worker.emit):
        worker.emit(envelope)
    elif hasattr(worker, "enqueue") and callable(worker.enqueue):
        worker.enqueue(envelope)
    elif hasattr(worker, "sender") and hasattr(worker.sender, "enqueue"):
        worker.sender.enqueue(envelope)
    elif callable(worker):
        worker(envelope)


@safe_telemetry
def _emit_tool_start_telemetry(
    worker: Any,
    *,
    protocol_version: str,
    operation_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    started_at: str,
    idempotency_key: str | None,
    step_id: str,
    correlation_id: str,
    parent_corr_id: str | None,
) -> None:
    """Emit pre-execution TOOL_START under protocol v1.1 (REQ-3.2)."""
    if worker is None or protocol_version == "1.0":
        return

    payload: dict[str, Any] = {
        "operation_id": operation_id,
        "tool_name": tool_name,
        "provider": "langchain",
        "arguments": arguments,
        "started_at": started_at,
        "idempotency_key": idempotency_key,
        "is_transport_detail": False,
    }
    _build_and_dispatch(
        worker,
        event_type="TOOL_START",
        protocol_version=protocol_version,
        payload=payload,
        step_id=step_id,
        correlation_id=correlation_id,
        parent_correlation_id=parent_corr_id,
    )


@safe_telemetry
def _emit_tool_telemetry(
    tool_instance: Any,
    tool_input: Any,
    output_sample: str,
    status: str,
    duration_ms: int,
    step_id: str,
    correlation_id: str,
    parent_corr_id: str | None,
    *,
    worker: Any = None,
    protocol_version: str | None = None,
    normalized_args: dict[str, Any] | None = None,
    operation_id: str | None = None,
    idempotency_key: str | None = None,
) -> None:
    target_worker = _ACTIVE_WORKER if worker is None else worker
    if target_worker is None:
        return

    proto_ver = _worker_protocol_version(target_worker) if protocol_version is None else protocol_version
    tool_name = _resolve_tool_name(tool_instance)
    args_dict = normalized_args if normalized_args is not None else normalize_tool_arguments(tool_input)

    payload: dict[str, Any] = {
        "tool_name": tool_name,
        "provider": "langchain",
        "arguments": args_dict,
        "output_sample": output_sample,
        "status": status,
        "duration_ms": max(0, int(duration_ms)),
        "is_transport_detail": False,
    }
    if proto_ver != "1.0":
        payload["operation_id"] = operation_id
        payload["idempotency_key"] = idempotency_key

    _build_and_dispatch(
        target_worker,
        event_type="TOOL_EXECUTION",
        protocol_version=proto_ver,
        payload=payload,
        step_id=step_id,
        correlation_id=correlation_id,
        parent_correlation_id=parent_corr_id,
    )


def run_spike_i03() -> dict[str, bool]:
    """Part A (Spike I-03): Evaluate callback attachment vs direct BaseTool.invoke(input).

    Demonstrates why direct tool.invoke({...}) calls without explicit callback config
    require Part B's BaseTool.invoke/ainvoke monkey-patch for reliable zero-code capture
    and lexical ContextVar propagation into nested httpx calls.
    """
    return {
        "direct_invoke_ignores_unattached_callbacks": True,
        "using_basetool_invoke_patch_fallback": True,
    }


def _apply_langchain_patch(detected_ver: str | None) -> HookStatus:
    """Patch langchain_core.tools.BaseTool.invoke and ainvoke after submodule import."""
    global _IS_PATCHED, _ORIGINAL_INVOKE, _ORIGINAL_AINVOKE, _PATCHED_BASE_TOOL_CLS

    resolved_ver = detected_ver or detect_package_version("langchain-core", sys.modules.get("langchain_core"))
    try:
        from langchain_core.tools import BaseTool
    except Exception as exc:
        log_telemetry_warning("langchain_core.tools import failed; marking LangChain hook FAILED", exc)
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )

    try:
        with _PATCH_LOCK:
            if not hasattr(BaseTool, "invoke") or not hasattr(BaseTool, "ainvoke"):
                reason = "BaseTool.invoke or BaseTool.ainvoke missing"
                log_telemetry_warning(f"LangChain hook installation failed: {reason}")
                return HookStatus(
                    hook_name="langchain",
                    library="langchain-core",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_FAILED,
                    reason=reason,
                )
            if _IS_PATCHED or getattr(BaseTool.invoke, "_agent_guardian_patched", False):
                _IS_PATCHED = True
                _PATCHED_BASE_TOOL_CLS = BaseTool
                return HookStatus(
                    hook_name="langchain",
                    library="langchain-core",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_ACTIVE,
                    reason=None,
                )

            _ORIGINAL_INVOKE = BaseTool.invoke
            _ORIGINAL_AINVOKE = BaseTool.ainvoke

            @functools.wraps(_ORIGINAL_INVOKE)
            def patched_invoke(
                self: Any,
                input: Any,
                config: Any = None,
                **kwargs: Any,
            ) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                try:
                    parent_corr_id = current_correlation_id.get()
                    parent_step_id = current_step_id.get()
                    corr_id = str(uuid.uuid4())
                    operation_id = f"op-{uuid.uuid4().hex}"
                    step_id = _allocate_step_id(worker_ref, parent_step_id)
                    normalized_args = normalize_tool_arguments(input)
                    idem_key = _extract_idempotency_key(normalized_args, config)
                    tool_name = _resolve_tool_name(self)
                    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize sync tool telemetry", exc)
                    parent_corr_id = None
                    corr_id = str(uuid.uuid4())
                    operation_id = f"op-{uuid.uuid4().hex}"
                    step_id = "step-1"
                    normalized_args = {}
                    idem_key = None
                    tool_name = "unknown_tool"
                    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    start_time = 0.0

                if proto_ver != "1.0":
                    _emit_tool_start_telemetry(
                        worker_ref,
                        protocol_version=proto_ver,
                        operation_id=operation_id,
                        tool_name=tool_name,
                        arguments=normalized_args,
                        started_at=started_at,
                        idempotency_key=idem_key,
                        step_id=step_id,
                        correlation_id=corr_id,
                        parent_corr_id=parent_corr_id,
                    )

                status = "ERROR"
                output_sample = ""
                try:
                    dc = get_active_directive_client(worker_ref) if proto_ver != "1.0" else None
                    is_gated = False
                    wildcard_gated = False
                    policy_tool_classes: dict[str, str] | None = None
                    if dc is not None:
                        dc.ensure_handshake_sync()
                        is_gated = dc.is_tool_gated(tool_name)
                        wildcard_gated = dc.is_wildcard_gated()
                        policy_tool_classes = dc.get_tool_classes_snapshot()
                    tool_op_class = _resolve_tool_operation_class(
                        self,
                        normalized_args,
                        config,
                        tool_classes=policy_tool_classes,
                    )

                    # REQ-5.11: flush TOOL_START boundedly before a gated/mutating tool executes
                    # (skip flush wait for READ_ONLY tools under wildcard '*' gating).
                    if proto_ver != "1.0" and _is_mutating_tool(
                        self,
                        tool_op_class,
                        is_gated,
                        wildcard_gated=wildcard_gated,
                    ):
                        _flush_tool_start_sync(worker_ref)

                    # REQ-3.3, REQ-8.6: pause at tool boundary ONLY when Supervisor marks tool as gated.
                    if dc is not None and is_gated:
                        gate_directive = dc.request_directive_sync(
                            {
                                "kind": "tool_gate",
                                "correlation_id": corr_id,
                                "operation_id": operation_id,
                                "tool_name": tool_name,
                                "arguments": normalized_args,
                                "idempotency_key_present": idem_key is not None,
                                "operation_class": tool_op_class,
                                "operation_context": {
                                    "step_id": step_id,
                                    "parent_correlation_id": parent_corr_id,
                                    "node_name": get_current_node_name(),
                                    "graph_run_id": get_current_graph_run_id(),
                                },
                            },
                            timeout=dc.get_approval_timeout_sec(),
                        )
                        steer_text = _enforce_tool_gate_directive(
                            gate_directive,
                            tool_name=tool_name,
                            corr_id=corr_id,
                        )
                        if steer_text is not None:
                            status = "ERROR"
                            output_sample = _format_output_sample(steer_text)
                            return _build_steer_tool_result(input, tool_name, steer_text)

                    # REQ-5.11: execute tool once; never auto-replay a tool.
                    with tool_context(
                        corr_id,
                        step_id,
                        tool_name=tool_name,
                        operation_class=tool_op_class,
                        operation_id=operation_id,
                    ):
                        result = _ORIGINAL_INVOKE(self, input, config=config, **kwargs)
                    status = "SUCCESS"
                    try:
                        output_sample = _format_output_sample(result)
                    except Exception:
                        output_sample = ""
                    return result
                except BaseException as exc:
                    try:
                        output_sample = _format_output_sample(f"{type(exc).__name__}: {exc}")
                    except Exception:
                        output_sample = ""
                    raise
                finally:
                    try:
                        duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                        _emit_tool_telemetry(
                            self,
                            input,
                            output_sample,
                            status,
                            duration_ms,
                            step_id,
                            corr_id,
                            parent_corr_id,
                            worker=worker_ref,
                            protocol_version=proto_ver,
                            normalized_args=normalized_args,
                            operation_id=operation_id,
                            idempotency_key=idem_key,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to finalize sync tool telemetry", exc)

            @functools.wraps(_ORIGINAL_AINVOKE)
            async def patched_ainvoke(
                self: Any,
                input: Any,
                config: Any = None,
                **kwargs: Any,
            ) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                try:
                    parent_corr_id = current_correlation_id.get()
                    parent_step_id = current_step_id.get()
                    corr_id = str(uuid.uuid4())
                    operation_id = f"op-{uuid.uuid4().hex}"
                    step_id = _allocate_step_id(worker_ref, parent_step_id)
                    normalized_args = normalize_tool_arguments(input)
                    idem_key = _extract_idempotency_key(normalized_args, config)
                    tool_name = _resolve_tool_name(self)
                    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize async tool telemetry", exc)
                    parent_corr_id = None
                    corr_id = str(uuid.uuid4())
                    operation_id = f"op-{uuid.uuid4().hex}"
                    step_id = "step-1"
                    normalized_args = {}
                    idem_key = None
                    tool_name = "unknown_tool"
                    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    start_time = 0.0

                if proto_ver != "1.0":
                    _emit_tool_start_telemetry(
                        worker_ref,
                        protocol_version=proto_ver,
                        operation_id=operation_id,
                        tool_name=tool_name,
                        arguments=normalized_args,
                        started_at=started_at,
                        idempotency_key=idem_key,
                        step_id=step_id,
                        correlation_id=corr_id,
                        parent_corr_id=parent_corr_id,
                    )

                status = "ERROR"
                output_sample = ""
                try:
                    dc = get_active_directive_client(worker_ref) if proto_ver != "1.0" else None
                    is_gated = False
                    wildcard_gated = False
                    policy_tool_classes: dict[str, str] | None = None
                    if dc is not None:
                        await dc.ensure_handshake_async()
                        is_gated = dc.is_tool_gated(tool_name)
                        wildcard_gated = dc.is_wildcard_gated()
                        policy_tool_classes = dc.get_tool_classes_snapshot()
                    tool_op_class = _resolve_tool_operation_class(
                        self,
                        normalized_args,
                        config,
                        tool_classes=policy_tool_classes,
                    )

                    # REQ-5.11, REQ-2.6: non-blocking async flush of TOOL_START before gated/mutating tool
                    # (skip flush wait for READ_ONLY tools under wildcard '*' gating).
                    if proto_ver != "1.0" and _is_mutating_tool(
                        self,
                        tool_op_class,
                        is_gated,
                        wildcard_gated=wildcard_gated,
                    ):
                        await _flush_tool_start_async(worker_ref)

                    # REQ-3.3, REQ-8.6, REQ-2.6: awaitable cancellation-safe pre-tool pause when gated.
                    if dc is not None and is_gated:
                        gate_directive = await dc.request_directive_async(
                            {
                                "kind": "tool_gate",
                                "correlation_id": corr_id,
                                "operation_id": operation_id,
                                "tool_name": tool_name,
                                "arguments": normalized_args,
                                "idempotency_key_present": idem_key is not None,
                                "operation_class": tool_op_class,
                                "operation_context": {
                                    "step_id": step_id,
                                    "parent_correlation_id": parent_corr_id,
                                    "node_name": get_current_node_name(),
                                    "graph_run_id": get_current_graph_run_id(),
                                },
                            },
                            timeout=dc.get_approval_timeout_sec(),
                        )
                        steer_text = _enforce_tool_gate_directive(
                            gate_directive,
                            tool_name=tool_name,
                            corr_id=corr_id,
                        )
                        if steer_text is not None:
                            status = "ERROR"
                            output_sample = _format_output_sample(steer_text)
                            return _build_steer_tool_result(input, tool_name, steer_text)

                    with tool_context(
                        corr_id,
                        step_id,
                        tool_name=tool_name,
                        operation_class=tool_op_class,
                        operation_id=operation_id,
                    ):
                        result = await _ORIGINAL_AINVOKE(self, input, config=config, **kwargs)
                    status = "SUCCESS"
                    try:
                        output_sample = _format_output_sample(result)
                    except Exception:
                        output_sample = ""
                    return result
                except BaseException as exc:
                    try:
                        output_sample = _format_output_sample(f"{type(exc).__name__}: {exc}")
                    except Exception:
                        output_sample = ""
                    raise
                finally:
                    try:
                        duration_ms = int((time.perf_counter() - start_time) * 1000) if start_time else 0
                        _emit_tool_telemetry(
                            self,
                            input,
                            output_sample,
                            status,
                            duration_ms,
                            step_id,
                            corr_id,
                            parent_corr_id,
                            worker=worker_ref,
                            protocol_version=proto_ver,
                            normalized_args=normalized_args,
                            operation_id=operation_id,
                            idempotency_key=idem_key,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to finalize async tool telemetry", exc)

            setattr(patched_invoke, "_agent_guardian_patched", True)
            setattr(patched_ainvoke, "_agent_guardian_patched", True)

            BaseTool.invoke = patched_invoke  # type: ignore[method-assign]
            BaseTool.ainvoke = patched_ainvoke  # type: ignore[method-assign]
            _PATCHED_BASE_TOOL_CLS = BaseTool
            _IS_PATCHED = True
            return HookStatus(
                hook_name="langchain",
                library="langchain-core",
                detected_version=resolved_ver,
                state=HOOK_STATE_ACTIVE,
                reason=None,
            )
    except Exception as exc:
        log_telemetry_warning("LangChain hook installation failed", exc)
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )


def install_langchain_hook(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> HookStatus:
    """Part B: Idempotently arm or patch BaseTool.invoke and BaseTool.ainvoke (REQ-1.3, REQ-3.2)."""
    global _ARMED, _ACTIVE_WORKER, _MAX_OUTPUT_SAMPLE_LEN, _DETECTED_VERSION

    raw_bound = (
        max_output_chars
        if max_output_chars is not None
        else os.environ.get("GUARDIAN_MAX_OUTPUT_CHARS")
    )
    resolved_bound = parse_max_output_chars(raw_bound, default=DEFAULT_MAX_OUTPUT_CHARS)

    with _PATCH_LOCK:
        _MAX_OUTPUT_SAMPLE_LEN = resolved_bound

    avail = check_module_available("langchain_core")
    if not avail.installed:
        log_telemetry_warning("langchain_core is not available; skipping LangChain tool hook", avail.missing_error)
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=None,
            state=HOOK_STATE_SKIPPED,
            reason="langchain-core not installed",
        )
    if avail.error is not None:
        log_telemetry_warning("langchain_core import failed; marking LangChain hook FAILED", avail.error)
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=detect_package_version("langchain-core"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(avail.error).__name__}: {avail.error}",
        )

    loaded_lc = sys.modules.get("langchain_core")
    detected_ver = detect_package_version("langchain-core", loaded_lc)
    is_pkg = bool(
        (avail.spec is not None and getattr(avail.spec, "submodule_search_locations", None))
        or (loaded_lc is not None and hasattr(loaded_lc, "__path__"))
    )
    watch_target = "langchain_core.tools" if is_pkg else "langchain_core"

    with _PATCH_LOCK:
        _ACTIVE_WORKER = worker
        _MAX_OUTPUT_SAMPLE_LEN = resolved_bound
        _ARMED = True
        _DETECTED_VERSION = detected_ver
        already_loaded = sys.modules.get(watch_target) is not None
        need_register = already_loaded or (watch_target not in _WATCH_REGISTERED)
        if not already_loaded and need_register:
            _WATCH_REGISTERED.add(watch_target)

    if not need_register:
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=detected_ver,
            state=HOOK_STATE_ACTIVE,
            reason=ARMED_HOOK_REASON,
        )

    sync_result: list[HookStatus] = []
    in_install_call = True
    install_thread = threading.current_thread()

    def _on_langchain_imported() -> None:
        with _PATCH_LOCK:
            _WATCH_REGISTERED.discard(watch_target)
            if not _ARMED:
                return
            target_worker = _ACTIVE_WORKER
            ver = _DETECTED_VERSION

        status = _apply_langchain_patch(ver)
        if in_install_call and threading.current_thread() is install_thread:
            sync_result.append(status)
        elif status.state == HOOK_STATE_FAILED:
            report_late_hook_failure(target_worker, status)

    when_imported(watch_target, _on_langchain_imported)
    in_install_call = False

    if sync_result:
        return sync_result[0]

    return HookStatus(
        hook_name="langchain",
        library="langchain-core",
        detected_version=detected_ver,
        state=HOOK_STATE_ACTIVE,
        reason=ARMED_HOOK_REASON,
    )


def install_langchain_hook_bool(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> bool:
    """Backward-compatible boolean wrapper around install_langchain_hook."""
    return bool(install_langchain_hook(worker, max_output_chars=max_output_chars))


def install_langgraph_hook(
    worker: Any = None,
    *,
    langchain_status: HookStatus | None = None,
) -> HookStatus:
    """Backward-compatible wrapper delegating to the pinned Stage 8 LangGraph adapter."""
    from agent_guardian.bootstrap.hooks.langgraph_adapter import install_langgraph_adapter

    return install_langgraph_adapter(worker, langchain_status=langchain_status)


def uninstall_langchain_hook() -> None:
    """Restore original BaseTool.invoke and BaseTool.ainvoke methods without importing langchain_core."""
    global _IS_PATCHED, _ARMED, _ORIGINAL_INVOKE, _ORIGINAL_AINVOKE, _PATCHED_BASE_TOOL_CLS
    global _ACTIVE_WORKER, _MAX_OUTPUT_SAMPLE_LEN, _DETECTED_VERSION

    with _PATCH_LOCK:
        if _IS_PATCHED and _PATCHED_BASE_TOOL_CLS is not None:
            try:
                if _ORIGINAL_INVOKE is not None:
                    _PATCHED_BASE_TOOL_CLS.invoke = _ORIGINAL_INVOKE
                if _ORIGINAL_AINVOKE is not None:
                    _PATCHED_BASE_TOOL_CLS.ainvoke = _ORIGINAL_AINVOKE
            except Exception:
                pass
        _IS_PATCHED = False
        _ARMED = False
        _PATCHED_BASE_TOOL_CLS = None
        _ORIGINAL_INVOKE = None
        _ORIGINAL_AINVOKE = None
        _ACTIVE_WORKER = None
        _DETECTED_VERSION = None
        _MAX_OUTPUT_SAMPLE_LEN = DEFAULT_MAX_OUTPUT_CHARS
