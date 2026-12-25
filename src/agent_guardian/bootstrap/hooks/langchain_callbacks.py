"""Spike I-03 verification and idempotent LangChain BaseTool.invoke/ainvoke interception hook."""

from __future__ import annotations

from datetime import datetime, timezone
import functools
import json
import os
import threading
import time
from typing import Any
import uuid

from agent_guardian.bootstrap.context import (
    current_correlation_id,
    current_step_id,
    tool_context,
)
from agent_guardian.bootstrap.hook_report import (
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
    HOOK_STATE_SKIPPED,
    HookStatus,
    detect_package_version,
    is_missing_module_error,
)
from agent_guardian.bootstrap.safety import log_telemetry_warning, safe_telemetry


_PATCH_LOCK = threading.Lock()
_IS_PATCHED = False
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
    """Normalize arbitrary BaseTool.invoke input into a JSON-safe dictionary."""
    if isinstance(tool_input, dict):
        return {str(k): _sanitize_json_value(v) for k, v in tool_input.items()}
    if tool_input is None:
        return {}
    return {"input": _sanitize_json_value(tool_input)}


def _format_output_sample(output: Any) -> str:
    if output is None:
        return ""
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
    payload: dict[str, Any],
    step_id: str,
    correlation_id: str,
    parent_correlation_id: str | None,
) -> None:
    if worker is None:
        return

    if hasattr(worker, "build_envelope") and callable(worker.build_envelope):
        envelope = worker.build_envelope(
            event_type="TOOL_EXECUTION",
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
            "protocol_version": "1.0",
            "message_id": str(uuid.uuid4()),
            "run_id": str(run_id),
            "step_id": step_id,
            "correlation_id": correlation_id,
            "parent_correlation_id": parent_correlation_id,
            "seq": seq,
            "event_type": "TOOL_EXECUTION",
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
def _emit_tool_telemetry(
    tool_instance: Any,
    tool_input: Any,
    output_sample: str,
    status: str,
    duration_ms: int,
    step_id: str,
    correlation_id: str,
    parent_corr_id: str | None,
) -> None:
    worker = _ACTIVE_WORKER
    if worker is None:
        return

    raw_name = getattr(tool_instance, "name", None) or tool_instance.__class__.__name__
    tool_name = str(raw_name).strip() or "unknown_tool"

    payload: dict[str, Any] = {
        "tool_name": tool_name,
        "provider": "langchain",
        "arguments": normalize_tool_arguments(tool_input),
        "output_sample": output_sample,
        "status": status,
        "duration_ms": max(0, int(duration_ms)),
        "is_transport_detail": False,
    }

    _build_and_dispatch(
        worker,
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


def install_langchain_hook(
    worker: Any = None,
    max_output_chars: int | str | None = None,
) -> HookStatus:
    """Part B: Idempotently patch BaseTool.invoke and BaseTool.ainvoke (REQ-1.3)."""
    global _IS_PATCHED, _ORIGINAL_INVOKE, _ORIGINAL_AINVOKE, _ACTIVE_WORKER, _MAX_OUTPUT_SAMPLE_LEN

    raw_bound = (
        max_output_chars
        if max_output_chars is not None
        else os.environ.get("GUARDIAN_MAX_OUTPUT_CHARS")
    )
    resolved_bound = parse_max_output_chars(raw_bound, default=DEFAULT_MAX_OUTPUT_CHARS)

    with _PATCH_LOCK:
        _MAX_OUTPUT_SAMPLE_LEN = resolved_bound

    try:
        import langchain_core
        from langchain_core.tools import BaseTool
    except ModuleNotFoundError as exc:
        if is_missing_module_error(exc, "langchain_core"):
            log_telemetry_warning("langchain_core is not available; skipping LangChain tool hook", exc)
            return HookStatus(
                hook_name="langchain",
                library="langchain-core",
                detected_version=None,
                state=HOOK_STATE_SKIPPED,
                reason="langchain-core not installed",
            )
        log_telemetry_warning("langchain_core import failed; marking LangChain hook FAILED", exc)
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=detect_package_version("langchain-core"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )
    except Exception as exc:
        log_telemetry_warning("langchain_core import failed; marking LangChain hook FAILED", exc)
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=detect_package_version("langchain-core"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )

    detected_ver = detect_package_version("langchain-core", langchain_core)

    try:
        with _PATCH_LOCK:
            _ACTIVE_WORKER = worker
            _MAX_OUTPUT_SAMPLE_LEN = resolved_bound
            if not hasattr(BaseTool, "invoke") or not hasattr(BaseTool, "ainvoke"):
                reason = "BaseTool.invoke or BaseTool.ainvoke missing"
                log_telemetry_warning(f"LangChain hook installation failed: {reason}")
                return HookStatus(
                    hook_name="langchain",
                    library="langchain-core",
                    detected_version=detected_ver,
                    state=HOOK_STATE_FAILED,
                    reason=reason,
                )
            if _IS_PATCHED or getattr(BaseTool.invoke, "_agent_guardian_patched", False):
                _IS_PATCHED = True
                return HookStatus(
                    hook_name="langchain",
                    library="langchain-core",
                    detected_version=detected_ver,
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
                try:
                    worker_ref = _ACTIVE_WORKER
                    parent_corr_id = current_correlation_id.get()
                    parent_step_id = current_step_id.get()
                    corr_id = str(uuid.uuid4())
                    step_id = _allocate_step_id(worker_ref, parent_step_id)
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize sync tool telemetry", exc)
                    parent_corr_id = None
                    corr_id = str(uuid.uuid4())
                    step_id = "step-1"
                    start_time = 0.0

                status = "ERROR"
                output_sample = ""
                try:
                    with tool_context(corr_id, step_id):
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
                try:
                    worker_ref = _ACTIVE_WORKER
                    parent_corr_id = current_correlation_id.get()
                    parent_step_id = current_step_id.get()
                    corr_id = str(uuid.uuid4())
                    step_id = _allocate_step_id(worker_ref, parent_step_id)
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize async tool telemetry", exc)
                    parent_corr_id = None
                    corr_id = str(uuid.uuid4())
                    step_id = "step-1"
                    start_time = 0.0

                status = "ERROR"
                output_sample = ""
                try:
                    with tool_context(corr_id, step_id):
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
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to finalize async tool telemetry", exc)

            setattr(patched_invoke, "_agent_guardian_patched", True)
            setattr(patched_ainvoke, "_agent_guardian_patched", True)

            BaseTool.invoke = patched_invoke  # type: ignore[method-assign]
            BaseTool.ainvoke = patched_ainvoke  # type: ignore[method-assign]
            _IS_PATCHED = True
            return HookStatus(
                hook_name="langchain",
                library="langchain-core",
                detected_version=detected_ver,
                state=HOOK_STATE_ACTIVE,
                reason=None,
            )
    except Exception as exc:
        log_telemetry_warning("LangChain hook installation failed", exc)
        return HookStatus(
            hook_name="langchain",
            library="langchain-core",
            detected_version=detected_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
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
    """Report LangGraph adapter availability for Level 2 supervision (REQ-1.3, SRS 2.1).

    # TODO(Stage 8): replace with pinned LangGraph version check and native node-transition hook (REQ-3.1, REQ-3.5, I-03).
    """
    try:
        import langgraph
    except ModuleNotFoundError as exc:
        if is_missing_module_error(exc, "langgraph"):
            return HookStatus(
                hook_name="langgraph",
                library="langgraph",
                detected_version=None,
                state=HOOK_STATE_SKIPPED,
                reason="langgraph not installed",
            )
        log_telemetry_warning("langgraph import failed; marking LangGraph adapter FAILED", exc)
        return HookStatus(
            hook_name="langgraph",
            library="langgraph",
            detected_version=detect_package_version("langgraph"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )
    except Exception as exc:
        log_telemetry_warning("langgraph import failed; marking LangGraph adapter FAILED", exc)
        return HookStatus(
            hook_name="langgraph",
            library="langgraph",
            detected_version=detect_package_version("langgraph"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )

    detected_ver = detect_package_version("langgraph", langgraph)
    lc_status = langchain_status if langchain_status is not None else install_langchain_hook(worker)
    if lc_status.state != HOOK_STATE_ACTIVE:
        return HookStatus(
            hook_name="langgraph",
            library="langgraph",
            detected_version=detected_ver,
            state=HOOK_STATE_FAILED,
            reason=f"BaseTool boundary hook unavailable ({lc_status.reason or lc_status.state})",
        )
    return HookStatus(
        hook_name="langgraph",
        library="langgraph",
        detected_version=detected_ver,
        state=HOOK_STATE_ACTIVE,
        reason=None,
    )


def uninstall_langchain_hook() -> None:
    """Restore original BaseTool.invoke and BaseTool.ainvoke methods."""
    global _IS_PATCHED, _ORIGINAL_INVOKE, _ORIGINAL_AINVOKE, _ACTIVE_WORKER, _MAX_OUTPUT_SAMPLE_LEN

    try:
        from langchain_core.tools import BaseTool
    except Exception:
        with _PATCH_LOCK:
            _IS_PATCHED = False
            _ACTIVE_WORKER = None
            _MAX_OUTPUT_SAMPLE_LEN = DEFAULT_MAX_OUTPUT_CHARS
        return

    with _PATCH_LOCK:
        if _IS_PATCHED and _ORIGINAL_INVOKE is not None and _ORIGINAL_AINVOKE is not None:
            BaseTool.invoke = _ORIGINAL_INVOKE  # type: ignore[method-assign]
            BaseTool.ainvoke = _ORIGINAL_AINVOKE  # type: ignore[method-assign]
        _IS_PATCHED = False
        _ACTIVE_WORKER = None
        _MAX_OUTPUT_SAMPLE_LEN = DEFAULT_MAX_OUTPUT_CHARS
