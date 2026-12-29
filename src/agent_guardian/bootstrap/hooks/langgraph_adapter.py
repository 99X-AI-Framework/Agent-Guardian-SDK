"""Pinned LangGraph adapter capturing graph/node transitions and ContextVar parent scopes.

SRS references: REQ-1.3, REQ-1.4, REQ-3.1, REQ-3.2, REQ-3.4, REQ-3.5, REQ-6.5, REQ-9.4, Issue I-03.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import hashlib
import json
import re
import sys
import threading
import time
from typing import Any, Iterator
import uuid

from agent_guardian.bootstrap.context import (
    current_correlation_id,
    current_graph_run_id,
    graph_run_context,
    node_context,
)
from agent_guardian.bootstrap.directive_client import GuardianToolRejected
from agent_guardian.bootstrap.hook_report import (
    ARMED_HOOK_REASON,
    HOOK_STATE_ACTIVE,
    HOOK_STATE_FAILED,
    HOOK_STATE_SKIPPED,
    HOOK_STATE_UNSUPPORTED,
    LANGGRAPH_HOOK_NAME,
    HookStatus,
    check_module_available,
    detect_package_version,
    report_late_hook_failure,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import install_langchain_hook
from agent_guardian.bootstrap.lazy_import import when_imported
from agent_guardian.bootstrap.safety import log_telemetry_warning, safe_telemetry


SUPPORTED_LANGGRAPH_MIN = (1, 0, 0)
SUPPORTED_LANGGRAPH_MAX_EXCLUSIVE = (2, 0, 0)
SUPPORTED_LANGGRAPH = ">=1.0.0,<2.0.0"

_VERSION_COMPONENT_RE = re.compile(r"^(\d+)")

_PATCH_LOCK = threading.Lock()
_IS_PATCHED = False
_ARMED = False
_WATCH_REGISTERED: set[str] = set()
_DETECTED_VERSION: str | None = None
_ACTIVE_WORKER: Any = None
_PATCHED_PREGEL_CLS: Any = None
_PATCHED_RUNNER_MOD: Any = None
_PATCHED_RETRY_MOD: Any = None
_ORIGINAL_STREAM: Any = None
_ORIGINAL_ASTREAM: Any = None
_ORIGINAL_RUNNER_SYNC: Any = None
_ORIGINAL_RUNNER_ASYNC: Any = None
_ORIGINAL_RETRY_SYNC: Any = None
_ORIGINAL_RETRY_ASYNC: Any = None

_FALLBACK_LOCK = threading.Lock()
_FALLBACK_SEQ = 0
_FALLBACK_STEP = 0


@dataclass
class _GraphRunTracker:
    """Mutable per-graph-invocation tracker for final state_hash and interrupt detection (REQ-9.4)."""

    graph_run_id: str
    started_monotonic: float
    last_state_hash: str | None
    thread_id: str | None
    checkpoint_id: str | None
    interrupted: bool = False


_current_graph_tracker: ContextVar[_GraphRunTracker | None] = ContextVar(
    "_current_graph_tracker",
    default=None,
)


@contextmanager
def _graph_tracker_context(tracker: _GraphRunTracker | None) -> Iterator[_GraphRunTracker | None]:
    token = _current_graph_tracker.set(tracker)
    try:
        yield tracker
    finally:
        try:
            _current_graph_tracker.reset(token)
        except ValueError:
            pass


def parse_version_tuple(raw_version: str | None) -> tuple[int, int, int] | None:
    """Parse 'X.Y.Z' (including pre/post suffixes) into an integer 3-tuple."""
    if not isinstance(raw_version, str) or not raw_version.strip():
        return None
    parts = raw_version.strip().split(".")
    nums: list[int] = []
    for part in parts[:3]:
        match = _VERSION_COMPONENT_RE.match(part.strip())
        if match is None:
            break
        nums.append(int(match.group(1)))
    if not nums:
        return None
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def is_supported_langgraph_version(raw_version: str | None) -> bool:
    """Return True when *raw_version* satisfies SUPPORTED_LANGGRAPH (>=1.0.0,<2.0.0) (REQ-3.5)."""
    parsed = parse_version_tuple(raw_version)
    if parsed is None:
        return False
    return SUPPORTED_LANGGRAPH_MIN <= parsed < SUPPORTED_LANGGRAPH_MAX_EXCLUSIVE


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


def _allocate_node_step_id(worker: Any) -> str:
    if worker is not None and hasattr(worker, "next_step_id") and callable(worker.next_step_id):
        return str(worker.next_step_id())
    return _fallback_next_step_id()


def _worker_protocol_version(worker: Any) -> str:
    ver = getattr(worker, "protocol_version", None)
    if isinstance(ver, str) and ver in {"1.0", "1.1"}:
        return ver
    return "1.1"


def _summarize_state_for_hash(value: Any, _depth: int = 0) -> Any:
    """Build an in-memory structural summary of graph state for SHA-256 hashing (never emitted raw)."""
    if _depth > 6:
        return type(value).__name__
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            str(k): _summarize_state_for_hash(v, _depth + 1)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_summarize_state_for_hash(item, _depth + 1) for item in value]
    if isinstance(value, set):
        return sorted(str(_summarize_state_for_hash(item, _depth + 1)) for item in value)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return _summarize_state_for_hash(value.model_dump(), _depth + 1)
        except Exception:
            pass
    if hasattr(value, "content") and hasattr(value, "type"):
        # LangChain BaseMessage summary (type, name, tool_call_id, content, tool_calls)
        return {
            "__msg_type__": str(getattr(value, "type", "")),
            "name": getattr(value, "name", None),
            "tool_call_id": getattr(value, "tool_call_id", None),
            "content": _summarize_state_for_hash(getattr(value, "content", None), _depth + 1),
            "tool_calls": _summarize_state_for_hash(getattr(value, "tool_calls", None), _depth + 1),
        }
    return str(value)


def compute_state_hash(state: Any) -> str:
    """Return a 64-char SHA-256 hex digest of the summarized graph state without storing raw state."""
    summary = _summarize_state_for_hash(state)
    encoded = json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def compute_post_node_state_hash(input_state: Any, writes: Any) -> str:
    """Merge non-routing Pregel channel writes onto input_state to detect state progress (REQ-6.5)."""
    try:
        write_items = list(writes) if writes is not None else []
    except Exception:
        write_items = []

    if not write_items:
        return compute_state_hash(input_state)

    if isinstance(input_state, dict):
        merged = dict(input_state)
        mutated = False
        for entry in write_items:
            if not isinstance(entry, tuple) or len(entry) < 2:
                continue
            chan, val = entry[0], entry[1]
            if not isinstance(chan, str):
                continue
            if chan == "__root__":
                if isinstance(val, dict):
                    merged = dict(val)
                    mutated = True
                else:
                    return compute_state_hash(val)
            elif not chan.startswith(("branch:", "__")):
                merged[chan] = val
                mutated = True
        return compute_state_hash(merged if mutated else input_state)

    user_writes = [
        (str(entry[0]), entry[1])
        for entry in write_items
        if isinstance(entry, tuple)
        and len(entry) >= 2
        and isinstance(entry[0], str)
        and (entry[0] == "__root__" or not entry[0].startswith(("branch:", "__")))
    ]
    if not user_writes:
        return compute_state_hash(input_state)
    return compute_state_hash({"input": input_state, "writes": user_writes})


def _extract_config_ids(config: Any) -> tuple[str | None, str | None]:
    """Extract optional (thread_id, checkpoint_id) strings from a LangGraph RunnableConfig."""
    if not isinstance(config, dict):
        return None, None
    configurable = config.get("configurable")
    if not isinstance(configurable, dict):
        return None, None
    raw_tid = configurable.get("thread_id")
    raw_cid = configurable.get("checkpoint_id")
    thread_id = str(raw_tid).strip() if raw_tid is not None and str(raw_tid).strip() else None
    checkpoint_id = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else None
    return thread_id, checkpoint_id


def _chunk_has_interrupt(chunk: Any) -> bool:
    """Detect Pregel interrupt stream chunks so paused runs never emit false graph_end (REQ-9.4)."""
    if isinstance(chunk, dict):
        if "__interrupt__" in chunk or bool(chunk.get("interrupts")):
            return True
    elif isinstance(chunk, tuple) and len(chunk) >= 2:
        tail = chunk[-1]
        if isinstance(tail, dict) and "__interrupt__" in tail:
            return True
    return False


def _is_graph_bubble_up(exc: BaseException) -> bool:
    """Return True for LangGraph control-flow bubble exceptions (GraphInterrupt / ParentCommand)."""
    for cls in type(exc).__mro__:
        if cls.__name__ in {"GraphBubbleUp", "GraphInterrupt", "ParentCommand"}:
            return True
    return False


def _build_and_dispatch(
    worker: Any,
    *,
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
            event_type="NODE_TRANSITION",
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
            "event_type": "NODE_TRANSITION",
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
def _emit_node_transition(
    worker: Any,
    *,
    protocol_version: str,
    graph_run_id: str,
    node_name: str | None,
    phase: str,
    state_hash: str | None,
    duration_ms: int | None,
    status: str | None,
    step_id: str,
    correlation_id: str,
    parent_corr_id: str | None,
    thread_id: str | None = None,
    checkpoint_id: str | None = None,
) -> None:
    if worker is None or protocol_version == "1.0":
        return

    payload: dict[str, Any] = {
        "graph_run_id": graph_run_id,
        "node_name": node_name,
        "phase": phase,
        "state_hash": state_hash,
        "duration_ms": max(0, int(duration_ms)) if duration_ms is not None else None,
        "status": status,
        "thread_id": thread_id,
        "checkpoint_id": checkpoint_id,
    }
    _build_and_dispatch(
        worker,
        protocol_version=protocol_version,
        payload=payload,
        step_id=step_id,
        correlation_id=correlation_id,
        parent_correlation_id=parent_corr_id,
    )


def _apply_langgraph_patch(detected_ver: str | None) -> HookStatus:
    """Patch LangGraph Pregel.stream/astream and _runner/_retry task runners after import."""
    global _IS_PATCHED, _PATCHED_PREGEL_CLS, _PATCHED_RUNNER_MOD, _PATCHED_RETRY_MOD
    global _ORIGINAL_STREAM, _ORIGINAL_ASTREAM
    global _ORIGINAL_RUNNER_SYNC, _ORIGINAL_RUNNER_ASYNC
    global _ORIGINAL_RETRY_SYNC, _ORIGINAL_RETRY_ASYNC

    resolved_ver = detected_ver or detect_package_version("langgraph", sys.modules.get("langgraph"))
    try:
        from langgraph.pregel import _retry, _runner
        from langgraph.pregel.main import Pregel
    except Exception as exc:
        log_telemetry_warning("LangGraph Pregel internal boundary import failed", exc)
        return HookStatus(
            hook_name=LANGGRAPH_HOOK_NAME,
            library="langgraph",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )

    try:
        with _PATCH_LOCK:
            if (
                not hasattr(Pregel, "stream")
                or not hasattr(Pregel, "astream")
                or not hasattr(_runner, "run_with_retry")
                or not hasattr(_runner, "arun_with_retry")
            ):
                reason = "Pregel stream/astream or _runner.run_with_retry missing"
                log_telemetry_warning(f"LangGraph adapter installation failed: {reason}")
                return HookStatus(
                    hook_name=LANGGRAPH_HOOK_NAME,
                    library="langgraph",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_FAILED,
                    reason=reason,
                )

            if _IS_PATCHED and getattr(Pregel.stream, "_agent_guardian_patched", False):
                return HookStatus(
                    hook_name=LANGGRAPH_HOOK_NAME,
                    library="langgraph",
                    detected_version=resolved_ver,
                    state=HOOK_STATE_ACTIVE,
                    reason=None,
                )

            orig_stream = Pregel.stream
            orig_astream = Pregel.astream
            orig_runner_sync = _runner.run_with_retry
            orig_runner_async = _runner.arun_with_retry
            orig_retry_sync = getattr(_retry, "run_with_retry", None)
            orig_retry_async = getattr(_retry, "arun_with_retry", None)

            @functools.wraps(orig_stream)
            def patched_stream(self: Any, input: Any, config: Any = None, *args: Any, **kwargs: Any) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                if worker_ref is None or proto_ver == "1.0":
                    yield from orig_stream(self, input, config, *args, **kwargs)
                    return

                try:
                    parent_corr_id = current_correlation_id.get()
                    graph_run_id = f"graph-{uuid.uuid4().hex[:12]}"
                    thread_id, checkpoint_id = _extract_config_ids(config)
                    init_hash = compute_state_hash(input)
                    tracker = _GraphRunTracker(
                        graph_run_id=graph_run_id,
                        started_monotonic=time.perf_counter(),
                        last_state_hash=init_hash,
                        thread_id=thread_id,
                        checkpoint_id=checkpoint_id,
                    )
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize sync LangGraph stream telemetry", exc)
                    yield from orig_stream(self, input, config, *args, **kwargs)
                    return

                completed_normally = False
                with graph_run_context(graph_run_id), _graph_tracker_context(tracker):
                    gen = orig_stream(self, input, config, *args, **kwargs)
                    try:
                        for chunk in gen:
                            try:
                                if _chunk_has_interrupt(chunk):
                                    tracker.interrupted = True
                            except Exception:
                                pass
                            yield chunk
                        completed_normally = True
                    finally:
                        if hasattr(gen, "close"):
                            try:
                                gen.close()
                            except Exception:
                                pass

                # REQ-9.4: record task/graph completion ONLY when LangGraph finished naturally without interrupt.
                if completed_normally and not tracker.interrupted:
                    try:
                        duration_ms = int((time.perf_counter() - tracker.started_monotonic) * 1000)
                        _emit_node_transition(
                            worker_ref,
                            protocol_version=proto_ver,
                            graph_run_id=graph_run_id,
                            node_name=None,
                            phase="graph_end",
                            state_hash=tracker.last_state_hash,
                            duration_ms=duration_ms,
                            status="SUCCESS",
                            step_id="step-0",
                            correlation_id=str(uuid.uuid4()),
                            parent_corr_id=parent_corr_id,
                            thread_id=tracker.thread_id,
                            checkpoint_id=tracker.checkpoint_id,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to emit sync LangGraph graph_end telemetry", exc)

            @functools.wraps(orig_astream)
            async def patched_astream(self: Any, input: Any, config: Any = None, *args: Any, **kwargs: Any) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                if worker_ref is None or proto_ver == "1.0":
                    async for chunk in orig_astream(self, input, config, *args, **kwargs):
                        yield chunk
                    return

                try:
                    parent_corr_id = current_correlation_id.get()
                    graph_run_id = f"graph-{uuid.uuid4().hex[:12]}"
                    thread_id, checkpoint_id = _extract_config_ids(config)
                    init_hash = compute_state_hash(input)
                    tracker = _GraphRunTracker(
                        graph_run_id=graph_run_id,
                        started_monotonic=time.perf_counter(),
                        last_state_hash=init_hash,
                        thread_id=thread_id,
                        checkpoint_id=checkpoint_id,
                    )
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize async LangGraph stream telemetry", exc)
                    async for chunk in orig_astream(self, input, config, *args, **kwargs):
                        yield chunk
                    return

                completed_normally = False
                with graph_run_context(graph_run_id), _graph_tracker_context(tracker):
                    agen = orig_astream(self, input, config, *args, **kwargs)
                    try:
                        async for chunk in agen:
                            try:
                                if _chunk_has_interrupt(chunk):
                                    tracker.interrupted = True
                            except Exception:
                                pass
                            yield chunk
                        completed_normally = True
                    finally:
                        if hasattr(agen, "aclose"):
                            try:
                                await agen.aclose()
                            except Exception:
                                pass

                if completed_normally and not tracker.interrupted:
                    try:
                        duration_ms = int((time.perf_counter() - tracker.started_monotonic) * 1000)
                        _emit_node_transition(
                            worker_ref,
                            protocol_version=proto_ver,
                            graph_run_id=graph_run_id,
                            node_name=None,
                            phase="graph_end",
                            state_hash=tracker.last_state_hash,
                            duration_ms=duration_ms,
                            status="SUCCESS",
                            step_id="step-0",
                            correlation_id=str(uuid.uuid4()),
                            parent_corr_id=parent_corr_id,
                            thread_id=tracker.thread_id,
                            checkpoint_id=tracker.checkpoint_id,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to emit async LangGraph graph_end telemetry", exc)

            @functools.wraps(orig_runner_sync)
            def patched_run_with_retry(task: Any, *args: Any, **kwargs: Any) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                raw_name = getattr(task, "name", None)
                node_name = str(raw_name) if raw_name is not None else ""
                if worker_ref is None or proto_ver == "1.0" or not node_name or node_name.startswith("__"):
                    return orig_runner_sync(task, *args, **kwargs)

                try:
                    parent_corr_id = current_correlation_id.get()
                    node_corr_id = str(uuid.uuid4())
                    node_step_id = _allocate_node_step_id(worker_ref)
                    graph_run_id = current_graph_run_id.get() or f"graph-{uuid.uuid4().hex[:12]}"
                    tracker = _current_graph_tracker.get()
                    task_config = getattr(task, "config", None)
                    thread_id, checkpoint_id = _extract_config_ids(task_config)
                    if tracker is not None:
                        thread_id = thread_id or tracker.thread_id
                        checkpoint_id = checkpoint_id or tracker.checkpoint_id
                    input_state = getattr(task, "input", None)
                    enter_hash = compute_state_hash(input_state)
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize sync LangGraph node telemetry", exc)
                    return orig_runner_sync(task, *args, **kwargs)

                _emit_node_transition(
                    worker_ref,
                    protocol_version=proto_ver,
                    graph_run_id=graph_run_id,
                    node_name=node_name,
                    phase="enter",
                    state_hash=enter_hash,
                    duration_ms=None,
                    status="IN_PROGRESS",
                    step_id=node_step_id,
                    correlation_id=node_corr_id,
                    parent_corr_id=parent_corr_id,
                    thread_id=thread_id,
                    checkpoint_id=checkpoint_id,
                )

                exit_status = "ERROR"
                exit_hash = enter_hash
                emit_exit = True
                try:
                    with node_context(node_corr_id, node_step_id, node_name=node_name):
                        result = orig_runner_sync(task, *args, **kwargs)
                    exit_status = "SUCCESS"
                    try:
                        exit_hash = compute_post_node_state_hash(input_state, getattr(task, "writes", None))
                        if tracker is not None:
                            tracker.last_state_hash = exit_hash
                    except Exception:
                        exit_hash = enter_hash
                    return result
                except BaseException as exc:
                    if _is_graph_bubble_up(exc):
                        if tracker is not None:
                            tracker.interrupted = True
                        exit_status = "SUCCESS"
                    else:
                        exit_status = "ERROR"
                    raise
                finally:
                    if emit_exit:
                        try:
                            duration_ms = int((time.perf_counter() - start_time) * 1000)
                            _emit_node_transition(
                                worker_ref,
                                protocol_version=proto_ver,
                                graph_run_id=graph_run_id,
                                node_name=node_name,
                                phase="exit",
                                state_hash=exit_hash,
                                duration_ms=duration_ms,
                                status=exit_status,
                                step_id=node_step_id,
                                correlation_id=node_corr_id,
                                parent_corr_id=parent_corr_id,
                                thread_id=thread_id,
                                checkpoint_id=checkpoint_id,
                            )
                        except Exception as exc:
                            log_telemetry_warning("Failed to finalize sync LangGraph node telemetry", exc)

            @functools.wraps(orig_runner_async)
            async def patched_arun_with_retry(task: Any, *args: Any, **kwargs: Any) -> Any:
                worker_ref = _ACTIVE_WORKER
                proto_ver = _worker_protocol_version(worker_ref)
                raw_name = getattr(task, "name", None)
                node_name = str(raw_name) if raw_name is not None else ""
                if worker_ref is None or proto_ver == "1.0" or not node_name or node_name.startswith("__"):
                    return await orig_runner_async(task, *args, **kwargs)

                try:
                    parent_corr_id = current_correlation_id.get()
                    node_corr_id = str(uuid.uuid4())
                    node_step_id = _allocate_node_step_id(worker_ref)
                    graph_run_id = current_graph_run_id.get() or f"graph-{uuid.uuid4().hex[:12]}"
                    tracker = _current_graph_tracker.get()
                    task_config = getattr(task, "config", None)
                    thread_id, checkpoint_id = _extract_config_ids(task_config)
                    if tracker is not None:
                        thread_id = thread_id or tracker.thread_id
                        checkpoint_id = checkpoint_id or tracker.checkpoint_id
                    input_state = getattr(task, "input", None)
                    enter_hash = compute_state_hash(input_state)
                    start_time = time.perf_counter()
                except Exception as exc:
                    log_telemetry_warning("Failed to initialize async LangGraph node telemetry", exc)
                    return await orig_runner_async(task, *args, **kwargs)

                _emit_node_transition(
                    worker_ref,
                    protocol_version=proto_ver,
                    graph_run_id=graph_run_id,
                    node_name=node_name,
                    phase="enter",
                    state_hash=enter_hash,
                    duration_ms=None,
                    status="IN_PROGRESS",
                    step_id=node_step_id,
                    correlation_id=node_corr_id,
                    parent_corr_id=parent_corr_id,
                    thread_id=thread_id,
                    checkpoint_id=checkpoint_id,
                )

                exit_status = "ERROR"
                exit_hash = enter_hash
                try:
                    with node_context(node_corr_id, node_step_id, node_name=node_name):
                        result = await orig_runner_async(task, *args, **kwargs)
                    exit_status = "SUCCESS"
                    try:
                        exit_hash = compute_post_node_state_hash(input_state, getattr(task, "writes", None))
                        if tracker is not None:
                            tracker.last_state_hash = exit_hash
                    except Exception:
                        exit_hash = enter_hash
                    return result
                except BaseException as exc:
                    if _is_graph_bubble_up(exc):
                        if tracker is not None:
                            tracker.interrupted = True
                        exit_status = "SUCCESS"
                    else:
                        exit_status = "ERROR"
                    raise
                finally:
                    try:
                        duration_ms = int((time.perf_counter() - start_time) * 1000)
                        _emit_node_transition(
                            worker_ref,
                            protocol_version=proto_ver,
                            graph_run_id=graph_run_id,
                            node_name=node_name,
                            phase="exit",
                            state_hash=exit_hash,
                            duration_ms=duration_ms,
                            status=exit_status,
                            step_id=node_step_id,
                            correlation_id=node_corr_id,
                            parent_corr_id=parent_corr_id,
                            thread_id=thread_id,
                            checkpoint_id=checkpoint_id,
                        )
                    except Exception as exc:
                        log_telemetry_warning("Failed to finalize async LangGraph node telemetry", exc)

            setattr(patched_stream, "_agent_guardian_patched", True)
            setattr(patched_astream, "_agent_guardian_patched", True)
            setattr(patched_run_with_retry, "_agent_guardian_patched", True)
            setattr(patched_arun_with_retry, "_agent_guardian_patched", True)

            Pregel.stream = patched_stream  # type: ignore[method-assign]
            Pregel.astream = patched_astream  # type: ignore[method-assign]
            _runner.run_with_retry = patched_run_with_retry
            _runner.arun_with_retry = patched_arun_with_retry
            if orig_retry_sync is not None:
                _retry.run_with_retry = patched_run_with_retry
            if orig_retry_async is not None:
                _retry.arun_with_retry = patched_arun_with_retry

            _PATCHED_PREGEL_CLS = Pregel
            _PATCHED_RUNNER_MOD = _runner
            _PATCHED_RETRY_MOD = _retry
            _ORIGINAL_STREAM = orig_stream
            _ORIGINAL_ASTREAM = orig_astream
            _ORIGINAL_RUNNER_SYNC = orig_runner_sync
            _ORIGINAL_RUNNER_ASYNC = orig_runner_async
            _ORIGINAL_RETRY_SYNC = orig_retry_sync
            _ORIGINAL_RETRY_ASYNC = orig_retry_async
            _IS_PATCHED = True
            return HookStatus(
                hook_name=LANGGRAPH_HOOK_NAME,
                library="langgraph",
                detected_version=resolved_ver,
                state=HOOK_STATE_ACTIVE,
                reason=None,
            )
    except Exception as exc:
        log_telemetry_warning("LangGraph adapter installation failed", exc)
        return HookStatus(
            hook_name=LANGGRAPH_HOOK_NAME,
            library="langgraph",
            detected_version=resolved_ver,
            state=HOOK_STATE_FAILED,
            reason=f"{type(exc).__name__}: {exc}",
        )


def install_langgraph_adapter(
    worker: Any = None,
    *,
    langchain_status: HookStatus | None = None,
) -> HookStatus:
    """Idempotently arm or install the pinned LangGraph v1.x Pregel node-transition adapter (REQ-3.1, REQ-3.5, I-03)."""
    global _ARMED, _ACTIVE_WORKER, _DETECTED_VERSION

    avail = check_module_available("langgraph")
    if not avail.installed:
        return HookStatus(
            hook_name=LANGGRAPH_HOOK_NAME,
            library="langgraph",
            detected_version=None,
            state=HOOK_STATE_SKIPPED,
            reason="langgraph not installed",
        )
    if avail.error is not None:
        log_telemetry_warning("langgraph import failed; marking LangGraph adapter FAILED", avail.error)
        return HookStatus(
            hook_name=LANGGRAPH_HOOK_NAME,
            library="langgraph",
            detected_version=detect_package_version("langgraph"),
            state=HOOK_STATE_FAILED,
            reason=f"{type(avail.error).__name__}: {avail.error}",
        )

    loaded_lg = sys.modules.get("langgraph")
    detected_ver = detect_package_version("langgraph", loaded_lg)
    if not is_supported_langgraph_version(detected_ver):
        reason = f"langgraph {detected_ver or 'unknown'} outside supported range {SUPPORTED_LANGGRAPH}"
        # REQ-3.5: explicitly state supported version range and warn on stderr when unsupported.
        log_telemetry_warning(
            f"Unsupported langgraph version {detected_ver!r}; supported version is {SUPPORTED_LANGGRAPH} (REQ-3.5)"
        )
        return HookStatus(
            hook_name=LANGGRAPH_HOOK_NAME,
            library="langgraph",
            detected_version=detected_ver,
            state=HOOK_STATE_UNSUPPORTED,
            reason=reason,
        )

    lc_status = langchain_status if langchain_status is not None else install_langchain_hook(worker)
    if lc_status.state != HOOK_STATE_ACTIVE:
        return HookStatus(
            hook_name=LANGGRAPH_HOOK_NAME,
            library="langgraph",
            detected_version=detected_ver,
            state=HOOK_STATE_FAILED,
            reason=f"BaseTool boundary hook unavailable ({lc_status.reason or lc_status.state})",
        )

    # langgraph can be a namespace package without a loader, so watch the exact Pregel submodule we patch.
    is_pkg = bool(
        (avail.spec is not None and getattr(avail.spec, "submodule_search_locations", None))
        or (loaded_lg is not None and hasattr(loaded_lg, "__path__"))
    )
    watch_target = "langgraph.pregel.main" if is_pkg else "langgraph"

    with _PATCH_LOCK:
        _ACTIVE_WORKER = worker
        _ARMED = True
        _DETECTED_VERSION = detected_ver
        already_loaded = sys.modules.get(watch_target) is not None
        need_register = already_loaded or (watch_target not in _WATCH_REGISTERED)
        if not already_loaded and need_register:
            _WATCH_REGISTERED.add(watch_target)

    if not need_register:
        return HookStatus(
            hook_name=LANGGRAPH_HOOK_NAME,
            library="langgraph",
            detected_version=detected_ver,
            state=HOOK_STATE_ACTIVE,
            reason=ARMED_HOOK_REASON,
        )

    sync_result: list[HookStatus] = []
    in_install_call = True
    install_thread = threading.current_thread()

    def _on_langgraph_imported() -> None:
        with _PATCH_LOCK:
            _WATCH_REGISTERED.discard(watch_target)
            if not _ARMED:
                return
            target_worker = _ACTIVE_WORKER
            ver = _DETECTED_VERSION

        status = _apply_langgraph_patch(ver)
        if in_install_call and threading.current_thread() is install_thread:
            sync_result.append(status)
        elif status.state == HOOK_STATE_FAILED:
            report_late_hook_failure(target_worker, status)

    when_imported(watch_target, _on_langgraph_imported)
    in_install_call = False

    if sync_result:
        return sync_result[0]

    return HookStatus(
        hook_name=LANGGRAPH_HOOK_NAME,
        library="langgraph",
        detected_version=detected_ver,
        state=HOOK_STATE_ACTIVE,
        reason=ARMED_HOOK_REASON,
    )


def install_langgraph_adapter_bool(
    worker: Any = None,
    *,
    langchain_status: HookStatus | None = None,
) -> bool:
    """Backward-compatible boolean wrapper around install_langgraph_adapter."""
    return bool(install_langgraph_adapter(worker, langchain_status=langchain_status))


def uninstall_langgraph_adapter() -> None:
    """Restore original LangGraph Pregel.stream/astream and _runner/_retry task runners."""
    global _IS_PATCHED, _ARMED, _ACTIVE_WORKER, _DETECTED_VERSION
    global _PATCHED_PREGEL_CLS, _PATCHED_RUNNER_MOD, _PATCHED_RETRY_MOD
    global _ORIGINAL_STREAM, _ORIGINAL_ASTREAM
    global _ORIGINAL_RUNNER_SYNC, _ORIGINAL_RUNNER_ASYNC
    global _ORIGINAL_RETRY_SYNC, _ORIGINAL_RETRY_ASYNC

    with _PATCH_LOCK:
        if _IS_PATCHED:
            try:
                if _PATCHED_PREGEL_CLS is not None:
                    if _ORIGINAL_STREAM is not None:
                        _PATCHED_PREGEL_CLS.stream = _ORIGINAL_STREAM
                    if _ORIGINAL_ASTREAM is not None:
                        _PATCHED_PREGEL_CLS.astream = _ORIGINAL_ASTREAM
                if _PATCHED_RUNNER_MOD is not None:
                    if _ORIGINAL_RUNNER_SYNC is not None:
                        _PATCHED_RUNNER_MOD.run_with_retry = _ORIGINAL_RUNNER_SYNC
                    if _ORIGINAL_RUNNER_ASYNC is not None:
                        _PATCHED_RUNNER_MOD.arun_with_retry = _ORIGINAL_RUNNER_ASYNC
                if _PATCHED_RETRY_MOD is not None:
                    if _ORIGINAL_RETRY_SYNC is not None:
                        _PATCHED_RETRY_MOD.run_with_retry = _ORIGINAL_RETRY_SYNC
                    if _ORIGINAL_RETRY_ASYNC is not None:
                        _PATCHED_RETRY_MOD.arun_with_retry = _ORIGINAL_RETRY_ASYNC
            except Exception:
                pass
        _IS_PATCHED = False
        _ARMED = False
        _ACTIVE_WORKER = None
        _DETECTED_VERSION = None
        _PATCHED_PREGEL_CLS = None
        _PATCHED_RUNNER_MOD = None
        _PATCHED_RETRY_MOD = None
        _ORIGINAL_STREAM = None
        _ORIGINAL_ASTREAM = None
        _ORIGINAL_RUNNER_SYNC = None
        _ORIGINAL_RUNNER_ASYNC = None
        _ORIGINAL_RETRY_SYNC = None
        _ORIGINAL_RETRY_ASYNC = None
