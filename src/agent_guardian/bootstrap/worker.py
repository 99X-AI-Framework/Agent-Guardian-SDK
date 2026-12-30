"""In-process Worker lifecycle controller for Agent Guardian telemetry."""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
import os
import threading
import time
from typing import Any, Sequence
import uuid

from agent_guardian.bootstrap.directive_client import (
    DEFAULT_DIRECTIVE_TIMEOUT_SEC,
    DirectiveClient,
    normalize_loss_policy,
    parse_directive_timeout,
)
from agent_guardian.bootstrap.hook_report import (
    PROTOCOL_V1_0_UNAVAILABLE_NOTE,
    BootstrapEvaluation,
    HookStatus,
    evaluate_hook_report,
)
from agent_guardian.bootstrap.safety import log_telemetry_warning, safe_telemetry
from agent_guardian.bootstrap.sender import (
    DEFAULT_CONNECT_TIMEOUT_SEC,
    Sender,
    parse_connect_timeout,
)
from agent_guardian.cli.compat_checks import detect_unsupported_transports
from agent_guardian.contract import DEFAULT_PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS


LIFECYCLE_EVENTS = {"RUN_START", "RUN_END", "HEARTBEAT", "BOOTSTRAP_STATUS"}


def resolve_protocol_version(raw_version: str | None) -> str:
    """Resolve worker protocol version from arg/env, defaulting to '1.0' (REQ-5.5, REQ-10.5)."""
    if raw_version is None or not str(raw_version).strip():
        return DEFAULT_PROTOCOL_VERSION
    candidate = str(raw_version).strip()
    if candidate in SUPPORTED_PROTOCOL_VERSIONS:
        return candidate
    log_telemetry_warning(
        f"Unsupported GUARDIAN_PROTOCOL_VERSION {candidate!r}; falling back to {DEFAULT_PROTOCOL_VERSION!r}"
    )
    return DEFAULT_PROTOCOL_VERSION


class Worker:
    """Owns monotonic seq/step_id counters, v1.0 envelope construction, and lifecycle events."""

    def __init__(
        self,
        port: int | None = None,
        run_id: str | None = None,
        *,
        heartbeat_interval: float = 5.0,
        connect_timeout: float | str | None = None,
        protocol_version: str | None = None,
        run_token: str | None = None,
        telemetry_auth: bool | str | None = None,
        directive_port: int | str | None = None,
        directive_timeout: float | str | None = None,
        supervisor_loss_policy: str | None = None,
        gated_tools: Sequence[str] | frozenset[str] | str | None = None,
        sender: Sender | None = None,
        directive_client: DirectiveClient | None = None,
    ) -> None:
        resolved_port = port if port is not None else os.environ.get("GUARDIAN_PORT")
        if resolved_port is None or str(resolved_port).strip() == "":
            raise ValueError("Worker requires 'port' argument or GUARDIAN_PORT environment variable")
        resolved_run_id = run_id if run_id is not None else os.environ.get("GUARDIAN_RUN_ID")
        if resolved_run_id is None or str(resolved_run_id).strip() == "":
            raise ValueError("Worker requires 'run_id' argument or GUARDIAN_RUN_ID environment variable")

        raw_connect_timeout = (
            connect_timeout
            if connect_timeout is not None
            else os.environ.get("GUARDIAN_CONNECT_TIMEOUT_SEC")
        )
        # REQ-5.5, REQ-10.5: select version from GUARDIAN_PROTOCOL_VERSION (default '1.0' until Stage 9 negotiation).
        raw_protocol_version = (
            protocol_version
            if protocol_version is not None
            else os.environ.get("GUARDIAN_PROTOCOL_VERSION")
        )
        self.port = int(resolved_port)
        self.run_id = str(resolved_run_id)
        self.heartbeat_interval = float(heartbeat_interval)
        self.protocol_version = resolve_protocol_version(raw_protocol_version)
        self.connect_timeout = parse_connect_timeout(
            raw_connect_timeout,
            default=DEFAULT_CONNECT_TIMEOUT_SEC,
        )
        resolved_token = run_token if run_token is not None else os.environ.get("GUARDIAN_RUN_TOKEN")
        raw_directive_port = (
            directive_port if directive_port is not None else os.environ.get("GUARDIAN_DIRECTIVE_PORT")
        )
        self.sender = (
            sender
            if sender is not None
            else Sender(
                port=self.port,
                connect_timeout=self.connect_timeout,
                protocol_version=self.protocol_version,
                run_id=self.run_id,
                token=resolved_token,
                telemetry_auth=telemetry_auth,
            )
        )
        if hasattr(self.sender, "set_protocol_version") and callable(self.sender.set_protocol_version):
            self.sender.set_protocol_version(self.protocol_version)

        has_explicit_directive_port = (
            raw_directive_port is not None and str(raw_directive_port).strip() != ""
        )
        resolved_dir_port = int(raw_directive_port) if has_explicit_directive_port else self.port
        self.directive_timeout = parse_directive_timeout(
            directive_timeout,
            default=DEFAULT_DIRECTIVE_TIMEOUT_SEC,
        )
        self.supervisor_loss_policy = normalize_loss_policy(supervisor_loss_policy)
        self.directive_client = (
            directive_client
            if directive_client is not None
            else DirectiveClient(
                port=resolved_dir_port,
                run_id=self.run_id,
                token=resolved_token,
                connect_timeout=self.connect_timeout,
                default_timeout=self.directive_timeout,
                supervisor_loss_policy=self.supervisor_loss_policy,
                gated_tools=gated_tools,
                on_version_negotiated=self.set_protocol_version,
                enabled=has_explicit_directive_port,
            )
        )

        self._counter_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._hook_status_lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._inflight_requests: dict[str, float] = {}
        self._seq = 0
        self._step = 0

        self._started = False
        self._shutdown_done = False
        self._exit_status = 0  # REQ-1.8: default normal exit status is 0 unless exit/exception hooks record otherwise
        self.hook_statuses: list[HookStatus] = []
        self._late_hook_updates: dict[str, HookStatus] = {}
        self._checkpointer_detected = False
        self.bootstrap_evaluation: BootstrapEvaluation | None = None
        self.bootstrap_report_note: str | None = None
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    def set_protocol_version(self, version: str) -> None:
        """Atomically align Worker, telemetry Sender, and DirectiveClient on negotiated version (REQ-5.5)."""
        resolved = resolve_protocol_version(version)
        with self._lifecycle_lock:
            self.protocol_version = resolved
            if hasattr(self.sender, "set_protocol_version") and callable(self.sender.set_protocol_version):
                self.sender.set_protocol_version(resolved)
            if self.directive_client is not None and self.directive_client.negotiated_version is None:
                self.directive_client.negotiated_version = resolved

    def record_exit_status(self, code: int) -> None:
        """Record the agent's intended process exit code for atexit RUN_END emission (REQ-1.8)."""
        with self._lifecycle_lock:
            self._exit_status = int(code)

    def track_inflight_start(
        self,
        correlation_id: str,
        started_monotonic: float | None = None,
    ) -> None:
        """Record an outbound request entering flight for hang diagnostics (SRS 3.2.2)."""
        ts = time.perf_counter() if started_monotonic is None else float(started_monotonic)
        with self._inflight_lock:
            self._inflight_requests[str(correlation_id)] = ts

    def track_inflight_end(self, correlation_id: str) -> None:
        """Remove an outbound request from the in-flight table on completion or error (SRS 3.2.2)."""
        with self._inflight_lock:
            self._inflight_requests.pop(str(correlation_id), None)

    def get_inflight_stats(self, now: float | None = None) -> tuple[int, int | None]:
        """Return (inflight_requests, oldest_inflight_ms) snapshot (SRS 3.2.2)."""
        current = time.perf_counter() if now is None else float(now)
        with self._inflight_lock:
            count = len(self._inflight_requests)
            if count == 0:
                return 0, None
            oldest_start = min(self._inflight_requests.values())
        oldest_ms = max(0, int((current - oldest_start) * 1000))
        return count, oldest_ms

    def next_seq(self) -> int:
        """Return the next thread-safe monotonic sequence number (1, 2, ...)."""
        with self._counter_lock:
            self._seq += 1
            return self._seq

    def next_step_id(self) -> str:
        """Return the next thread-safe monotonic top-level step_id ('step-1', 'step-2', ...)."""
        with self._counter_lock:
            self._step += 1
            return f"step-{self._step}"

    def build_envelope(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        step_id: str | None = None,
        correlation_id: str | None = None,
        parent_correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Build a 10-field frozen v1.0 contract worker message envelope."""
        if step_id is None:
            resolved_step_id = "step-0" if event_type in LIFECYCLE_EVENTS else self.next_step_id()
        else:
            resolved_step_id = str(step_id)

        resolved_corr_id = str(correlation_id) if correlation_id else str(uuid.uuid4())
        seq = self.next_seq()
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        return {
            "protocol_version": self.protocol_version,
            "message_id": str(uuid.uuid4()),
            "run_id": self.run_id,
            "step_id": resolved_step_id,
            "correlation_id": resolved_corr_id,
            "parent_correlation_id": parent_correlation_id,
            "seq": seq,
            "event_type": event_type,
            "timestamp": timestamp,
            "payload": payload,
        }

    @safe_telemetry
    def emit(
        self,
        message_or_event_type: dict[str, Any] | str,
        payload: dict[str, Any] | None = None,
        *,
        step_id: str | None = None,
        correlation_id: str | None = None,
        parent_correlation_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Enqueue an existing envelope dict or build and enqueue a new event envelope."""
        if isinstance(message_or_event_type, dict):
            envelope = message_or_event_type
        else:
            envelope = self.build_envelope(
                event_type=message_or_event_type,
                payload=payload if payload is not None else {},
                step_id=step_id,
                correlation_id=correlation_id,
                parent_correlation_id=parent_correlation_id,
            )
        self.sender.enqueue(envelope)
        return envelope

    def flush_telemetry_sync(self, timeout: float = 0.5) -> bool:
        """Bounded non-destructive drain of queued telemetry before mutating/gated tools (REQ-5.11)."""
        if hasattr(self.sender, "wait_until_drained") and callable(self.sender.wait_until_drained):
            return bool(self.sender.wait_until_drained(timeout=timeout))
        return True

    async def flush_telemetry_async(self, timeout: float = 0.5) -> bool:
        """Async bounded non-destructive drain of queued telemetry before mutating/gated tools (REQ-2.6, REQ-5.11)."""
        if hasattr(self.sender, "wait_until_drained_async") and callable(self.sender.wait_until_drained_async):
            return bool(await self.sender.wait_until_drained_async(timeout=timeout))
        return True

    @safe_telemetry
    def emit_heartbeat(self) -> dict[str, Any] | None:
        """Build and enqueue a HEARTBEAT lifecycle message with current queue telemetry."""
        payload: dict[str, Any] = {
            "dropped_count": self.sender.dropped_count,
            "queue_depth": self.sender.queue_depth,
        }
        if self.protocol_version != "1.0":
            # SRS 3.2.2: expose in-flight outbound count and oldest age on v1.1 HEARTBEAT without extra stored events (REQ-3.4).
            inflight_count, oldest_ms = self.get_inflight_stats()
            payload["inflight_requests"] = inflight_count
            payload["oldest_inflight_ms"] = oldest_ms
        envelope = self.build_envelope("HEARTBEAT", payload, step_id="step-0")
        self.sender.enqueue(envelope)
        return envelope

    @safe_telemetry
    def report_bootstrap_status(
        self,
        hooks: Sequence[HookStatus],
        *,
        checkpointer_detected: bool = False,
        unsupported_transports: Sequence[str] | None = None,
    ) -> dict[str, Any] | None:
        """Compute supervision level and emit BOOTSTRAP_STATUS under v1.1 (REQ-1.3, REQ-1.4, SRS 2.1).

        When running protocol 1.0, skips wire emission and records 'report unavailable (protocol 1.0)'.
        """
        with self._hook_status_lock:
            self._checkpointer_detected = bool(checkpointer_detected)
            merged_hooks: list[HookStatus] = []
            seen_names: set[str] = set()
            for item in hooks:
                override = self._late_hook_updates.get(item.hook_name)
                merged_hooks.append(override if override is not None else item)
                seen_names.add(item.hook_name)
            for name, override in self._late_hook_updates.items():
                if name not in seen_names:
                    merged_hooks.append(override)
            hook_list = merged_hooks
            evaluation = evaluate_hook_report(
                hook_list,
                checkpointer_detected=self._checkpointer_detected,
            )
            self.hook_statuses = hook_list
            self.bootstrap_evaluation = evaluation

        if self.protocol_version == "1.0":
            self.bootstrap_report_note = PROTOCOL_V1_0_UNAVAILABLE_NOTE
            return None

        self.bootstrap_report_note = None
        detected_transports = (
            list(unsupported_transports)
            if unsupported_transports is not None
            else detect_unsupported_transports()
        )
        payload: dict[str, Any] = {
            "supervision_level": evaluation.supervision_level,
            "coverage": evaluation.coverage,
            "checkpointer_detected": bool(checkpointer_detected),
            "unsupported_transports": detected_transports,
            "hooks": [h.to_dict() for h in hook_list],
        }
        envelope = self.build_envelope("BOOTSTRAP_STATUS", payload, step_id="step-0")
        self.sender.enqueue(envelope)
        return envelope

    @safe_telemetry
    def report_hook_status_update(self, updated_status: HookStatus) -> dict[str, Any] | None:
        """Update one hook's status after a late lazy-patch outcome and emit a follow-up BOOTSTRAP_STATUS."""
        with self._hook_status_lock:
            self._late_hook_updates[updated_status.hook_name] = updated_status
            updated_hooks: list[HookStatus] = []
            replaced = False
            for item in self.hook_statuses:
                if item.hook_name == updated_status.hook_name:
                    updated_hooks.append(updated_status)
                    replaced = True
                else:
                    updated_hooks.append(item)
            if not replaced:
                updated_hooks.append(updated_status)
            checkpointer_detected = self._checkpointer_detected

        return self.report_bootstrap_status(
            updated_hooks,
            checkpointer_detected=checkpointer_detected,
        )

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.heartbeat_interval):
            if self._stop_event.is_set():
                break
            try:
                self.emit_heartbeat()
            except Exception as exc:
                log_telemetry_warning("Heartbeat emission failed", exc)

    @safe_telemetry
    def start(self) -> Worker:
        """Idempotently emit RUN_START, launch the 5s heartbeat daemon, and register atexit shutdown."""
        with self._lifecycle_lock:
            if self._started or self._shutdown_done:
                return self
            self._started = True

        self.sender.start()
        run_start_msg = self.build_envelope("RUN_START", {}, step_id="step-0")
        self.sender.enqueue(run_start_msg)

        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="agent-guardian-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

        try:
            atexit.register(self.shutdown)
        except Exception as exc:
            log_telemetry_warning("Failed to register atexit shutdown handler", exc)

        return self

    @safe_telemetry
    def shutdown(self, exit_status: int | None = None) -> None:
        """Idempotently stop heartbeats, build RUN_END once, and flush sender within 2.0s.

        Note (REQ-1.8 limitation): calling os._exit() terminates the process immediately at
        the OS level, bypassing Python atexit handlers and RUN_END telemetry emission.
        """
        with self._lifecycle_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            resolved_exit_status = self._exit_status if exit_status is None else int(exit_status)

        self._stop_event.set()
        try:
            atexit.unregister(self.shutdown)
        except Exception:
            pass

        hb_thread = self._heartbeat_thread
        if hb_thread is not None and hb_thread.is_alive() and threading.current_thread() is not hb_thread:
            try:
                hb_thread.join(timeout=0.2)
            except Exception:
                pass

        run_end_payload: dict[str, Any] = {"exit_status": resolved_exit_status}
        if self.protocol_version != "1.0":
            # REQ-1.5: lightweight sys.modules transport check at RUN_END under v1.1.
            run_end_payload["unsupported_transports"] = detect_unsupported_transports()
        run_end_msg = self.build_envelope(
            "RUN_END",
            run_end_payload,
            step_id="step-0",
        )
        self.sender.flush(timeout=2.0, final_message=run_end_msg)
        if self.directive_client is not None:
            self.directive_client.close()
