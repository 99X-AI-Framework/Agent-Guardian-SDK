"""Cross-platform worker OS health, hang, CPU, and memory monitor (M4).

SRS: REQ-5.12, SRS 4.2, SRS 5.1, REQ-4.3.

Single-writer invariant: this module MUST NOT import or open SQLite directly.
Snapshots and transition alerts are delivered to the Supervisor via callbacks.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:
    psutil = None  # type: ignore[assignment]


VALID_STATUSES = frozenset({"RUNNING", "HUNG", "CRASHED", "EXITED", "UNKNOWN"})


def _default_wall_clock() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _psutil_exc(name: str) -> type[BaseException]:
    """Resolve a psutil exception class dynamically so mocking works cleanly."""
    if psutil is not None:
        exc = getattr(psutil, name, None)
        if isinstance(exc, type) and issubclass(exc, BaseException):
            return exc

    class _UnavailablePsutilError(Exception):
        pass

    return _UnavailablePsutilError


class WorkerHealthMonitor:
    """Monitor a single worker PID for CPU, RSS memory, hang, and crash/exit state."""

    def __init__(
        self,
        run_id: str,
        pid: int,
        sample_interval_sec: float = 5.0,
        hang_timeout_sec: float = 120.0,
        heartbeat_getter: Callable[[], float | None] | None = None,
        on_snapshot: Callable[[dict[str, Any]], None] | None = None,
        on_alert: Callable[[dict[str, Any]], None] | None = None,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], str] | None = None,
    ) -> None:
        if sample_interval_sec <= 0:
            raise ValueError("sample_interval_sec must be > 0")
        if hang_timeout_sec < 0:
            raise ValueError("hang_timeout_sec must be >= 0")

        self.run_id = run_id
        self.pid = pid
        self.sample_interval_sec = float(sample_interval_sec)
        self.hang_timeout_sec = float(hang_timeout_sec)
        self._heartbeat_getter = heartbeat_getter
        self._on_snapshot = on_snapshot
        self._on_alert = on_alert
        self._monotonic = monotonic
        self._wall_clock = wall_clock or _default_wall_clock

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: Any = None
        self._latest: dict[str, Any] | None = None
        self._in_hang = False
        self._crash_alert_emitted = False
        self._expected_exit_status: int | None = None

    def mark_exited(self, exit_status: int | None = None) -> None:
        """Record an explicit worker exit status reported by the Supervisor (e.g. RUN_END)."""
        with self._lock:
            self._expected_exit_status = exit_status

    def latest_snapshot(self) -> dict[str, Any] | None:
        """Return a shallow copy of the most recent health snapshot, or None."""
        with self._lock:
            return dict(self._latest) if self._latest is not None else None

    def _safe_callback(self, callback: Callable[[dict[str, Any]], None] | None, payload: dict[str, Any], label: str) -> None:
        if callback is None:
            return
        try:
            callback(dict(payload))
        except Exception as exc:  # noqa: BLE001 - callbacks must never crash the monitor thread
            print(f"WARNING: health monitor {label} callback failed: {exc}", file=sys.stderr, flush=True)

    def _safe_heartbeat(self) -> float | None:
        if self._heartbeat_getter is None:
            return None
        try:
            value = self._heartbeat_getter()
        except Exception as exc:  # noqa: BLE001 - heartbeat getter must never crash the monitor thread
            print(f"WARNING: health monitor heartbeat_getter failed: {exc}", file=sys.stderr, flush=True)
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    def _build_snapshot(
        self,
        *,
        status: str,
        cpu_percent: float | None,
        rss_bytes: int | None,
        hang_elapsed_sec: float | None,
        alert_reason: str | None,
        sampled_at: str,
    ) -> dict[str, Any]:
        rss_mb = round(rss_bytes / (1024 * 1024), 2) if rss_bytes is not None else None
        return {
            "run_id": self.run_id,
            "pid": self.pid,
            "status": status,
            "cpu_percent": cpu_percent,
            "rss_bytes": rss_bytes,
            "rss_mb": rss_mb,
            "hang_elapsed_sec": hang_elapsed_sec,
            "hang_timeout_sec": self.hang_timeout_sec,
            "sampled_at": sampled_at,
            "alert_reason": alert_reason,
        }

    def _resolve_terminated(self, proc: Any | None, default_reason: str) -> tuple[str, str | None]:
        exit_code: int | None = None
        if proc is not None and hasattr(proc, "wait"):
            timeout_exc = _psutil_exc("TimeoutExpired")
            access_exc = _psutil_exc("AccessDenied")
            no_such_exc = _psutil_exc("NoSuchProcess")
            try:
                waited = proc.wait(timeout=0)
                if isinstance(waited, int) and not isinstance(waited, bool):
                    exit_code = waited
            except (timeout_exc, access_exc, no_such_exc, OSError, ValueError):
                pass
        if exit_code is None:
            with self._lock:
                exit_code = self._expected_exit_status
        if exit_code == 0:
            return "EXITED", None
        if exit_code is not None:
            return "CRASHED", f"exit_status:{exit_code}"
        return "CRASHED", default_reason

    def sample_once(self) -> dict[str, Any]:
        """Collect one cross-platform sample and dispatch callbacks without holding locks."""
        sampled_at = self._wall_clock()
        now = float(self._monotonic())
        status = "UNKNOWN"
        cpu_percent: float | None = None
        rss_bytes: int | None = None
        hang_elapsed_sec: float | None = None
        alert_reason: str | None = None
        should_alert = False

        if psutil is None:
            alert_reason = "psutil_unavailable"
        else:
            no_such_exc = _psutil_exc("NoSuchProcess")
            access_exc = _psutil_exc("AccessDenied")
            zombie_exc = _psutil_exc("ZombieProcess")
            zombie_status = getattr(psutil, "STATUS_ZOMBIE", "zombie")
            dead_status = getattr(psutil, "STATUS_DEAD", "dead")

            proc: Any = None
            try:
                with self._lock:
                    if self._proc is None:
                        self._proc = psutil.Process(self.pid)
                    proc = self._proc

                if hasattr(proc, "is_running") and not proc.is_running():
                    status, alert_reason = self._resolve_terminated(proc, "process_exited_unexpectedly")
                    with self._lock:
                        self._proc = None
                else:
                    proc_status = proc.status() if hasattr(proc, "status") else None
                    if proc_status in {zombie_status, dead_status}:
                        status, alert_reason = self._resolve_terminated(proc, f"process_{proc_status}")
                        with self._lock:
                            self._proc = None
                    else:
                        raw_cpu = proc.cpu_percent(interval=None)
                        cpu_percent = float(raw_cpu) if isinstance(raw_cpu, (int, float)) and not isinstance(raw_cpu, bool) else None
                        mem = proc.memory_info()
                        raw_rss = getattr(mem, "rss", None)
                        rss_bytes = int(raw_rss) if isinstance(raw_rss, (int, float)) and not isinstance(raw_rss, bool) else None

                        last_hb = self._safe_heartbeat()
                        if last_hb is not None:
                            hang_elapsed_sec = max(0.0, now - last_hb)
                            if hang_elapsed_sec > self.hang_timeout_sec:
                                status = "HUNG"
                                alert_reason = "heartbeat_timeout"
                            else:
                                status = "RUNNING"
                        else:
                            status = "RUNNING"
            except no_such_exc:
                status, alert_reason = self._resolve_terminated(None, "no_such_process")
                with self._lock:
                    self._proc = None
            except zombie_exc:
                status, alert_reason = self._resolve_terminated(proc, "zombie_process")
                with self._lock:
                    self._proc = None
            except access_exc:
                status = "UNKNOWN"
                alert_reason = "access_denied"
            except Exception as exc:  # noqa: BLE001 - OS sampling errors must never crash the Supervisor
                status = "UNKNOWN"
                alert_reason = f"sample_error:{type(exc).__name__}"

        snapshot = self._build_snapshot(
            status=status,
            cpu_percent=cpu_percent,
            rss_bytes=rss_bytes,
            hang_elapsed_sec=hang_elapsed_sec,
            alert_reason=alert_reason,
            sampled_at=sampled_at,
        )

        with self._lock:
            self._latest = snapshot
            if status == "HUNG":
                if not self._in_hang:
                    self._in_hang = True
                    should_alert = True
            else:
                self._in_hang = False

            if status == "CRASHED" and not self._crash_alert_emitted:
                self._crash_alert_emitted = True
                should_alert = True

        self._safe_callback(self._on_snapshot, snapshot, "on_snapshot")
        if should_alert:
            self._safe_callback(self._on_alert, snapshot, "on_alert")
        return dict(snapshot)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.sample_once()
            if self._stop_event.wait(self.sample_interval_sec):
                break

    def start(self) -> None:
        """Start background sampling in a daemon thread (idempotent)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._run_loop,
                daemon=True,
                name=f"guardian-health-{self.run_id}",
            )
            self._thread = thread
            thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the sampling thread to exit and wait up to timeout seconds."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None
