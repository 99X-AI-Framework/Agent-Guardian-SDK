"""Unit tests for M4 WorkerHealthMonitor (REQ-5.12, REQ-4.3)."""

from __future__ import annotations

import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from agent_guardian.supervisor import health_monitor as hm


class _NoSuchProcess(Exception):
    pass


class _AccessDenied(Exception):
    pass


class _ZombieProcess(Exception):
    pass


class _TimeoutExpired(Exception):
    pass


class _FakeMemory:
    def __init__(self, rss: int) -> None:
        self.rss = rss


class _FakeProcess:
    def __init__(
        self,
        pid: int,
        *,
        cpu: float = 12.5,
        rss: int = 104_857_600,
        running: bool = True,
        status: str = "running",
        exit_code: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self.pid = pid
        self._cpu = cpu
        self._rss = rss
        self._running = running
        self._status = status
        self._exit_code = exit_code
        self._error = error

    def is_running(self) -> bool:
        if self._error is not None:
            raise self._error
        return self._running

    def status(self) -> str:
        if self._error is not None:
            raise self._error
        return self._status

    def cpu_percent(self, interval: float | None = None) -> float:
        assert interval is None
        return self._cpu

    def memory_info(self) -> _FakeMemory:
        return _FakeMemory(self._rss)

    def wait(self, timeout: float = 0) -> int:
        if self._exit_code is None:
            raise _TimeoutExpired()
        return self._exit_code


def _fake_psutil(factory):
    return SimpleNamespace(
        Process=factory,
        NoSuchProcess=_NoSuchProcess,
        AccessDenied=_AccessDenied,
        ZombieProcess=_ZombieProcess,
        TimeoutExpired=_TimeoutExpired,
        STATUS_ZOMBIE="zombie",
        STATUS_DEAD="dead",
    )


def test_normal_running_sample_reports_cpu_and_rss(monkeypatch):
    snapshots: list[dict] = []
    alerts: list[dict] = []
    clock = [100.0]

    monkeypatch.setattr(hm, "psutil", _fake_psutil(lambda pid: _FakeProcess(pid, cpu=23.4, rss=50 * 1024 * 1024)))
    monitor = hm.WorkerHealthMonitor(
        run_id="run-1",
        pid=4242,
        hang_timeout_sec=120.0,
        heartbeat_getter=lambda: 90.0,
        on_snapshot=snapshots.append,
        on_alert=alerts.append,
        monotonic=lambda: clock[0],
        wall_clock=lambda: "2026-12-27T14:40:00Z",
    )

    snap = monitor.sample_once()
    assert snap == {
        "run_id": "run-1",
        "pid": 4242,
        "status": "RUNNING",
        "cpu_percent": 23.4,
        "rss_bytes": 50 * 1024 * 1024,
        "rss_mb": 50.0,
        "hang_elapsed_sec": 10.0,
        "hang_timeout_sec": 120.0,
        "sampled_at": "2026-12-27T14:40:00Z",
        "alert_reason": None,
    }
    assert monitor.latest_snapshot() == snap
    assert snapshots == [snap]
    assert alerts == []


def test_hang_detection_emits_alert_once_per_transition(monkeypatch):
    alerts: list[dict] = []
    clock = [200.0]
    last_hb = [100.0]

    monkeypatch.setattr(hm, "psutil", _fake_psutil(lambda pid: _FakeProcess(pid, cpu=0.0, rss=1024 * 1024)))
    monitor = hm.WorkerHealthMonitor(
        run_id="run-hang",
        pid=1234,
        hang_timeout_sec=60.0,
        heartbeat_getter=lambda: last_hb[0],
        on_alert=alerts.append,
        monotonic=lambda: clock[0],
        wall_clock=lambda: "2026-12-27T14:41:00Z",
    )

    first = monitor.sample_once()
    assert first["status"] == "HUNG"
    assert first["alert_reason"] == "heartbeat_timeout"
    assert first["hang_elapsed_sec"] == 100.0
    assert len(alerts) == 1

    # Staying hung must not re-emit alert.
    clock[0] = 230.0
    second = monitor.sample_once()
    assert second["status"] == "HUNG"
    assert second["hang_elapsed_sec"] == 130.0
    assert len(alerts) == 1

    # Recovering clears hang state; a later stall emits a new transition alert.
    last_hb[0] = 225.0
    recovered = monitor.sample_once()
    assert recovered["status"] == "RUNNING"
    assert recovered["alert_reason"] is None
    assert len(alerts) == 1

    clock[0] = 300.0
    hang_again = monitor.sample_once()
    assert hang_again["status"] == "HUNG"
    assert len(alerts) == 2


def test_no_such_process_reports_crashed_and_alerts_once(monkeypatch):
    alerts: list[dict] = []

    def _raise_missing(pid: int):
        raise _NoSuchProcess(pid)

    monkeypatch.setattr(hm, "psutil", _fake_psutil(_raise_missing))
    monitor = hm.WorkerHealthMonitor(
        run_id="run-dead",
        pid=9999,
        on_alert=alerts.append,
        wall_clock=lambda: "2026-12-27T14:42:00Z",
    )

    snap1 = monitor.sample_once()
    snap2 = monitor.sample_once()
    assert snap1["status"] == "CRASHED"
    assert snap1["alert_reason"] == "no_such_process"
    assert snap1["cpu_percent"] is None
    assert snap1["rss_bytes"] is None
    assert snap2["status"] == "CRASHED"
    assert len(alerts) == 1


def test_clean_exit_reports_exited_without_crash_alert(monkeypatch):
    alerts: list[dict] = []

    monkeypatch.setattr(
        hm,
        "psutil",
        _fake_psutil(lambda pid: _FakeProcess(pid, running=False, exit_code=0)),
    )
    monitor = hm.WorkerHealthMonitor(run_id="run-ok", pid=5555, on_alert=alerts.append)

    snap = monitor.sample_once()
    assert snap["status"] == "EXITED"
    assert snap["alert_reason"] is None
    assert alerts == []


def test_marked_clean_exit_handles_no_such_process_as_exited(monkeypatch):
    alerts: list[dict] = []

    def _raise_missing(pid: int):
        raise _NoSuchProcess(pid)

    monkeypatch.setattr(hm, "psutil", _fake_psutil(_raise_missing))
    monitor = hm.WorkerHealthMonitor(run_id="run-clean", pid=5556, on_alert=alerts.append)
    monitor.mark_exited(0)

    snap = monitor.sample_once()
    assert snap["status"] == "EXITED"
    assert snap["alert_reason"] is None
    assert alerts == []


def test_access_denied_and_zombie_handled_cleanly(monkeypatch):
    alerts: list[dict] = []

    monkeypatch.setattr(
        hm,
        "psutil",
        _fake_psutil(lambda pid: _FakeProcess(pid, error=_AccessDenied(pid))),
    )
    monitor = hm.WorkerHealthMonitor(run_id="run-ad", pid=7777, on_alert=alerts.append)
    denied = monitor.sample_once()
    assert denied["status"] == "UNKNOWN"
    assert denied["alert_reason"] == "access_denied"
    assert alerts == []

    monkeypatch.setattr(
        hm,
        "psutil",
        _fake_psutil(lambda pid: _FakeProcess(pid, status="zombie", exit_code=137)),
    )
    zombie_monitor = hm.WorkerHealthMonitor(run_id="run-z", pid=7778, on_alert=alerts.append)
    zombie = zombie_monitor.sample_once()
    assert zombie["status"] == "CRASHED"
    assert zombie["alert_reason"] == "exit_status:137"
    assert len(alerts) == 1


def test_start_and_stop_exits_thread_cleanly(monkeypatch):
    seen = threading.Event()

    def _on_snapshot(_snap: dict) -> None:
        seen.set()

    monkeypatch.setattr(hm, "psutil", _fake_psutil(lambda pid: _FakeProcess(pid, cpu=1.0, rss=2048)))
    monitor = hm.WorkerHealthMonitor(
        run_id="run-thread",
        pid=2222,
        sample_interval_sec=0.05,
        on_snapshot=_on_snapshot,
    )

    monitor.start()
    monitor.start()  # idempotent
    assert seen.wait(timeout=2.0)
    thread = monitor._thread
    assert thread is not None and thread.is_alive()

    monitor.stop(timeout=2.0)
    assert not thread.is_alive()
    assert monitor._thread is None


def test_missing_psutil_returns_unknown_without_crashing(monkeypatch):
    monkeypatch.setattr(hm, "psutil", None)
    monitor = hm.WorkerHealthMonitor(run_id="run-nopsutil", pid=1111)
    snap = monitor.sample_once()
    assert snap["status"] == "UNKNOWN"
    assert snap["alert_reason"] == "psutil_unavailable"


def test_health_monitor_has_zero_sqlite_imports():
    source_path = Path(hm.__file__).resolve()
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    assert not any("sqlite" in mod.lower() for mod in imported_modules)
    assert not any(".db" in mod or mod.endswith("database") for mod in imported_modules)


def test_invalid_intervals_rejected():
    with pytest.raises(ValueError):
        hm.WorkerHealthMonitor(run_id="bad", pid=1, sample_interval_sec=0)
    with pytest.raises(ValueError):
        hm.WorkerHealthMonitor(run_id="bad", pid=1, hang_timeout_sec=-1)
