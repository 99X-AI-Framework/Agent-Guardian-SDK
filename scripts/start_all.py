"""Start all persistent Agent Guardian demo services with a shared SQLite DB path.

Launches:
- SQLite WAL database initialization (and optional --reset-db cleanup)
- Express Backend API (Agent-Guardian-Backend, read-only SQLite, 127.0.0.1:8765)
- Next.js Operator Console UI (Agent-Guardian-Frontend, 127.0.0.1:3000)
- Optional offline mock servers (--with-fake-servers: fake_llm_server :9100, dummy_api :9200)
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import suppress
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_guardian.supervisor.db.database import init_db


def resolve_db_path(raw: str | Path | None = None) -> Path:
    """Resolve the shared SQLite DB path with explicit '~' expansion."""
    candidate = raw or os.environ.get("GUARDIAN_DB_PATH") or (Path.home() / ".agent-guardian" / "guardian.db")
    resolved = Path(candidate).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def resolve_repo_dir(flag_value: Path | None, env_var: str, default_sibling: str) -> Path:
    """Resolve a sibling repository directory relative to Agent-Guardian-SDK."""
    raw = flag_value or os.environ.get(env_var)
    if raw:
        path = Path(raw).expanduser()
        return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()
    return (REPO_ROOT.parent / default_sibling).resolve()


def prepare_database(db_path: Path, reset_db: bool = False) -> None:
    """Initialize SQLite WAL schema and optionally clear stale rehearsal rows."""
    conn: sqlite3.Connection = init_db(db_path)
    try:
        if reset_db:
            with conn:
                conn.execute("DELETE FROM events")
                conn.execute("DELETE FROM runs")
    finally:
        conn.close()


def _npm_executable() -> str:
    if os.name == "nt":
        return shutil.which("npm.cmd") or "npm.cmd"
    return shutil.which("npm") or "npm"


def _node_executable() -> str:
    return shutil.which("node") or "node"


def _terminate_process(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    except (OSError, subprocess.SubprocessError):
        with suppress(OSError):
            proc.kill()


def _poll_url(url: str, timeout: float = 60.0) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout
    last_error = "timeout"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 400:
                    return True, f"HTTP {resp.status}"
                last_error = f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            if 200 <= exc.code < 400:
                return True, f"HTTP {exc.code}"
            last_error = f"HTTP {exc.code}"
        except (urllib.error.URLError, OSError) as exc:
            last_error = str(exc)
        time.sleep(0.4)
    return False, last_error


def _build_python_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    src_str = str(SRC_DIR)
    if src_str not in existing_py.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_py}" if existing_py else src_str
    if extra:
        env.update(extra)
    return env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start persistent Agent Guardian services (DB, Express API, Next.js UI, optional mock servers)."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite DB path (defaults to GUARDIAN_DB_PATH or ~/.agent-guardian/guardian.db).",
    )
    parser.add_argument(
        "--backend-dir",
        type=Path,
        default=None,
        help="Path to Agent-Guardian-Backend (default: BACKEND_DIR or ../Agent-Guardian-Backend).",
    )
    parser.add_argument(
        "--frontend-dir",
        type=Path,
        default=None,
        help="Path to Agent-Guardian-Frontend (default: FRONTEND_DIR or ../Agent-Guardian-Frontend).",
    )
    parser.add_argument(
        "--with-fake-servers",
        action="store_true",
        help="Also start demo/fake_llm_server (9100) and demo/dummy_api (9200).",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Clear existing runs and events tables before starting services.",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for service health endpoints (default: 60).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    db_path = resolve_db_path(args.db)
    backend_dir = resolve_repo_dir(args.backend_dir, "BACKEND_DIR", "Agent-Guardian-Backend")
    frontend_dir = resolve_repo_dir(args.frontend_dir, "FRONTEND_DIR", "Agent-Guardian-Frontend")

    api_port = int(os.environ.get("API_PORT", "8765"))
    ui_origins = os.environ.get("UI_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    fake_llm_port = int(os.environ.get("FAKE_LLM_PORT", "9100"))
    dummy_api_port = int(os.environ.get("DUMMY_API_PORT", "9200"))

    backend_entry = backend_dir / "app" / "server.js"
    frontend_pkg = frontend_dir / "package.json"

    if not backend_entry.is_file():
        print(f"ERROR: Backend entry not found: {backend_entry}", file=sys.stderr, flush=True)
        return 1
    if not frontend_pkg.is_file():
        print(f"ERROR: Frontend package.json not found: {frontend_pkg}", file=sys.stderr, flush=True)
        return 1

    prepare_database(db_path, reset_db=args.reset_db)

    processes: list[tuple[str, subprocess.Popen[bytes]]] = []
    health_targets: list[tuple[str, str]] = []
    stopping = False

    def _request_stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _request_stop)
        except (ValueError, AttributeError):
            pass

    try:
        # 1. Optional offline mock servers
        if args.with_fake_servers:
            llm_proc = subprocess.Popen(
                [sys.executable, str(REPO_ROOT / "demo" / "fake_llm_server" / "server.py")],
                cwd=REPO_ROOT,
                env=_build_python_env({"FAKE_LLM_PORT": str(fake_llm_port)}),
            )
            processes.append(("Fake LLM Server", llm_proc))
            health_targets.append(("Fake LLM Server", f"http://127.0.0.1:{fake_llm_port}/health"))

            dummy_proc = subprocess.Popen(
                [sys.executable, str(REPO_ROOT / "demo" / "dummy_api" / "server.py")],
                cwd=REPO_ROOT,
                env=_build_python_env({"DUMMY_API_PORT": str(dummy_api_port)}),
            )
            processes.append(("Dummy Search API", dummy_proc))
            health_targets.append(("Dummy Search API", f"http://127.0.0.1:{dummy_api_port}/health"))

        # 2. Express Backend API (read-only SQLite)
        backend_env = os.environ.copy()
        backend_env["GUARDIAN_DB_PATH"] = str(db_path)
        backend_env["API_PORT"] = str(api_port)
        backend_env["UI_ORIGINS"] = ui_origins

        backend_proc = subprocess.Popen(
            [_node_executable(), "app/server.js"],
            cwd=backend_dir,
            env=backend_env,
        )
        processes.append(("Express Backend API", backend_proc))
        health_targets.append(("Express Backend API", f"http://127.0.0.1:{api_port}/api/health"))

        # 3. Next.js Operator Console UI (strictly bound to 127.0.0.1:3000)
        frontend_env = os.environ.copy()
        frontend_env["NEXT_PUBLIC_API_BASE_URL"] = f"http://127.0.0.1:{api_port}"

        frontend_proc = subprocess.Popen(
            [_npm_executable(), "run", "dev", "--", "-H", "127.0.0.1"],
            cwd=frontend_dir,
            env=frontend_env,
        )
        processes.append(("Next.js Operator Console", frontend_proc))
        health_targets.append(("Next.js Operator Console", "http://127.0.0.1:3000"))

        # 4. Poll health endpoints
        all_healthy = True
        results: list[tuple[str, str, str]] = []
        for name, url in health_targets:
            ok, detail = _poll_url(url, timeout=args.health_timeout)
            results.append((name, url, f"READY ({detail})" if ok else f"FAILED ({detail})"))
            if not ok:
                all_healthy = False

        print("\n" + "=" * 76)
        print("Agent Guardian Persistent Services")
        print("=" * 76)
        print(f"GUARDIAN_DB_PATH : {db_path}")
        print(f"Reset DB         : {'yes' if args.reset_db else 'no'}")
        print("-" * 76)
        for name, url, status in results:
            print(f"{name:<26} {url:<34} {status}")
        print("=" * 76)

        if not all_healthy:
            print("ERROR: One or more services failed health checks; shutting down.", file=sys.stderr, flush=True)
            return 1

        print("All services are READY. Press Ctrl+C to stop.", flush=True)
        while not stopping:
            for name, proc in processes:
                if proc.poll() is not None:
                    print(f"WARNING: {name} exited unexpectedly with code {proc.returncode}.", file=sys.stderr, flush=True)
                    stopping = True
                    break
            time.sleep(0.5)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        print("\nShutting down Agent Guardian services...", flush=True)
        for _name, proc in reversed(processes):
            _terminate_process(proc)


if __name__ == "__main__":
    raise SystemExit(main())
