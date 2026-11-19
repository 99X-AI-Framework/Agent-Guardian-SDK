"""Unit tests for demo agents (demo_agent.py and loop_agent.py)."""

import os
import subprocess
import sys
import threading
import time

import pytest
from demo.dummy_api.server import create_server as create_dummy_server
from demo.fake_llm_server.server import create_server as create_llm_server


@pytest.fixture(scope="module")
def running_servers():
    """Start fake LLM server and dummy search API server on dynamic free ports."""
    llm_server = create_llm_server("127.0.0.1", 0)
    llm_port = llm_server.server_address[1]

    dummy_server = create_dummy_server("127.0.0.1", 0)
    dummy_port = dummy_server.server_address[1]

    t_llm = threading.Thread(target=llm_server.serve_forever, daemon=True)
    t_dummy = threading.Thread(target=dummy_server.serve_forever, daemon=True)
    t_llm.start()
    t_dummy.start()
    time.sleep(0.1)

    yield {
        "llm_port": llm_port,
        "dummy_port": dummy_port,
        "llm_url": f"http://127.0.0.1:{llm_port}/v1",
        "dummy_url": f"http://127.0.0.1:{dummy_port}/search",
    }

    llm_server.shutdown()
    dummy_server.shutdown()


def test_no_agent_guardian_imports():
    """Verify strictly NO agent_guardian imports exist in demo agents."""
    for script_name in ["demo_agent.py", "loop_agent.py"]:
        script_path = os.path.join("demo", script_name)
        with open(script_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "import agent_guardian" not in content, f"{script_name} must not import agent_guardian"
        assert "from agent_guardian" not in content, f"{script_name} must not import agent_guardian"


def test_demo_agent_runs_cleanly(running_servers):
    """Run demo_agent.py against running fake servers and assert exit 0."""
    env = os.environ.copy()
    env["OPENAI_BASE_URL"] = running_servers["llm_url"]
    env["OPENAI_API_KEY"] = "fake-key"
    env["DUMMY_API_URL"] = running_servers["dummy_url"]

    res = subprocess.run(
        [sys.executable, os.path.join("demo", "demo_agent.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, f"demo_agent stderr: {res.stderr}"


def test_loop_agent_runs_3_searches(running_servers):
    """Run loop_agent.py and assert exit 0 and expected terminal output."""
    env = os.environ.copy()
    env["DUMMY_API_URL"] = running_servers["dummy_url"]

    res = subprocess.run(
        [sys.executable, os.path.join("demo", "loop_agent.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, f"loop_agent stderr: {res.stderr}"
    assert "loop agent finished after 3 searches" in res.stdout
