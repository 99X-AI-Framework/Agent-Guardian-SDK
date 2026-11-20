"""Tests for the local demo service doubles."""

import threading

import httpx
import pytest

from demo.dummy_api.server import create_server as create_dummy_server
from demo.fake_llm_server.server import create_server as create_llm_server


@pytest.fixture()
def llm_url():
    server = create_llm_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


@pytest.fixture()
def api_url():
    server = create_dummy_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def test_llm_health_and_completion(llm_url):
    assert httpx.get(f"{llm_url}/health").json() == {"ok": True}
    response = httpx.post(f"{llm_url}/v1/chat/completions", json={"model": "gpt-4o-mini"})
    assert response.status_code == 200
    assert response.json()["model"] == "gpt-4o-mini"
    assert response.json()["usage"]["total_tokens"] == 18


def test_llm_fault_429(llm_url, monkeypatch):
    monkeypatch.setenv("FAKE_FAULT", "429")
    response = httpx.post(f"{llm_url}/v1/chat/completions", json={"model": "test"})
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "1"


def test_dummy_health_and_search(api_url):
    expected = {"results": ["alpha", "beta", "gamma"], "count": 3}
    assert httpx.get(f"{api_url}/health").json() == {"ok": True}
    assert httpx.get(f"{api_url}/search?query=x").json() == expected
    assert httpx.post(f"{api_url}/search", json={"query": "x"}).json() == expected
