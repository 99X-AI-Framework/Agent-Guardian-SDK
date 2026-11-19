"""Unit tests for fake_llm_server and dummy_api."""

import os
import threading
import httpx
import pytest

from demo.fake_llm_server.server import create_server as create_llm_server
from demo.dummy_api.server import create_server as create_api_server


@pytest.fixture(scope="module")
def llm_server():
    server = create_llm_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def dummy_api_server():
    server = create_api_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()


def test_fake_llm_health(llm_server):
    res = httpx.get(f"{llm_server}/health")
    assert res.status_code == 200
    assert res.json() == {"ok": True}


def test_fake_llm_completion(llm_server):
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    res = httpx.post(f"{llm_server}/v1/chat/completions", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["id"] == "chatcmpl-fake"
    assert data["object"] == "chat.completion"
    assert data["model"] == "gpt-4o-mini"
    assert len(data["choices"]) == 1
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert "search for the answer" in data["choices"][0]["message"]["content"]
    assert "usage" in data
    assert data["usage"]["total_tokens"] == 18


def test_fake_llm_fault_429(llm_server):
    os.environ["FAKE_FAULT"] = "429"
    try:
        res = httpx.post(f"{llm_server}/v1/chat/completions", json={"model": "test"})
        assert res.status_code == 429
        assert res.headers.get("Retry-After") == "1"
        data = res.json()
        assert "error" in data
    finally:
        del os.environ["FAKE_FAULT"]


def test_dummy_api_health(dummy_api_server):
    res = httpx.get(f"{dummy_api_server}/health")
    assert res.status_code == 200
    assert res.json() == {"ok": True}


def test_dummy_api_search_get(dummy_api_server):
    res = httpx.get(f"{dummy_api_server}/search?query=tokyo")
    assert res.status_code == 200
    assert res.json() == {"results": ["alpha", "beta", "gamma"], "count": 3}


def test_dummy_api_search_post(dummy_api_server):
    res = httpx.post(f"{dummy_api_server}/search", json={"query": "alpha"})
    assert res.status_code == 200
    assert res.json() == {"results": ["alpha", "beta", "gamma"], "count": 3}
