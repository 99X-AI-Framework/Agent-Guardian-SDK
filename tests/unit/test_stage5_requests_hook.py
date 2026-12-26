"""Stage 5 unit tests for the idempotent requests.Session.send interception hook (REQ-2.1, REQ-2.3, REQ-2.5, REQ-2.6)."""

from __future__ import annotations

import builtins
import io
import json
import sys
from typing import Any

import pytest
import requests
from requests.adapters import HTTPAdapter

from agent_guardian.bootstrap.hook_report import HOOK_STATE_ACTIVE, HOOK_STATE_SKIPPED
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    install_langchain_hook,
    uninstall_langchain_hook,
)
from agent_guardian.bootstrap.hooks.requests_hook import (
    install_requests_hook,
    install_requests_hook_bool,
    uninstall_requests_hook,
)
from agent_guardian.contract import validate_worker_message


class _StubV11Worker:
    """Minimal protocol v1.1 worker stub for testing requests_hook in isolation."""

    protocol_version = "1.1"

    def __init__(self, run_id: str = "run-requests-test") -> None:
        self.run_id = run_id
        self.messages: list[dict[str, Any]] = []
        self._seq = 0
        self._step = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def next_step_id(self) -> str:
        self._step += 1
        return f"step-{self._step}"

    def emit(self, message: dict[str, Any]) -> None:
        self.messages.append(message)


class _MockHTTPAdapter(HTTPAdapter):
    """Custom HTTPAdapter subclass returning canned responses or raising transport errors without network I/O."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        body: bytes = b'{"ok":true}',
        exc: Exception | None = None,
    ) -> None:
        super().__init__()
        self._status_code = status_code
        self._headers = dict(headers or {})
        self._body = body
        self._exc = exc
        self.seen_requests: list[requests.PreparedRequest] = []

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: Any = None,
        verify: Any = True,
        cert: Any = None,
        proxies: Any = None,
    ) -> requests.Response:
        self.seen_requests.append(request)
        if self._exc is not None:
            raise self._exc
        resp = requests.Response()
        resp.status_code = self._status_code
        resp.url = request.url or ""
        resp.request = request
        resp.headers.update(self._headers)
        resp.raw = io.BytesIO(self._body)
        resp._content = self._body
        return resp


def _session_with_adapter(adapter: _MockHTTPAdapter) -> requests.Session:
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


@pytest.fixture(autouse=True)
def _clean_hooks():
    uninstall_requests_hook()
    uninstall_langchain_hook()
    yield
    uninstall_requests_hook()
    uninstall_langchain_hook()


def test_requests_success_idempotent_install_and_no_content_change():
    worker = _StubV11Worker()
    # 3 consecutive installs -> idempotent (must emit exactly 1 event)
    s1 = install_requests_hook(worker)
    s2 = install_requests_hook(worker)
    s3 = install_requests_hook(worker)
    assert s1.state == HOOK_STATE_ACTIVE and s2.state == HOOK_STATE_ACTIVE and s3.state == HOOK_STATE_ACTIVE
    assert install_requests_hook_bool(worker) is True

    secret_idem_key = "idem-secret-token-value-999"
    adapter = _MockHTTPAdapter(status_code=200, body=b'{"choices":[{"text":"hi"}]}')
    with _session_with_adapter(adapter) as session:
        resp = session.post(
            "https://api.example.org:8443/v1/completions?api_key=sk-query-secret",
            headers={
                "Authorization": "Bearer sk-auth-secret",
                "Idempotency-Key": secret_idem_key,
            },
            json={"prompt": "hello"},
        )

    assert resp.status_code == 200
    assert resp.content == b'{"choices":[{"text":"hi"}]}'
    assert json.loads(adapter.seen_requests[0].body.decode("utf-8")) == {"prompt": "hello"}

    assert len(worker.messages) == 1
    msg = worker.messages[0]
    assert validate_worker_message(msg) == []
    assert msg["protocol_version"] == "1.1"
    assert msg["event_type"] == "LLM_CALL"
    assert msg["step_id"] == "step-1"
    assert msg["parent_correlation_id"] is None

    payload = msg["payload"]
    assert payload["transport"] == "requests"
    assert payload["provider"] == "requests"
    assert payload["arguments"] == {
        "method": "POST",
        "host": "api.example.org:8443",
        "path": "/v1/completions",
    }
    assert payload["http_status"] == 200
    assert payload["status"] == "SUCCESS"
    assert payload["error_class"] is None
    assert payload["retry_after"] is None
    assert payload["idempotency_key_present"] is True
    assert payload["is_transport_detail"] is False

    # Secret headers and idempotency key value must never appear anywhere in emitted envelope
    serialized = json.dumps(msg)
    assert secret_idem_key not in serialized
    assert "sk-auth-secret" not in serialized
    assert "sk-query-secret" not in serialized


def test_requests_429_with_retry_after_and_503_captured():
    worker = _StubV11Worker()
    install_requests_hook(worker)

    adapter_429 = _MockHTTPAdapter(status_code=429, headers={"Retry-After": "12"})
    with _session_with_adapter(adapter_429) as session:
        resp_429 = session.post("https://api.openai.com/v1/chat/completions", json={})
        assert resp_429.status_code == 429

    adapter_503 = _MockHTTPAdapter(status_code=503)
    with _session_with_adapter(adapter_503) as session:
        resp_503 = session.get("http://127.0.0.1:9100/v1/models")
        assert resp_503.status_code == 503

    assert len(worker.messages) == 2
    msg_429, msg_503 = worker.messages
    assert validate_worker_message(msg_429) == []
    assert validate_worker_message(msg_503) == []

    assert msg_429["payload"]["provider"] == "openai"
    assert msg_429["payload"]["transport"] == "requests"
    assert msg_429["payload"]["http_status"] == 429
    assert msg_429["payload"]["status"] == "ERROR"
    assert msg_429["payload"]["retry_after"] == "12"
    assert msg_429["payload"]["idempotency_key_present"] is False

    assert msg_503["payload"]["provider"] == "local"
    assert msg_503["payload"]["transport"] == "requests"
    assert msg_503["payload"]["http_status"] == 503
    assert msg_503["payload"]["status"] == "ERROR"
    assert msg_503["payload"]["retry_after"] is None


def test_requests_timeout_and_connection_error_classified_and_reraised_unchanged():
    worker = _StubV11Worker()
    install_requests_hook(worker)

    # ConnectTimeout inherits from BOTH ConnectionError and Timeout; must classify as 'Timeout'
    timeout_exc = requests.exceptions.ConnectTimeout("connect timed out")
    with _session_with_adapter(_MockHTTPAdapter(exc=timeout_exc)) as session:
        with pytest.raises(requests.exceptions.ConnectTimeout) as exc_info:
            session.get("http://127.0.0.1:9200/search?q=timeout")
        assert exc_info.value is timeout_exc

    conn_exc = requests.exceptions.ConnectionError("connection reset")
    with _session_with_adapter(_MockHTTPAdapter(exc=conn_exc)) as session:
        with pytest.raises(requests.exceptions.ConnectionError) as conn_info:
            session.get("http://127.0.0.1:9200/search?q=conn")
        assert conn_info.value is conn_exc

    assert len(worker.messages) == 2
    msg_timeout, msg_conn = worker.messages
    assert validate_worker_message(msg_timeout) == []
    assert validate_worker_message(msg_conn) == []

    assert msg_timeout["payload"]["status"] == "ERROR"
    assert msg_timeout["payload"]["http_status"] is None
    assert msg_timeout["payload"]["error_class"] == "Timeout"
    assert msg_timeout["payload"]["transport"] == "requests"

    assert msg_conn["payload"]["status"] == "ERROR"
    assert msg_conn["payload"]["http_status"] is None
    assert msg_conn["payload"]["error_class"] == "ConnectionError"


def test_requests_nested_inside_langchain_tool_propagates_parent_context():
    from langchain_core.tools import tool

    worker = _StubV11Worker()
    install_requests_hook(worker)
    install_langchain_hook(worker)

    adapter = _MockHTTPAdapter(status_code=200, body=b'{"items":["doc-1"]}')

    @tool
    def fetch_via_requests(topic: str) -> str:
        """Fetch search results synchronously via requests."""
        with _session_with_adapter(adapter) as session:
            return session.get("http://127.0.0.1:9200/search", params={"q": topic}).text

    out = fetch_via_requests.invoke({"topic": "guardian"})
    assert "doc-1" in out

    # Under protocol v1.1, BaseTool emits TOOL_START + nested LLM_CALL + TOOL_EXECUTION (Stage 8 REQ-3.2).
    assert len(worker.messages) == 3
    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    start_msg = next(m for m in worker.messages if m["event_type"] == "TOOL_START")
    req_msg = next(m for m in worker.messages if m["event_type"] == "LLM_CALL")
    tool_msg = next(m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION")

    assert start_msg["correlation_id"] == tool_msg["correlation_id"]
    assert start_msg["payload"]["operation_id"] == tool_msg["payload"]["operation_id"]

    assert tool_msg["step_id"] == "step-1"
    assert req_msg["step_id"] == "step-1"
    assert tool_msg["parent_correlation_id"] is None
    assert req_msg["parent_correlation_id"] == tool_msg["correlation_id"]
    assert req_msg["payload"]["is_transport_detail"] is True
    assert req_msg["payload"]["transport"] == "requests"
    assert tool_msg["payload"]["is_transport_detail"] is False


def test_requests_hook_skipped_when_not_installed_and_telemetry_error_safe(monkeypatch, capsys):
    def broken_emitter(_msg: dict) -> None:
        raise RuntimeError("broken emitter")

    install_requests_hook(broken_emitter)
    with _session_with_adapter(_MockHTTPAdapter(status_code=200)) as session:
        resp = session.get("https://openrouter.ai/api/v1/models")
        assert resp.status_code == 200
    assert "[Agent Guardian Warning]" in capsys.readouterr().err

    uninstall_requests_hook()
    real_import = builtins.__import__

    def _block_requests(name: str, *args, **kwargs):
        if name == "requests" or name.startswith("requests."):
            raise ModuleNotFoundError("No module named 'requests'", name="requests")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "requests", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_requests)

    status = install_requests_hook(_StubV11Worker())
    assert status.state == HOOK_STATE_SKIPPED
    assert bool(status) is False
