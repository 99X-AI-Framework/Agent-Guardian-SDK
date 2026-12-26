"""Stage 8 unit and integration tests: pinned LangGraph adapter, TOOL_START, ToolNode, and 4-layer dedup matrix.

SRS references: REQ-1.4, REQ-3.1, REQ-3.2, REQ-3.4, REQ-3.5, REQ-6.5, REQ-9.4, Issue I-03.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from typing import Any, TypedDict

import httpx
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from openai import OpenAI
import pytest
import requests
from requests.adapters import HTTPAdapter

from agent_guardian.bootstrap.hook_report import (
    COVERAGE_REDUCED,
    HOOK_STATE_ACTIVE,
    HOOK_STATE_UNSUPPORTED,
    HookStatus,
    evaluate_hook_report,
    format_coverage_line,
)
from agent_guardian.bootstrap.hooks.httpx_hook import (
    install_httpx_hook,
    uninstall_httpx_hook,
)
from agent_guardian.bootstrap.hooks.langchain_callbacks import (
    install_langchain_hook,
    uninstall_langchain_hook,
)
from agent_guardian.bootstrap.hooks.langgraph_adapter import (
    SUPPORTED_LANGGRAPH,
    install_langgraph_adapter,
    install_langgraph_adapter_bool,
    is_supported_langgraph_version,
    uninstall_langgraph_adapter,
)
from agent_guardian.bootstrap.hooks.openai_hook import (
    install_openai_hook,
    uninstall_openai_hook,
)
from agent_guardian.bootstrap.hooks.requests_hook import (
    install_requests_hook,
    uninstall_requests_hook,
)
from agent_guardian.contract import validate_worker_message
import demo.demo_agent as demo_agent_mod
import demo.loop_agent as loop_agent_mod
from demo.dummy_api.server import create_server as create_dummy_server
from demo.fake_llm_server.server import create_server as create_llm_server


class _StubStage8Worker:
    """In-memory worker stub for verifying Stage 8 event sequences and correlation trees."""

    def __init__(self, *, protocol_version: str = "1.1", run_id: str = "run-stage8-test") -> None:
        self.protocol_version = protocol_version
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


class _CannedRequestsAdapter(HTTPAdapter):
    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        resp = requests.Response()
        resp.status_code = 200
        resp.url = request.url or ""
        resp.request = request
        resp.raw = io.BytesIO(b'{"items":["alpha"]}')
        resp._content = b'{"items":["alpha"]}'
        return resp


@pytest.fixture(autouse=True)
def _clean_all_stage8_hooks():
    uninstall_langgraph_adapter()
    uninstall_langchain_hook()
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()
    yield
    uninstall_langgraph_adapter()
    uninstall_langchain_hook()
    uninstall_openai_hook()
    uninstall_httpx_hook()
    uninstall_requests_hook()


@pytest.fixture()
def demo_servers():
    llm_srv = create_llm_server("127.0.0.1", 0)
    dummy_srv = create_dummy_server("127.0.0.1", 0)
    threading.Thread(target=llm_srv.serve_forever, daemon=True).start()
    threading.Thread(target=dummy_srv.serve_forever, daemon=True).start()
    time.sleep(0.03)
    try:
        yield {
            "llm_url": f"http://127.0.0.1:{llm_srv.server_address[1]}/v1",
            "dummy_url": f"http://127.0.0.1:{dummy_srv.server_address[1]}",
        }
    finally:
        llm_srv.shutdown()
        llm_srv.server_close()
        dummy_srv.shutdown()
        dummy_srv.server_close()


def test_demo_agent_and_loop_agent_produce_node_enter_exit_pairs_and_graph_end(
    demo_servers: dict[str, str],
    monkeypatch,
):
    monkeypatch.setenv("OPENAI_BASE_URL", demo_servers["llm_url"])
    monkeypatch.setenv("DUMMY_API_URL", demo_servers["dummy_url"])
    monkeypatch.setenv("DEMO_STEP_DELAY_SEC", "0")
    secret_key = "sk-stage8-raw-state-must-never-leak-99999"

    # 1. demo_agent: think -> search -> END
    w_demo = _StubStage8Worker(protocol_version="1.1", run_id="run-s8-demo")
    install_httpx_hook(w_demo)
    install_openai_hook(w_demo)
    lc_st = install_langchain_hook(w_demo)
    lg_st = install_langgraph_adapter(w_demo, langchain_status=lc_st)
    # Idempotency check (repeated install)
    assert install_langgraph_adapter_bool(w_demo, langchain_status=lc_st) is True
    assert lg_st.state == HOOK_STATE_ACTIVE

    demo_out = demo_agent_mod.create_graph().invoke(
        {"query": "agent guardian", "api_key": secret_key},
        config={"configurable": {"thread_id": "thread-demo-1"}},
    )
    assert "thought" in demo_out and "result" in demo_out

    for msg in w_demo.messages:
        assert validate_worker_message(msg) == []

    demo_nodes = [m for m in w_demo.messages if m["event_type"] == "NODE_TRANSITION"]
    assert [(m["payload"]["node_name"], m["payload"]["phase"]) for m in demo_nodes] == [
        ("think", "enter"),
        ("think", "exit"),
        ("search", "enter"),
        ("search", "exit"),
        (None, "graph_end"),
    ]
    graph_ids = {m["payload"]["graph_run_id"] for m in demo_nodes}
    assert len(graph_ids) == 1
    assert all(m["payload"]["thread_id"] == "thread-demo-1" for m in demo_nodes)

    think_enter, think_exit, search_enter, search_exit, graph_end = demo_nodes
    assert think_enter["correlation_id"] == think_exit["correlation_id"]
    assert search_enter["correlation_id"] == search_exit["correlation_id"]
    assert len(think_enter["payload"]["state_hash"]) == 64
    # REQ-6.5: think mutates state ('thought' added), so exit_hash != enter_hash and chains into search.enter_hash
    assert think_exit["payload"]["state_hash"] != think_enter["payload"]["state_hash"]
    assert think_exit["payload"]["state_hash"] == search_enter["payload"]["state_hash"]
    assert search_exit["payload"]["state_hash"] == graph_end["payload"]["state_hash"]
    assert secret_key not in json.dumps(demo_nodes)

    # 2. loop_agent: search_again x 3 -> END
    w_loop = _StubStage8Worker(protocol_version="1.1", run_id="run-s8-loop")
    install_httpx_hook(w_loop)
    install_langchain_hook(w_loop)
    install_langgraph_adapter(w_loop)

    loop_out = loop_agent_mod.create_graph().invoke(
        {"count": 0, "query": "agent guardian", "api_key": secret_key}
    )
    assert loop_out["count"] == 3

    for msg in w_loop.messages:
        assert validate_worker_message(msg) == []

    loop_nodes = [m for m in w_loop.messages if m["event_type"] == "NODE_TRANSITION"]
    assert [(m["payload"]["node_name"], m["payload"]["phase"]) for m in loop_nodes] == [
        ("search_again", "enter"),
        ("search_again", "exit"),
        ("search_again", "enter"),
        ("search_again", "exit"),
        ("search_again", "enter"),
        ("search_again", "exit"),
        (None, "graph_end"),
    ]
    loop_starts = [m for m in w_loop.messages if m["event_type"] == "TOOL_START"]
    loop_execs = [m for m in w_loop.messages if m["event_type"] == "TOOL_EXECUTION"]
    assert len(loop_starts) == 3 and len(loop_execs) == 3
    for ts, te in zip(loop_starts, loop_execs):
        assert ts["correlation_id"] == te["correlation_id"]
        assert ts["payload"]["operation_id"] == te["payload"]["operation_id"]


def test_toolnode_and_all_four_tool_registration_forms_emit_one_pair_each():
    worker = _StubStage8Worker(protocol_version="1.1")
    install_langchain_hook(worker)
    install_langgraph_adapter(worker)

    @tool
    def decorated_add(a: int, b: int, idempotency_key: str = "") -> str:
        """Add two ints."""
        return str(a + b)

    structured_echo = StructuredTool.from_function(
        func=lambda text: f"echo:{text}",
        name="structured_echo",
        description="Echo text.",
    )

    class SubclassTool(BaseTool):
        name: str = "subclass_upper"
        description: str = "Uppercase string."

        def _run(self, word: str) -> str:
            return word.upper()

        async def _arun(self, word: str) -> str:
            await asyncio.sleep(0)
            return word.upper()

    # Build a LangGraph StateGraph containing ToolNode wrapping all 3 tool types
    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("tools", ToolNode([decorated_add, structured_echo, SubclassTool()]))
    graph_builder.add_edge(START, "tools")
    graph_builder.add_edge("tools", END)
    compiled = graph_builder.compile()

    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "decorated_add",
                "args": {"a": 3, "b": 4, "idempotency_key": "idem-add-7"},
                "id": "tc-1",
                "type": "tool_call",
            },
            {
                "name": "structured_echo",
                "args": {"text": "guardian"},
                "id": "tc-2",
                "type": "tool_call",
            },
            {
                "name": "subclass_upper",
                "args": {"word": "langgraph"},
                "id": "tc-3",
                "type": "tool_call",
            },
        ],
    )

    result = compiled.invoke(
        {"messages": [ai_msg]},
        config={"metadata": {"idempotency_key": "idem-from-config"}},
    )
    tool_contents = [m.content for m in result["messages"][1:]]
    assert tool_contents == ["7", "echo:guardian", "LANGGRAPH"]

    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    nodes = [m for m in worker.messages if m["event_type"] == "NODE_TRANSITION"]
    starts = [m for m in worker.messages if m["event_type"] == "TOOL_START"]
    execs = [m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION"]

    assert [(m["payload"]["node_name"], m["payload"]["phase"]) for m in nodes] == [
        ("tools", "enter"),
        ("tools", "exit"),
        (None, "graph_end"),
    ]
    tools_node_corr = nodes[0]["correlation_id"]

    # Exactly 1 TOOL_START + 1 TOOL_EXECUTION per tool call (3 tools -> 3 starts + 3 execs, zero duplicates)
    assert [m["payload"]["tool_name"] for m in starts] == [
        "decorated_add",
        "structured_echo",
        "subclass_upper",
    ]
    assert [m["payload"]["tool_name"] for m in execs] == [
        "decorated_add",
        "structured_echo",
        "subclass_upper",
    ]
    for ts, te in zip(starts, execs):
        assert ts["correlation_id"] == te["correlation_id"]
        assert ts["parent_correlation_id"] == tools_node_corr
        assert te["parent_correlation_id"] == tools_node_corr
        assert ts["payload"]["operation_id"] == te["payload"]["operation_id"]
        assert ts["seq"] < te["seq"]

    # Verify idempotency_key extracted from arguments first, falling back to config metadata
    assert starts[0]["payload"]["idempotency_key"] == "idem-add-7"
    assert execs[0]["payload"]["idempotency_key"] == "idem-add-7"
    assert starts[1]["payload"]["idempotency_key"] == "idem-from-config"

    # Async ainvoke path through ToolNode
    worker_async = _StubStage8Worker(protocol_version="1.1", run_id="run-s8-async-toolnode")
    install_langchain_hook(worker_async)
    install_langgraph_adapter(worker_async)

    async_ai = AIMessage(
        content="",
        tool_calls=[{"name": "subclass_upper", "args": {"word": "async"}, "id": "tc-a1", "type": "tool_call"}],
    )
    async_res = asyncio.run(compiled.ainvoke({"messages": [async_ai]}))
    assert async_res["messages"][-1].content == "ASYNC"
    assert sum(1 for m in worker_async.messages if m["event_type"] == "TOOL_START") == 1
    assert sum(1 for m in worker_async.messages if m["event_type"] == "TOOL_EXECUTION") == 1
    assert any(
        m["event_type"] == "NODE_TRANSITION" and m["payload"]["phase"] == "graph_end"
        for m in worker_async.messages
    )


def test_stage8_deduplication_and_correlation_matrix(demo_servers: dict[str, str]):
    """Verify node->tool->httpx, node->tool->requests, node->SDK->httpx, and ToolNode->BaseTool->httpx."""
    worker = _StubStage8Worker(protocol_version="1.1", run_id="run-s8-matrix")
    install_httpx_hook(worker)
    install_requests_hook(worker)
    install_openai_hook(worker)
    install_langchain_hook(worker)
    install_langgraph_adapter(worker)

    @tool
    def httpx_tool(q: str) -> str:
        """Tool calling httpx."""
        with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, text="httpx-ok", request=req))) as c:
            return c.get("http://127.0.0.1:9200/search", params={"q": q}).text

    @tool
    def requests_tool(q: str) -> str:
        """Tool calling requests."""
        with requests.Session() as s:
            s.mount("http://", _CannedRequestsAdapter())
            return s.get("http://127.0.0.1:9200/search", params={"q": q}).text

    class MatrixState(TypedDict, total=False):
        messages: list[Any]
        out_httpx: str
        out_requests: str
        out_sdk: str

    def node_tool_httpx(_state: MatrixState) -> dict:
        return {"out_httpx": httpx_tool.invoke({"q": "one"})}

    def node_tool_requests(_state: MatrixState) -> dict:
        return {"out_requests": requests_tool.invoke({"q": "two"})}

    def node_sdk_httpx(_state: MatrixState) -> dict:
        with OpenAI(api_key="sk-matrix-s8", base_url=demo_servers["llm_url"], max_retries=0) as client:
            comp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Hello matrix"}],
            )
            return {"out_sdk": comp.choices[0].message.content or ""}

    g = StateGraph(MatrixState)
    g.add_node("n_httpx", node_tool_httpx)
    g.add_node("n_requests", node_tool_requests)
    g.add_node("n_sdk", node_sdk_httpx)
    g.add_node("n_toolnode", ToolNode([httpx_tool]))
    g.add_edge(START, "n_httpx")
    g.add_edge("n_httpx", "n_requests")
    g.add_edge("n_requests", "n_sdk")
    g.add_edge("n_sdk", "n_toolnode")
    g.add_edge("n_toolnode", END)
    compiled = g.compile()

    ai_call = AIMessage(
        content="",
        tool_calls=[{"name": "httpx_tool", "args": {"q": "four"}, "id": "tc-4", "type": "tool_call"}],
    )
    compiled.invoke({"messages": [ai_call]})

    for msg in worker.messages:
        assert validate_worker_message(msg) == []

    def _node_corr(name: str) -> tuple[str, str]:
        enter = next(
            m
            for m in worker.messages
            if m["event_type"] == "NODE_TRANSITION"
            and m["payload"]["node_name"] == name
            and m["payload"]["phase"] == "enter"
        )
        return enter["correlation_id"], enter["step_id"]

    # 1. node -> tool -> httpx (step-1)
    c_n1, s_n1 = _node_corr("n_httpx")
    n1_starts = [m for m in worker.messages if m["event_type"] == "TOOL_START" and m["step_id"] == s_n1]
    n1_execs = [m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION" and m["step_id"] == s_n1]
    n1_http = [m for m in worker.messages if m["event_type"] == "LLM_CALL" and m["step_id"] == s_n1]
    assert len(n1_starts) == 1 and len(n1_execs) == 1 and len(n1_http) == 1
    assert n1_starts[0]["parent_correlation_id"] == c_n1
    assert n1_execs[0]["parent_correlation_id"] == c_n1
    assert n1_http[0]["parent_correlation_id"] == n1_execs[0]["correlation_id"]
    assert n1_http[0]["payload"]["is_transport_detail"] is True
    assert n1_http[0]["payload"]["canonical_owner"] is False

    # 2. node -> tool -> requests (step-2)
    c_n2, s_n2 = _node_corr("n_requests")
    n2_starts = [m for m in worker.messages if m["event_type"] == "TOOL_START" and m["step_id"] == s_n2]
    n2_execs = [m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION" and m["step_id"] == s_n2]
    n2_req = [m for m in worker.messages if m["event_type"] == "LLM_CALL" and m["step_id"] == s_n2]
    assert len(n2_starts) == 1 and len(n2_execs) == 1 and len(n2_req) == 1
    assert n2_starts[0]["parent_correlation_id"] == c_n2
    assert n2_execs[0]["parent_correlation_id"] == c_n2
    assert n2_req[0]["parent_correlation_id"] == n2_execs[0]["correlation_id"]
    assert n2_req[0]["payload"]["transport"] == "requests"
    assert n2_req[0]["payload"]["is_transport_detail"] is True
    assert n2_req[0]["payload"]["canonical_owner"] is False

    # 3. node -> SDK -> httpx (step-3)
    c_n3, s_n3 = _node_corr("n_sdk")
    n3_llms = [m for m in worker.messages if m["event_type"] == "LLM_CALL" and m["step_id"] == s_n3]
    assert len(n3_llms) == 2
    n3_sdk = next(m for m in n3_llms if m["payload"]["transport"] == "sdk")
    n3_http = next(m for m in n3_llms if m["payload"]["transport"] == "httpx")
    assert n3_sdk["parent_correlation_id"] == c_n3
    assert n3_sdk["payload"]["canonical_owner"] is True
    assert n3_sdk["payload"]["is_transport_detail"] is False
    assert n3_http["parent_correlation_id"] == n3_sdk["correlation_id"]
    assert n3_http["payload"]["canonical_owner"] is False
    assert n3_http["payload"]["is_transport_detail"] is True

    # 4. ToolNode -> BaseTool -> httpx (step-4)
    c_n4, s_n4 = _node_corr("n_toolnode")
    n4_starts = [m for m in worker.messages if m["event_type"] == "TOOL_START" and m["step_id"] == s_n4]
    n4_execs = [m for m in worker.messages if m["event_type"] == "TOOL_EXECUTION" and m["step_id"] == s_n4]
    n4_http = [m for m in worker.messages if m["event_type"] == "LLM_CALL" and m["step_id"] == s_n4]
    assert len(n4_starts) == 1 and len(n4_execs) == 1 and len(n4_http) == 1
    assert n4_starts[0]["parent_correlation_id"] == c_n4
    assert n4_execs[0]["parent_correlation_id"] == c_n4
    assert n4_http[0]["parent_correlation_id"] == n4_execs[0]["correlation_id"]
    assert n4_http[0]["payload"]["is_transport_detail"] is True


def test_graph_end_only_emitted_on_real_completion_and_v1_0_stays_unchanged():
    # 1. Crashing node -> exit status ERROR, exact exception re-raised, NO graph_end (REQ-9.4)
    worker_err = _StubStage8Worker(protocol_version="1.1")
    install_langchain_hook(worker_err)
    install_langgraph_adapter(worker_err)

    boom = RuntimeError("node exploded")

    def failing_node(_s: dict) -> dict:
        raise boom

    g_err = StateGraph(dict)
    g_err.add_node("fail_step", failing_node)
    g_err.add_edge(START, "fail_step")
    g_err.add_edge("fail_step", END)
    cg_err = g_err.compile()

    with pytest.raises(RuntimeError) as exc_info:
        cg_err.invoke({"k": 1})
    assert exc_info.value is boom

    err_phases = [(m["payload"]["node_name"], m["payload"]["phase"], m["payload"]["status"]) for m in worker_err.messages]
    assert err_phases == [
        ("fail_step", "enter", "IN_PROGRESS"),
        ("fail_step", "exit", "ERROR"),
    ]

    # 2. Early break from stream() -> NO graph_end (REQ-9.4)
    worker_break = _StubStage8Worker(protocol_version="1.1")
    install_langchain_hook(worker_break)
    install_langgraph_adapter(worker_break)

    g_two = StateGraph(dict)
    g_two.add_node("first", lambda s: {"v": 1})
    g_two.add_node("second", lambda s: {"v": 2})
    g_two.add_edge(START, "first")
    g_two.add_edge("first", "second")
    g_two.add_edge("second", END)
    cg_two = g_two.compile()

    stream_gen = cg_two.stream({"v": 0})
    next(stream_gen)
    stream_gen.close()
    assert not any(m["payload"].get("phase") == "graph_end" for m in worker_break.messages)

    # 3. Protocol 1.0 -> emits ONLY TOOL_EXECUTION (no NODE_TRANSITION, no TOOL_START)
    worker_v10 = _StubStage8Worker(protocol_version="1.0")
    install_langchain_hook(worker_v10)
    install_langgraph_adapter(worker_v10)

    @tool
    def v10_tool(x: int) -> str:
        """Simple tool."""
        return str(x)

    g_v10 = StateGraph(dict)
    g_v10.add_node("run_tool", lambda _s: {"r": v10_tool.invoke({"x": 9})})
    g_v10.add_edge(START, "run_tool")
    g_v10.add_edge("run_tool", END)
    g_v10.compile().invoke({})

    assert [m["event_type"] for m in worker_v10.messages] == ["TOOL_EXECUTION"]
    assert validate_worker_message(worker_v10.messages[0]) == []
    assert "operation_id" not in worker_v10.messages[0]["payload"]


def test_unsupported_langgraph_version_warns_and_downgrades_to_reduced_level_1(monkeypatch, capsys):
    import agent_guardian.bootstrap.hooks.langgraph_adapter as lg_mod

    assert is_supported_langgraph_version("1.0.0") is True
    assert is_supported_langgraph_version("1.3.3") is True
    assert is_supported_langgraph_version("0.2.14") is False
    assert is_supported_langgraph_version("2.0.0") is False
    assert is_supported_langgraph_version(None) is False

    monkeypatch.setattr(lg_mod, "detect_package_version", lambda *_a, **_kw: "0.2.14")
    worker = _StubStage8Worker(protocol_version="1.1")
    lg_status = install_langgraph_adapter(worker)

    err = capsys.readouterr().err
    assert "[Agent Guardian Warning]" in err
    assert "0.2.14" in err
    assert SUPPORTED_LANGGRAPH in err

    assert lg_status.state == HOOK_STATE_UNSUPPORTED
    assert lg_status.detected_version == "0.2.14"
    assert SUPPORTED_LANGGRAPH in (lg_status.reason or "")

    # Evaluate coverage alongside active httpx + langchain -> REDUCED Level 1 (never FULL)
    evaluation = evaluate_hook_report(
        [
            HookStatus("httpx", "httpx", "0.28.1", HOOK_STATE_ACTIVE, None),
            HookStatus("langchain", "langchain-core", "1.9.5", HOOK_STATE_ACTIVE, None),
            lg_status,
        ]
    )
    assert evaluation.supervision_level == 1
    assert evaluation.coverage == COVERAGE_REDUCED
    banner = format_coverage_line(evaluation)
    assert "Coverage: REDUCED Level 1" in banner
    assert "langgraph=UNSUPPORTED_VERSION" in banner
    assert "FULL" not in banner
