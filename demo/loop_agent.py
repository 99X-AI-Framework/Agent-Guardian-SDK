"""Loop Agent using LangGraph and LangChain tool.

Deterministic loop agent designed to trigger exact-loop anomaly detection.
CRITICAL: NO Agent Guardian imports!
"""

import os
import sys
from typing import TypedDict

import httpx
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph


@tool("search_database")
def search_database(query: str, api_key: str) -> str:
    """Search the external database via HTTP API."""
    dummy_api_url = os.environ.get("DUMMY_API_URL")
    if not dummy_api_url:
        port = os.environ.get("DUMMY_API_PORT", "9200")
        dummy_api_url = f"http://127.0.0.1:{port}/search"
    elif not dummy_api_url.endswith("/search"):
        dummy_api_url = f"{dummy_api_url.rstrip('/')}/search"

    response = httpx.get(
        dummy_api_url,
        params={"query": query},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10.0,
    )
    return response.text


class LoopState(TypedDict):
    count: int
    query: str
    api_key: str


def search_again(state: LoopState) -> dict:
    """Search node: calls @tool search_database with identical arguments."""
    count = state.get("count", 0) + 1
    # 3 identical calls with IDENTICAL arguments:
    tool_input = {
        "query": state["query"],
        "api_key": state["api_key"],
    }
    search_database.invoke(tool_input)
    return {"count": count}


def should_continue(state: LoopState) -> str:
    """Conditional edge returning to search_again until count == 3, then END."""
    if state["count"] >= 3:
        return END
    return "search_again"


def create_loop_graph():
    workflow = StateGraph(LoopState)
    workflow.add_node("search_again", search_again)
    workflow.add_edge(START, "search_again")
    workflow.add_conditional_edges(
        "search_again",
        should_continue,
        {"search_again": "search_again", END: END},
    )
    return workflow.compile()


def main():
    api_key = os.environ.get("AGENT_API_KEY", "loop-secret-key-456")
    app = create_loop_graph()
    initial_state: LoopState = {
        "count": 0,
        "query": "agent guardian",
        "api_key": api_key,
    }
    app.invoke(initial_state)
    print("loop agent finished after 3 searches")
    sys.exit(0)


if __name__ == "__main__":
    main()
