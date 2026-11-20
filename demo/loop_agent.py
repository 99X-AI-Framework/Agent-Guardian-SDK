"""An ordinary deterministic LangGraph agent that makes three identical tool calls."""

import os
import sys
import time
from typing import TypedDict

import httpx
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph


DEFAULT_KEY = "sk-demo-test-key-1234567890abcdef"


def _search_url() -> str:
    base_url = os.environ.get("DUMMY_API_URL", "http://127.0.0.1:9200").rstrip("/")
    return base_url if base_url.endswith("/search") else f"{base_url}/search"


class LoopState(TypedDict):
    count: int
    query: str
    api_key: str


@tool
def search_database(query: str, api_key: str) -> str:
    """Search the local dummy API."""
    response = httpx.get(_search_url(), params={"q": query}, timeout=10)
    response.raise_for_status()
    return response.text


def search_again(state: LoopState) -> dict:
    """Make one deliberately identical direct tool invocation."""
    search_database.invoke({"query": "agent guardian", "api_key": state["api_key"]})
    time.sleep(float(os.environ.get("DEMO_STEP_DELAY_SEC", "1.0")))
    return {"count": state["count"] + 1}


def should_continue(state: LoopState) -> str:
    return END if state["count"] == 3 else "search_again"


def create_graph():
    workflow = StateGraph(LoopState)
    workflow.add_node("search_again", search_again)
    workflow.add_edge(START, "search_again")
    workflow.add_conditional_edges("search_again", should_continue, {"search_again": "search_again", END: END})
    return workflow.compile()


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY") or DEFAULT_KEY
    create_graph().invoke({"count": 0, "query": "agent guardian", "api_key": api_key})
    print("loop agent finished after 3 searches")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
