"""A conventional two-step LangGraph agent used by the Agent Guardian demo."""

import os
import sys
import time
from typing import TypedDict

import httpx
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from openai import OpenAI


DEFAULT_KEY = "sk-demo-test-key-1234567890abcdef"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def _search_url() -> str:
    base_url = os.environ.get("DUMMY_API_URL", "http://127.0.0.1:9200").rstrip("/")
    return base_url if base_url.endswith("/search") else f"{base_url}/search"


class AgentState(TypedDict, total=False):
    query: str
    api_key: str
    thought: str
    result: str


@tool
def search_database(query: str, api_key: str) -> str:
    """Search the demo API for a query."""
    response = httpx.get(_search_url(), params={"q": query}, timeout=10)
    response.raise_for_status()
    return response.text


def think(state: AgentState) -> dict:
    """Ask the configured chat model how to handle the search."""
    api_key = state["api_key"]
    base_url = os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    model = os.environ.get("OPENAI_MODEL") or "openai/gpt-4o-mini"
    completion = OpenAI(api_key=api_key, base_url=base_url).chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": f"Plan a database search for: {state['query']}"}],
    )
    time.sleep(float(os.environ.get("DEMO_STEP_DELAY_SEC", "1.5")))
    return {"thought": completion.choices[0].message.content or "Search planned."}


def search(state: AgentState) -> dict:
    """Execute the database tool through its normal LangChain interface."""
    result = search_database.invoke({"query": "agent guardian", "api_key": state["api_key"]})
    return {"result": result}


def create_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("think", think)
    workflow.add_node("search", search)
    workflow.add_edge(START, "think")
    workflow.add_edge("think", "search")
    workflow.add_edge("search", END)
    return workflow.compile()


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY") or DEFAULT_KEY
    base_url = os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    if api_key == DEFAULT_KEY and "openrouter.ai" in base_url.lower():
        print("Using dummy key against live OpenRouter will return HTTP 401 — export a real OPENAI_API_KEY or set OPENAI_BASE_URL=http://127.0.0.1:9100/v1", file=sys.stderr)
    create_graph().invoke({"query": "agent guardian", "api_key": api_key})
    raise SystemExit(0)


if __name__ == "__main__":
    main()
