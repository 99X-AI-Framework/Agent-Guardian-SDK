"""Demo Agent using LangGraph, OpenAI SDK, and LangChain tool.

CRITICAL: NO Agent Guardian imports!
This agent models an ordinary, unmodified AI application.
"""

import os
import sys
from typing import Optional, TypedDict

import httpx
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from openai import OpenAI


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


class AgentState(TypedDict):
    query: str
    api_key: str
    thought: Optional[str]
    result: Optional[str]


def think(state: AgentState) -> dict:
    """Think node: calls OpenAI SDK to determine search action."""
    base_url = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    api_key = os.environ.get("OPENAI_API_KEY", "dummy-api-key")
    client = OpenAI(base_url=base_url, api_key=api_key)

    response = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {
                "role": "user",
                "content": f"Plan search query for: {state.get('query', 'agent guardian')}",
            }
        ],
    )
    thought_content = response.choices[0].message.content or "Executing search query."
    return {"thought": thought_content}


def search(state: AgentState) -> dict:
    """Search node: invokes search_database tool via tool.invoke so callbacks fire."""
    tool_input = {
        "query": state.get("query", "agent guardian"),
        "api_key": state.get("api_key", "secret-key-12345"),
    }
    result_text = search_database.invoke(tool_input)
    return {"result": result_text}


def create_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("think", think)
    workflow.add_node("search", search)
    workflow.add_edge(START, "think")
    workflow.add_edge("think", "search")
    workflow.add_edge("search", END)
    return workflow.compile()


def main():
    api_key = os.environ.get("AGENT_API_KEY", "secret-agent-key-xyz")
    app = create_graph()
    initial_state: AgentState = {
        "query": "agent guardian",
        "api_key": api_key,
        "thought": None,
        "result": None,
    }
    app.invoke(initial_state)
    sys.exit(0)


if __name__ == "__main__":
    main()
