# Issue I-03 Resolution: Pinned LangGraph Version & Boundary Interception

- **Date:** 2026-12-26
- **Owner:** Karunathilaka R.V.D. (`245517V` / Member M1)
- **SRS References:** `REQ-1.3`, `REQ-1.4`, `REQ-3.1`, `REQ-3.2`, `REQ-3.4`, `REQ-3.5`, `REQ-4.2`, `REQ-6.5`, `REQ-9.4`, Appendix C Issue `I-03`.

---

## 1. Pinned Version Range (`REQ-3.5`)

- **Declared Constant:** `SUPPORTED_LANGGRAPH = ">=1.0.0,<2.0.0"` in `src/agent_guardian/bootstrap/hooks/langgraph_adapter.py` and `pyproject.toml` (`[project.optional-dependencies] demo`).
- **Verified Runtime Versions:** `langgraph == 1.3.3` with `langchain-core == 1.9.5` on Python `3.12`.
- **Unsupported Version Handling (`REQ-1.4`, `REQ-3.5`):**
  - At startup, `install_langgraph_adapter()` inspects `importlib.metadata.version("langgraph")` (falling back to `langgraph.__version__`).
  - If the installed version falls outside `>=1.0.0,<2.0.0` (e.g., `0.2.x` or `2.0.0`), the adapter writes an explicit stderr warning naming the detected version and `SUPPORTED_LANGGRAPH`, skips patching, and returns `HookStatus(hook_name="langgraph", state="UNSUPPORTED_VERSION", ...)`.
  - `evaluate_hook_report()` downgrades the run to **`Coverage: REDUCED Level 1`** (never `FULL`).

---

## 2. Native Graph & Node Transition Boundary (`REQ-3.1`, `REQ-6.5`, `REQ-9.4`)

Inspection of `langgraph 1.x` (`langgraph.pregel`) confirmed:

1. **Graph Run Boundary (`Pregel.stream` & `Pregel.astream`):**
   - Both `CompiledStateGraph.invoke()` and `CompiledStateGraph.ainvoke()` delegate internally to `Pregel.stream()` and `Pregel.astream()`.
   - Wrapping `Pregel.stream` and `Pregel.astream` captures all four execution entry points (`invoke`, `ainvoke`, `stream`, `astream`) with zero user configuration.
   - **`phase="graph_end"` (`REQ-9.4`):** Emitted **only** when the Pregel stream generator completes naturally without an unhandled exception, early consumer `GeneratorExit`, or `GraphInterrupt` / `__interrupt__` pause.
2. **Node Execution Boundary (`langgraph.pregel._runner.{run_with_retry, arun_with_retry}`):**
   - Every user node task (`PregelExecutableTask`) executes through `run_with_retry` (sync / `Context`-copying thread pool) or `arun_with_retry` (async).
   - Internal Pregel tasks prefixed with `"__"` (such as `"__start__"`) are ignored so only user-defined graph nodes emit `NODE_TRANSITION` `enter` (`status="IN_PROGRESS"`, `duration_ms=None`) and `exit` (`status="SUCCESS"|"ERROR"`, `duration_ms >= 0`) pairs.
   - **`state_hash` Privacy & Progress (`REQ-4.2`, `REQ-6.5`):** Raw graph state is never serialized onto IPC or SQLite. Instead, `compute_state_hash()` and `compute_post_node_state_hash()` hash an in-memory structural summary before node execution and after merging non-routing `task.writes` onto `task.input`, enabling `REQ-6.5` state-progress detection (`exit_hash != enter_hash` iff state changed).

---

## 3. Tool Registration & Execution Boundaries (`REQ-3.2`, `REQ-3.4`, `I-03`)

Spike `I-03` confirmed that unattached LangChain callbacks do not fire on direct `tool.invoke(...)` calls (such as `demo/demo_agent.py` and `demo/loop_agent.py`), whereas patching `langchain_core.tools.BaseTool.invoke` and `BaseTool.ainvoke` intercepts **every** supported tool registration form **exactly once**:

| Tool Registration Form | Traversal Path | Events Emitted (`v1.1`) | Events Emitted (`v1.0`) |
| :--- | :--- | :--- | :--- |
| `@tool` decorated function | `StructuredTool` → `BaseTool.invoke` / `ainvoke` | `1 TOOL_START` + `1 TOOL_EXECUTION` | `1 TOOL_EXECUTION` |
| `StructuredTool.from_function` | `StructuredTool` → `BaseTool.invoke` / `ainvoke` | `1 TOOL_START` + `1 TOOL_EXECUTION` | `1 TOOL_EXECUTION` |
| Custom `BaseTool` subclass | `BaseTool.invoke` / `ainvoke` | `1 TOOL_START` + `1 TOOL_EXECUTION` | `1 TOOL_EXECUTION` |
| `langgraph.prebuilt.ToolNode` | Wraps plain functions in `StructuredTool`; `_execute_tool_sync` / `_execute_tool_async` call `BaseTool.invoke` / `ainvoke` | `1 TOOL_START` + `1 TOOL_EXECUTION` per tool call | `1 TOOL_EXECUTION` per tool call |

- **`correlation_id` & `operation_id` Pairing:** Under `v1.1`, `TOOL_START` is emitted prior to tool execution and paired with the post-call `TOOL_EXECUTION` via identical `correlation_id`, `step_id`, and `operation_id`.
- **4-Layer `ContextVar` Chain (`node -> tool -> sdk -> http`):** `node_context` binds the node's `correlation_id` and `step_id` as the parent of `tool_context`, `sdk_request_context`, and direct HTTP calls, while nested transport calls inside tools or SDKs carry `is_transport_detail=True` and `canonical_owner=False`.
