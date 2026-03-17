"""
graph/workflow.py

Assembles the LangGraph StateGraph:
  router → retriever → verifier → synthesizer

LangSmith tracing is automatic when LANGCHAIN_TRACING_V2=true.
Every node invocation is logged as a traceable span.

Usage:
    from graph.workflow import get_workflow

    graph  = get_workflow()
    result = graph.invoke({"query": "What is the refund policy?"})
    print(result["final_answer"])
"""
import uuid
import time
from langgraph.graph import StateGraph, END

from agents.state       import AgentState
from agents.router      import router_node, route_decision
from agents.retriever   import retriever_node
from agents.verifier    import verifier_node
from agents.synthesizer import synthesizer_node
from telemetry.tracker  import log_query_to_app_insights


# ── Graph builder ─────────────────────────────────────────────────────────────
def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("router",      router_node)
    workflow.add_node("retriever",   retriever_node)
    workflow.add_node("verifier",    verifier_node)
    workflow.add_node("synthesizer", synthesizer_node)

    # Entry point
    workflow.set_entry_point("router")

    # Edges
    # Router uses a conditional edge (future-proof: could route to specialized nodes)
    workflow.add_conditional_edges(
        "router",
        route_decision,
        {
            "retriever": "retriever",
            # Add more targets here if you add specialized retrievers:
            # "code_retriever": "code_retriever",
        }
    )

    workflow.add_edge("retriever",   "verifier")
    workflow.add_edge("verifier",    "synthesizer")
    workflow.add_edge("synthesizer", END)

    return workflow


# ── Compiled graph singleton ──────────────────────────────────────────────────
_compiled_graph = None

def get_workflow():
    global _compiled_graph
    if _compiled_graph is None:
        graph = build_graph()
        _compiled_graph = graph.compile()
        print("[Workflow] LangGraph compiled successfully.")
    return _compiled_graph


# ── High-level query function ─────────────────────────────────────────────────
def run_query(query: str) -> AgentState:
    """
    Run a complete RAG query through the agent pipeline.
    Returns the final AgentState with all fields populated.

    This is the function to call from the Streamlit UI.
    """
    run_id = str(uuid.uuid4())
    start  = time.time()

    print(f"\n{'='*60}")
    print(f"[Query] {query[:100]}...")
    print(f"[Run ID] {run_id}")

    # Initial state
    initial_state: AgentState = {
        "query":        query,
        "run_id":       run_id,
        "node_latencies": {},
    }

    graph  = get_workflow()
    result = graph.invoke(
        initial_state,
        config={"run_name": f"rag-query-{run_id[:8]}"}  # shows in LangSmith
    )

    total_ms = (time.time() - start) * 1000
    result["latency_ms"] = total_ms

    print(f"[Query] Complete in {total_ms:.0f}ms | Confidence: {result.get('confidence_label','?')}")

    # Fire-and-forget telemetry to Azure App Insights
    try:
        log_query_to_app_insights(result)
    except Exception:
        pass  # don't fail the query if telemetry fails

    return result
