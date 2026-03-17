"""
agents/router.py

The Router Agent:
  - Classifies the user's query into a category
  - Picks the right retrieval strategy
  - Sets an optional OData filter to pre-filter Azure AI Search results

Query categories (adapt based on what data you receive tomorrow):
  policy      → HR policies, compliance rules, procedures
  regulation  → Legal/regulatory text (GDPR, ISO, SOC2)
  code        → Source code questions, architecture, debugging
  data        → Questions about datasets, metrics, structured data
  general     → Catch-all for anything that doesn't fit above
"""
import time
import json
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from config.settings import settings
from agents.state import AgentState


# ── LLM singleton ────────────────────────────────────────────────────────────
_llm: AzureChatOpenAI = None

def get_llm() -> AzureChatOpenAI:
    global _llm
    if _llm is None:
        _llm = AzureChatOpenAI(
            azure_endpoint   = settings.AZURE_OPENAI_ENDPOINT,
            api_key          = settings.AZURE_OPENAI_API_KEY,
            api_version      = settings.AZURE_OPENAI_API_VERSION,
            azure_deployment = settings.AZURE_OPENAI_DEPLOYMENT,
            temperature      = 0,     # deterministic classification
            max_tokens       = 256,
        )
    return _llm


# ── Router system prompt ─────────────────────────────────────────────────────
ROUTER_SYSTEM = """You are a query router for a RAG (Retrieval-Augmented Generation) system.
Your job is to classify the user's question and choose the best retrieval strategy.

AVAILABLE QUERY TYPES:
- policy      : Questions about internal company policies, HR rules, procedures, guidelines
- regulation  : Questions about external laws, standards, compliance (GDPR, ISO, HIPAA, etc.)
- code        : Questions about source code, software architecture, APIs, debugging, implementation
- data        : Questions about datasets, metrics, reports, tables, statistics, numbers
- general     : General knowledge or questions that don't fit above categories

RETRIEVAL STRATEGIES:
- hybrid      : Best for most queries — combines vector similarity + keyword BM25 search
- semantic    : Pure vector search — best for conceptual/abstract questions
- keyword     : Pure keyword search — best for specific terms, function names, IDs

RESPONSE FORMAT (JSON only, no markdown):
{
  "query_type": "<one of the types above>",
  "retrieval_strategy": "<hybrid|semantic|keyword>",
  "search_filter": "<OData filter string or null>",
  "reasoning": "<one sentence explaining your decision>"
}

FILTER EXAMPLES:
- For code questions: "doc_type eq 'code'"
- For policy docs:    "doc_type eq 'document' or doc_type eq 'pdf' or doc_type eq 'text'"
- For specific lang:  "language eq 'python'"
- No filter needed:   null

Be decisive. If unsure, use hybrid strategy with no filter."""


def router_node(state: AgentState) -> AgentState:
    """LangGraph node: classify query and set retrieval strategy."""
    t0    = time.time()
    query = state["query"]

    try:
        llm = get_llm()
        messages = [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Classify this query: {query}")
        ]
        response = llm.invoke(messages)
        text     = response.content.strip()

        # Parse JSON response
        # Strip any accidental markdown fences
        text = text.replace("```json", "").replace("```", "").strip()
        result = json.loads(text)

        query_type         = result.get("query_type", "general")
        retrieval_strategy = result.get("retrieval_strategy", "hybrid")
        search_filter      = result.get("search_filter")
        reasoning          = result.get("reasoning", "")

    except Exception as e:
        print(f"[Router] Error: {e} — falling back to defaults")
        query_type         = "general"
        retrieval_strategy = "hybrid"
        search_filter      = None
        reasoning          = f"Fallback due to error: {e}"

    elapsed = (time.time() - t0) * 1000
    print(f"[Router] type={query_type}, strategy={retrieval_strategy}, filter={search_filter} ({elapsed:.0f}ms)")

    return {
        **state,
        "query_type":         query_type,
        "retrieval_strategy": retrieval_strategy,
        "search_filter":      search_filter,
        "router_reasoning":   reasoning,
        "node_latencies":     {**state.get("node_latencies", {}), "router": elapsed},
    }


def route_decision(state: AgentState) -> str:
    """
    Conditional edge function for LangGraph.
    Currently all query types go to the same retriever node,
    but we could fan out to specialized retrievers here.
    """
    query_type = state.get("query_type", "general")
    # All types currently use the same retriever with different strategies.
    # To add a specialized code retriever: return "code_retriever" if query_type == "code"
    return "retriever"
