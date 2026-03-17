"""
agents/state.py

The shared state object that flows through every LangGraph node.
Every field is optional (with defaults) so nodes can add to it incrementally.
"""
from typing import TypedDict, List, Dict, Any, Optional


class AgentState(TypedDict, total=False):
    # ── Input ────────────────────────────────────────────────────
    query:              str             # original user question

    # ── Router output ────────────────────────────────────────────
    query_type:         str             # "policy" | "code" | "data" | "regulation" | "general"
    retrieval_strategy: str             # "semantic" | "hybrid" | "keyword"
    search_filter:      Optional[str]   # OData filter for Azure Search (e.g. "doc_type eq 'code'")
    router_reasoning:   str             # LLM reasoning for classification

    # ── Retriever output ─────────────────────────────────────────
    retrieved_chunks:   List[Dict[str, Any]]  # raw chunks from Azure AI Search

    # ── Verifier output ──────────────────────────────────────────
    verified_chunks:    List[Dict[str, Any]]  # filtered chunks above confidence threshold
    citations:          List[str]             # formatted citation strings for UI
    preliminary_confidence: float             # verifier's pre-synthesis confidence (0-1)

    # ── Synthesizer output ───────────────────────────────────────
    final_answer:       str             # full answer text
    answer_with_citations: str          # answer text with inline [Source: X] markers
    token_count:        int             # tokens used in synthesis call

    # ── Evaluation output ────────────────────────────────────────
    eval_scores:        Dict[str, float]  # RAGAS scores
    confidence_score:   float             # composite final confidence (0-1)
    confidence_label:   str              # "High" | "Medium" | "Low"

    # ── Telemetry ────────────────────────────────────────────────
    latency_ms:         float
    node_latencies:     Dict[str, float]  # per-node timing
    run_id:             str               # LangSmith run ID

    # ── Error handling ───────────────────────────────────────────
    error:              Optional[str]
