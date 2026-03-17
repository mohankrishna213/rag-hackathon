"""
agents/retriever.py

The Retriever Agent:
  - Embeds the query using Azure OpenAI
  - Runs hybrid search (vector + BM25 + semantic reranking) on Azure AI Search
  - Returns top-K chunks with scores and metadata

Retrieval strategy selected by Router:
  hybrid   → vector + BM25 + semantic reranker (BEST for most queries)
  semantic → vector only (good for abstract/conceptual questions)
  keyword  → BM25 only (good for exact term matching: function names, IDs)
"""
import time
from typing import List, Dict, Any, Optional

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery, QueryType

from config.settings import settings
from ingest.embedder import embed_text
from agents.state    import AgentState


# ── Search client singleton ──────────────────────────────────────────────────
_search_client: SearchClient = None

def get_search_client() -> SearchClient:
    global _search_client
    if _search_client is None:
        _search_client = SearchClient(
            endpoint     = settings.AZURE_SEARCH_ENDPOINT,
            index_name   = settings.AZURE_SEARCH_INDEX_NAME,
            credential   = AzureKeyCredential(settings.AZURE_SEARCH_KEY),
        )
    return _search_client


# ── Search functions ─────────────────────────────────────────────────────────

def hybrid_search(
    query: str,
    query_vector: List[float],
    top_k: int = 5,
    filter_expr: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Hybrid search: BM25 (keyword) + vector + semantic reranking.
    This is the most powerful retrieval mode. Use by default.
    """
    client = get_search_client()

    vector_query = VectorizedQuery(
        vector                  = query_vector,
        k_nearest_neighbors     = top_k * 2,   # over-fetch, reranker will trim
        fields                  = "content_vector",
        exhaustive              = True,
    )

    results = client.search(
        search_text             = query,          # BM25 keyword component
        vector_queries          = [vector_query],  # semantic vector component
        query_type              = QueryType.SEMANTIC,
        semantic_configuration_name = "semantic-config",
        top                     = top_k,
        filter                  = filter_expr,
        select                  = ["id", "content", "source", "filepath",
                                   "doc_type", "language", "chunk_index", "chunk_total"],
    )

    return _format_results(results)


def semantic_search(
    query_vector: List[float],
    top_k: int = 5,
    filter_expr: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Pure vector search — no keyword component."""
    client = get_search_client()

    vector_query = VectorizedQuery(
        vector              = query_vector,
        k_nearest_neighbors = top_k,
        fields              = "content_vector",
        exhaustive          = True,
    )

    results = client.search(
        search_text   = None,
        vector_queries = [vector_query],
        top            = top_k,
        filter         = filter_expr,
        select         = ["id", "content", "source", "filepath",
                          "doc_type", "language", "chunk_index", "chunk_total"],
    )

    return _format_results(results)


def keyword_search(
    query: str,
    top_k: int = 5,
    filter_expr: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Pure BM25 keyword search — no vectors."""
    client = get_search_client()

    results = client.search(
        search_text = query,
        top         = top_k,
        filter      = filter_expr,
        select      = ["id", "content", "source", "filepath",
                       "doc_type", "language", "chunk_index", "chunk_total"],
    )

    return _format_results(results)


def _format_results(results) -> List[Dict[str, Any]]:
    """Convert Azure Search results to a clean list of dicts."""
    chunks = []
    for r in results:
        chunk = {
            "id":           r.get("id", ""),
            "content":      r.get("content", ""),
            "source":       r.get("source", "unknown"),
            "filepath":     r.get("filepath", ""),
            "doc_type":     r.get("doc_type", ""),
            "language":     r.get("language", ""),
            "chunk_index":  r.get("chunk_index", 0),
            "chunk_total":  r.get("chunk_total", 1),
            # Score: semantic reranker score is best (0-4), fall back to search score
            "score":        r.get("@search.reranker_score") or r.get("@search.score", 0.0),
        }
        chunks.append(chunk)
    return chunks


# ── LangGraph node ───────────────────────────────────────────────────────────

def retriever_node(state: AgentState) -> AgentState:
    """LangGraph node: execute search and return raw chunks."""
    t0 = time.time()

    query              = state["query"]
    strategy           = state.get("retrieval_strategy", "hybrid")
    search_filter      = state.get("search_filter")
    top_k              = settings.MAX_RETRIEVED_CHUNKS

    try:
        # Always embed — needed for hybrid and semantic
        print(f"[Retriever] Embedding query...")
        query_vector = embed_text(query)

        print(f"[Retriever] Running {strategy} search (filter={search_filter})...")

        if strategy == "semantic":
            chunks = semantic_search(query_vector, top_k=top_k, filter_expr=search_filter)
        elif strategy == "keyword":
            chunks = keyword_search(query, top_k=top_k, filter_expr=search_filter)
        else:
            chunks = hybrid_search(query, query_vector, top_k=top_k, filter_expr=search_filter)

        print(f"[Retriever] Retrieved {len(chunks)} chunks. Scores: {[round(c['score'],3) for c in chunks]}")

    except Exception as e:
        print(f"[Retriever] Error: {e}")
        chunks = []

    elapsed = (time.time() - t0) * 1000

    return {
        **state,
        "retrieved_chunks": chunks,
        "node_latencies": {**state.get("node_latencies", {}), "retriever": elapsed},
    }
