"""
agents/synthesizer.py

The Synthesizer Agent:
  - Constructs a grounded prompt from verified chunks
  - Calls GPT-4o via Azure AI Foundry
  - Returns a final answer with inline citations
  - Computes final composite confidence score

CRITICAL: The synthesizer is instructed to ONLY use information from the context.
It must flag when it cannot find an answer in the retrieved documents.
"""
import time
from typing import List, Dict, Any

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from config.settings import settings
from agents.state    import AgentState
from evaluation.ragas_eval import evaluate_response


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
            temperature      = 0.1,   # slight creativity, mostly factual
            max_tokens       = 1024,
        )
    return _llm


# ── System prompts (adapt based on query type) ───────────────────────────────

BASE_SYSTEM = """You are an intelligent assistant that answers questions strictly using the provided context.

CRITICAL RULES:
1. ONLY use information from the provided context. Never add outside knowledge.
2. If the context doesn't contain enough information, say: "I don't have sufficient information in my knowledge base to answer this fully. Based on what I found: [partial info]."
3. Always cite your sources inline using [Source: filename] format.
4. Be precise and structured in your answer.
5. If you see conflicting information across sources, acknowledge the conflict.

ANSWER FORMAT:
- Start with a direct answer to the question
- Support with details from context
- End with "Sources consulted: [list]" if multiple sources used"""

CODE_SYSTEM = """You are a technical assistant specializing in code analysis and software architecture.
Answer questions strictly from the provided code context.

CRITICAL RULES:
1. ONLY explain code that is present in the context. Never invent function behavior.
2. When referencing code, quote relevant snippets using code blocks.
3. Explain what the code DOES and WHY, not just HOW.
4. If asked about something not in the codebase context, say so explicitly.
5. Cite specific files: [Source: filename.py, line ~N]

When explaining code: 
  - Identify the purpose of the function/class
  - List inputs and outputs
  - Note any important patterns, dependencies, or potential issues"""

DATA_SYSTEM = """You are a data analyst assistant. Answer questions strictly from the provided data context.

CRITICAL RULES:
1. Report exact numbers from the data. Never estimate or round unless asked.
2. When referencing data, specify which table/column/row the data comes from.
3. If asked to compare, only compare values that are both present in context.
4. Acknowledge if data appears incomplete or has gaps.
5. Cite data source: [Source: filename, row/column reference]"""


def get_system_prompt(query_type: str) -> str:
    if query_type == "code":   return CODE_SYSTEM
    if query_type == "data":   return DATA_SYSTEM
    return BASE_SYSTEM


def build_context_string(chunks: List[Dict[str, Any]]) -> str:
    """Format verified chunks into a clean context block for the prompt."""
    if not chunks:
        return "No relevant context found."

    parts = []
    for i, chunk in enumerate(chunks, 1):
        source   = chunk["source"]
        doc_type = chunk.get("doc_type", "")
        language = chunk.get("language", "")
        content  = chunk["content"]

        if doc_type == "code" and language:
            header = f"[Context {i}] Source: {source} (Code — {language})"
            parts.append(f"{header}\n```{language}\n{content}\n```")
        else:
            header = f"[Context {i}] Source: {source}"
            parts.append(f"{header}\n{content}")

    return "\n\n" + "─"*60 + "\n\n".join(parts) + "\n\n" + "─"*60


def compute_final_confidence(
    prelim_confidence: float,
    eval_scores: Dict[str, float],
) -> Dict[str, Any]:
    """Final confidence = weighted blend of verifier score + RAGAS scores."""
    faithfulness = eval_scores.get("faithfulness", 0.5)
    relevancy    = eval_scores.get("answer_relevancy", 0.5)

    final = (
        prelim_confidence  * 0.4 +
        faithfulness       * 0.4 +
        relevancy          * 0.2
    )
    final = round(min(final, 1.0), 3)

    if final >= 0.75:
        label = "High"
    elif final >= 0.50:
        label = "Medium"
    else:
        label = "Low"

    return {"score": final, "label": label}


# ── LangGraph node ───────────────────────────────────────────────────────────

def synthesizer_node(state: AgentState) -> AgentState:
    """LangGraph node: generate the final grounded answer."""
    t0 = time.time()

    query          = state["query"]
    query_type     = state.get("query_type", "general")
    verified_chunks = state.get("verified_chunks", [])
    citations      = state.get("citations", [])
    prelim_conf    = state.get("preliminary_confidence", 0.5)

    # ── Build prompt ─────────────────────────────────────────────
    context_str  = build_context_string(verified_chunks)
    system_prompt = get_system_prompt(query_type)

    user_prompt = (
        f"QUESTION: {query}\n\n"
        f"CONTEXT:\n{context_str}\n\n"
        f"Answer the question using ONLY the context above. "
        f"Cite sources as [Source: filename]. "
        f"If insufficient context, say so explicitly."
    )

    # ── Call LLM ─────────────────────────────────────────────────
    answer      = ""
    token_count = 0

    try:
        llm = get_llm()
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])
        answer      = response.content
        token_count = response.response_metadata.get("token_usage", {}).get("total_tokens", 0)
        print(f"[Synthesizer] Generated answer ({token_count} tokens)")

    except Exception as e:
        print(f"[Synthesizer] LLM call failed: {e}")
        answer = f"I encountered an error generating a response: {e}"

    # ── Append citations block ────────────────────────────────────
    if citations:
        citation_block = "\n\n**Sources consulted:**\n" + "\n".join(f"• {c}" for c in citations)
        answer_with_citations = answer + citation_block
    else:
        answer_with_citations = answer

    # ── RAGAS evaluation ─────────────────────────────────────────
    contexts = [c["content"] for c in verified_chunks]
    eval_scores = evaluate_response(
        question = query,
        answer   = answer,
        contexts = contexts,
    )
    print(f"[Synthesizer] RAGAS scores: {eval_scores}")

    # ── Final confidence ─────────────────────────────────────────
    conf_result = compute_final_confidence(prelim_conf, eval_scores)

    elapsed = (time.time() - t0) * 1000
    total_elapsed = sum(state.get("node_latencies", {}).values()) + elapsed

    print(f"[Synthesizer] Done. Confidence: {conf_result['label']} ({conf_result['score']})")

    return {
        **state,
        "final_answer":           answer,
        "answer_with_citations":  answer_with_citations,
        "token_count":            token_count,
        "eval_scores":            eval_scores,
        "confidence_score":       conf_result["score"],
        "confidence_label":       conf_result["label"],
        "latency_ms":             total_elapsed,
        "node_latencies": {**state.get("node_latencies", {}), "synthesizer": elapsed},
    }
