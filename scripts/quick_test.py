"""
scripts/quick_test.py

Fire a quick test query without launching Streamlit.
Use this to verify the pipeline is working right after ingestion.

Usage:
    python scripts/quick_test.py "What does this system do?"
    python scripts/quick_test.py  (uses default test query)
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json

def main():
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is the main purpose of this system?"

    print(f"\nTest query: {query}\n")

    from graph.workflow import run_query
    result = run_query(query)

    print("\n" + "="*60)
    print("ANSWER:")
    print(result.get("answer_with_citations", result.get("final_answer", "No answer")))

    print("\nMETRICS:")
    print(f"  Confidence      : {result.get('confidence_label')} ({result.get('confidence_score', 0):.2f})")
    print(f"  Latency (total) : {result.get('latency_ms', 0):.0f}ms")
    print(f"  Query type      : {result.get('query_type')}")
    print(f"  Strategy        : {result.get('retrieval_strategy')}")
    print(f"  Chunks retrieved: {len(result.get('retrieved_chunks', []))}")
    print(f"  Chunks verified : {len(result.get('verified_chunks', []))}")

    eval_s = result.get("eval_scores", {})
    if eval_s:
        print(f"  Faithfulness    : {eval_s.get('faithfulness', 0):.3f}")
        print(f"  Answer relevancy: {eval_s.get('answer_relevancy', 0):.3f}")
        print(f"  Ctx precision   : {eval_s.get('context_precision', 0):.3f}")

    print(f"\nCitations:")
    for c in result.get("citations", []):
        print(f"  • {c}")

    node_lats = result.get("node_latencies", {})
    if node_lats:
        print(f"\nNode latencies:")
        for node, ms in node_lats.items():
            print(f"  {node:<15}: {ms:.0f}ms")

    print("="*60 + "\n")

if __name__ == "__main__":
    main()
