"""
scripts/run_eval.py

Runs the full pipeline against the golden evaluation dataset and prints RAGAS scores.
Use this during the hackathon to show judges a benchmark, not just live queries.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --golden-path data/golden_eval/golden_dataset.json
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import argparse
import time

from graph.workflow import run_query
from evaluation.ragas_eval import evaluate_batch


def run_live_eval(golden_path: str):
    """
    Run each golden question through the live pipeline,
    collect answers+contexts, then evaluate with RAGAS.
    This proves the evaluation is real — not pre-computed.
    """
    with open(golden_path, "r") as f:
        golden = json.load(f)

    print(f"\n[Eval] Running {len(golden)} golden questions through live pipeline...")
    results = []

    for i, item in enumerate(golden):
        question = item["question"]
        expected = item.get("ground_truth", "")
        print(f"\n  [{i+1}/{len(golden)}] {question[:80]}...")

        t0     = time.time()
        state  = run_query(question)
        elapsed = (time.time() - t0) * 1000

        results.append({
            "question":     question,
            "answer":       state.get("final_answer", ""),
            "contexts":     [c["content"] for c in state.get("verified_chunks", [])],
            "ground_truth": expected,
            "latency_ms":   elapsed,
            "confidence":   state.get("confidence_score", 0),
        })
        print(f"    → Confidence: {state.get('confidence_label','?')} | Latency: {elapsed:.0f}ms")

    # Save enriched results
    output_path = golden_path.replace(".json", "_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Eval] Results saved to: {output_path}")

    # Now run RAGAS on the collected results
    print("\n[Eval] Computing RAGAS metrics...")

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    from evaluation.ragas_eval import _get_ragas_llm

    ragas_llm, ragas_emb = _get_ragas_llm()
    for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
        if ragas_llm:
            metric.llm        = ragas_llm
            metric.embeddings = ragas_emb

    dataset = Dataset.from_dict({
        "question":     [r["question"]     for r in results],
        "answer":       [r["answer"]       for r in results],
        "contexts":     [r["contexts"]     for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    })

    scores = evaluate(dataset,
                      metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                      raise_exceptions=False)

    avg_latency = sum(r["latency_ms"] for r in results) / len(results)
    avg_conf    = sum(r["confidence"] for r in results) / len(results)

    print("\n" + "="*55)
    print("  BATCH EVALUATION RESULTS")
    print("="*55)
    print(f"  Questions evaluated : {len(results)}")
    print(f"  Avg latency (ms)    : {avg_latency:.0f}")
    print(f"  Avg confidence      : {avg_conf:.3f}")
    print(f"  Faithfulness        : {float(scores['faithfulness']):.4f}")
    print(f"  Answer relevancy    : {float(scores['answer_relevancy']):.4f}")
    print(f"  Context precision   : {float(scores['context_precision']):.4f}")
    print(f"  Context recall      : {float(scores['context_recall']):.4f}")
    print("="*55 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden-path", default="data/golden_eval/golden_dataset.json")
    args = parser.parse_args()
    run_live_eval(args.golden_path)
