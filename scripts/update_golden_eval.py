"""
scripts/update_golden_eval.py

AFTER ingestion: auto-generates a golden evaluation dataset by asking GPT-4o
to write questions + expected answers from the indexed content.

Run this right after ingestion so your RAGAS evaluation has real Q&A pairs
matched to the actual data you received.

Usage:
    python scripts/update_golden_eval.py
    python scripts/update_golden_eval.py --num-questions 15
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import argparse
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from config.settings import settings
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential


GEN_SYSTEM = """You are a test dataset generator for RAG evaluation.
Given a document chunk, generate {n} questions that:
1. Can be answered from the chunk content
2. Range from simple fact lookup to multi-step reasoning
3. Cover different aspects of the content

Respond ONLY in JSON (no markdown):
[
  {"question": "...", "answer": "..."},
  ...
]
The answer must be derivable from the provided text only."""


def fetch_sample_chunks(n: int = 20):
    """Fetch a sample of indexed chunks to generate questions from."""
    client = SearchClient(
        endpoint   = settings.AZURE_SEARCH_ENDPOINT,
        index_name = settings.AZURE_SEARCH_INDEX_NAME,
        credential = AzureKeyCredential(settings.AZURE_SEARCH_KEY),
    )
    results = client.search(
        search_text = "*",
        top         = n,
        select      = ["content", "source", "doc_type"],
    )
    return list(results)


def generate_golden_dataset(num_questions: int = 15, output_path: str = "data/golden_eval/golden_dataset.json"):
    print(f"\n[GoldenGen] Fetching sample chunks from index...")
    chunks = fetch_sample_chunks(n=30)

    if not chunks:
        print("[GoldenGen] No chunks found — run ingestion first!")
        return

    llm = AzureChatOpenAI(
        azure_endpoint   = settings.AZURE_OPENAI_ENDPOINT,
        api_key          = settings.AZURE_OPENAI_API_KEY,
        api_version      = settings.AZURE_OPENAI_API_VERSION,
        azure_deployment = settings.AZURE_OPENAI_DEPLOYMENT,
        temperature      = 0.7,
        max_tokens       = 1024,
    )

    golden = []
    # Pick diverse chunks — spread across different sources
    selected = chunks[:min(num_questions, len(chunks))]

    for i, chunk in enumerate(selected):
        print(f"  Generating Q&A for chunk {i+1}/{len(selected)} from '{chunk['source']}'...")
        content = chunk["content"][:800]  # limit to avoid token overflow

        try:
            response = llm.invoke([
                SystemMessage(content=GEN_SYSTEM.format(n=1)),
                HumanMessage(content=f"Document chunk:\n{content}")
            ])
            text = response.content.strip().replace("```json","").replace("```","")
            pairs = json.loads(text)
            for pair in pairs:
                golden.append({
                    "question":     pair["question"],
                    "ground_truth": pair["answer"],
                    "source":       chunk["source"],
                    "doc_type":     chunk.get("doc_type", ""),
                })
        except Exception as e:
            print(f"    [GoldenGen] Failed for chunk {i+1}: {e}")

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(golden[:num_questions], f, indent=2)

    print(f"\n[GoldenGen] Generated {len(golden)} Q&A pairs → {output_path}")
    print("[GoldenGen] Now run: python scripts/run_eval.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-questions", type=int, default=15)
    parser.add_argument("--output", default="data/golden_eval/golden_dataset.json")
    args = parser.parse_args()
    generate_golden_dataset(args.num_questions, args.output)
