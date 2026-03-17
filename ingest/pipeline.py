"""
ingest/pipeline.py

Full ingestion pipeline: load → chunk → embed → index.
Run this once at the start of the hackathon after receiving data.

Usage:
    python -m ingest.pipeline --data-dir ./data/resources
    python -m ingest.pipeline --data-dir ./data/resources --recreate-index
"""
import time
import argparse
from typing import Optional

from ingest.loaders   import load_directory
from ingest.chunker   import chunk_documents
from ingest.embedder  import embed_batch
from ingest.indexer   import create_index, upload_chunks, get_index_stats
from config.settings  import settings


def run_pipeline(
    data_dir: str,
    recreate_index: bool = True,
    verbose: bool = True,
) -> dict:
    """
    End-to-end ingestion.
    Returns a summary dict with counts and timing.
    """
    start_time = time.time()
    summary    = {}

    settings.validate()
    print("\n" + "="*60)
    print("  RAG INGESTION PIPELINE")
    print("="*60)

    # ── Step 1: Create index ─────────────────────────────────────
    if recreate_index:
        print("\n[Step 1/4] Creating Azure AI Search index...")
        create_index()
    else:
        print("\n[Step 1/4] Skipping index creation (using existing)")

    # ── Step 2: Load documents ───────────────────────────────────
    print(f"\n[Step 2/4] Loading documents from: {data_dir}")
    docs = load_directory(data_dir, recursive=True)
    summary["docs_loaded"] = len(docs)

    if not docs:
        print("[Pipeline] No documents found. Check your data directory.")
        return summary

    # Print what was found
    from collections import Counter
    type_counts = Counter(d["doc_type"] for d in docs)
    print(f"  Document types found: {dict(type_counts)}")

    # ── Step 3: Chunk documents ──────────────────────────────────
    print(f"\n[Step 3/4] Chunking {len(docs)} documents...")
    chunks = chunk_documents(docs)
    summary["chunks_created"] = len(chunks)

    # ── Step 4: Embed and index ──────────────────────────────────
    print(f"\n[Step 4/4] Embedding {len(chunks)} chunks...")
    texts   = [c["content"] for c in chunks]
    vectors = embed_batch(texts)

    print(f"\n  Uploading to Azure AI Search...")
    uploaded = upload_chunks(chunks, vectors)
    summary["chunks_indexed"] = uploaded

    # ── Final stats ──────────────────────────────────────────────
    elapsed = time.time() - start_time
    summary["elapsed_seconds"] = round(elapsed, 1)

    try:
        stats = get_index_stats()
        summary["index_doc_count"] = stats["document_count"]
    except Exception:
        pass

    print("\n" + "="*60)
    print("  INGESTION COMPLETE")
    print("="*60)
    print(f"  Documents loaded : {summary['docs_loaded']}")
    print(f"  Chunks created   : {summary['chunks_created']}")
    print(f"  Chunks indexed   : {summary['chunks_indexed']}")
    print(f"  Time elapsed     : {summary['elapsed_seconds']}s")
    print("="*60 + "\n")

    return summary


# ── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Ingestion Pipeline")
    parser.add_argument("--data-dir",       required=True, help="Path to data directory")
    parser.add_argument("--recreate-index", action="store_true", default=True,
                        help="Delete and recreate the index before ingestion")
    args = parser.parse_args()

    run_pipeline(
        data_dir        = args.data_dir,
        recreate_index  = args.recreate_index,
    )
