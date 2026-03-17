"""
ingest/embedder.py

Generates embeddings using Azure OpenAI text-embedding-ada-002.
Handles rate limits with retry + batching.
"""
import time
from typing import List
from openai import AzureOpenAI
from config.settings import settings

# Singleton client
_client: AzureOpenAI = None

def get_client() -> AzureOpenAI:
    global _client
    if _client is None:
        _client = AzureOpenAI(
            api_key         = settings.AZURE_OPENAI_API_KEY,
            api_version     = settings.AZURE_OPENAI_API_VERSION,
            azure_endpoint  = settings.AZURE_OPENAI_ENDPOINT,
        )
    return _client


def embed_text(text: str, retries: int = 3) -> List[float]:
    """Embed a single text string. Returns a 1536-dim vector."""
    text = text.replace("\n", " ").strip()
    if not text:
        return [0.0] * 1536  # zero vector for empty text

    client = get_client()
    for attempt in range(retries):
        try:
            response = client.embeddings.create(
                input  = text,
                model  = settings.AZURE_EMBEDDING_DEPLOYMENT
            )
            return response.data[0].embedding
        except Exception as e:
            wait = 2 ** attempt
            print(f"[Embedder] Attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
            time.sleep(wait)

    print(f"[Embedder] All retries failed for text snippet. Returning zero vector.")
    return [0.0] * 1536


def embed_batch(texts: List[str], batch_size: int = 16) -> List[List[float]]:
    """
    Embed a list of texts in batches.
    Azure OpenAI limit: 16 texts per request, 1 request per second roughly.
    """
    client   = get_client()
    vectors  = []
    total    = len(texts)

    for i in range(0, total, batch_size):
        batch     = texts[i:i + batch_size]
        batch_idx = i // batch_size + 1
        total_b   = (total + batch_size - 1) // batch_size

        print(f"  Embedding batch {batch_idx}/{total_b} ({len(batch)} texts)...")

        # Clean texts
        cleaned = [t.replace("\n", " ").strip() or " " for t in batch]

        for attempt in range(3):
            try:
                response = client.embeddings.create(
                    input = cleaned,
                    model = settings.AZURE_EMBEDDING_DEPLOYMENT
                )
                batch_vectors = [item.embedding for item in sorted(
                    response.data, key=lambda x: x.index
                )]
                vectors.extend(batch_vectors)
                time.sleep(0.2)  # gentle rate limiting
                break
            except Exception as e:
                wait = 2 ** attempt + 1
                print(f"  [Embedder] Batch {batch_idx} attempt {attempt+1} failed: {e}. Waiting {wait}s")
                time.sleep(wait)
        else:
            # All retries failed — use zero vectors for this batch
            print(f"  [Embedder] Batch {batch_idx} completely failed. Using zero vectors.")
            vectors.extend([[0.0] * 1536] * len(batch))

    return vectors
