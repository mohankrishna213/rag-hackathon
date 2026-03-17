"""
ingest/indexer.py

Creates the Azure AI Search index schema and uploads chunks with vectors.
Index supports:
  - Vector search (cosine similarity)
  - BM25 full-text search
  - Semantic reranking
  - Filtering by doc_type, language, source
"""
import json
import uuid
import time
from typing import List, Dict, Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex, SearchField, SearchFieldDataType,
    SimpleField, SearchableField,
    VectorSearch, HnswAlgorithmConfiguration, VectorSearchProfile,
    SemanticConfiguration, SemanticSearch, SemanticPrioritizedFields,
    SemanticField,
)

from config.settings import settings


def get_index_client() -> SearchIndexClient:
    return SearchIndexClient(
        endpoint   = settings.AZURE_SEARCH_ENDPOINT,
        credential = AzureKeyCredential(settings.AZURE_SEARCH_KEY),
    )


def get_search_client() -> SearchClient:
    return SearchClient(
        endpoint     = settings.AZURE_SEARCH_ENDPOINT,
        index_name   = settings.AZURE_SEARCH_INDEX_NAME,
        credential   = AzureKeyCredential(settings.AZURE_SEARCH_KEY),
    )


def create_index():
    """
    Creates the Azure AI Search index with:
    - content_vector (1536 dims, HNSW cosine)
    - Semantic configuration for reranking
    - Filterable fields: doc_type, language, source
    """
    index_client = get_index_client()
    index_name   = settings.AZURE_SEARCH_INDEX_NAME

    fields = [
        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True,
            filterable=True,
        ),
        SearchableField(
            name="content",
            type=SearchFieldDataType.String,
            analyzer_name="en.microsoft",
        ),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=1536,
            vector_search_profile_name="hnswProfile",
        ),
        SimpleField(name="source",      type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="filepath",    type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="doc_type",    type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="language",    type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32,  filterable=True, sortable=True),
        SimpleField(name="chunk_total", type=SearchFieldDataType.Int32),
        SearchableField(name="metadata", type=SearchFieldDataType.String),  # JSON string
    ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(name="hnsw", parameters={"m": 4, "efConstruction": 400})
        ],
        profiles=[
            VectorSearchProfile(name="hnswProfile", algorithm_configuration_name="hnsw")
        ],
    )

    semantic_config = SemanticConfiguration(
        name="semantic-config",
        prioritized_fields=SemanticPrioritizedFields(
            content_fields=[SemanticField(field_name="content")],
        )
    )
    semantic_search = SemanticSearch(configurations=[semantic_config])

    index = SearchIndex(
        name           = index_name,
        fields         = fields,
        vector_search  = vector_search,
        semantic_search = semantic_search,
    )

    try:
        existing = index_client.get_index(index_name)
        print(f"[Indexer] Index '{index_name}' already exists. Deleting and recreating...")
        index_client.delete_index(index_name)
        time.sleep(2)
    except Exception:
        print(f"[Indexer] Creating new index '{index_name}'...")

    index_client.create_index(index)
    print(f"[Indexer] Index '{index_name}' created successfully.")


def upload_chunks(chunks: List[Dict[str, Any]], vectors: List[List[float]], batch_size: int = 100):
    """
    Upload chunks with their embeddings to Azure AI Search.
    
    chunks:  list from chunker.py
    vectors: parallel list of embedding vectors from embedder.py
    """
    search_client = get_search_client()
    documents     = []

    for chunk, vector in zip(chunks, vectors):
        doc = {
            "id":            str(uuid.uuid4()),
            "content":       chunk["content"],
            "content_vector": vector,
            "source":        chunk["source"],
            "filepath":      chunk.get("filepath", ""),
            "doc_type":      chunk["doc_type"],
            "language":      chunk.get("language", ""),
            "chunk_index":   chunk["chunk_index"],
            "chunk_total":   chunk["chunk_total"],
            "metadata":      json.dumps(chunk.get("metadata", {})),
        }
        documents.append(doc)

    total    = len(documents)
    uploaded = 0

    for i in range(0, total, batch_size):
        batch   = documents[i:i + batch_size]
        results = search_client.upload_documents(batch)
        success = sum(1 for r in results if r.succeeded)
        uploaded += success
        print(f"  [Indexer] Uploaded batch {i//batch_size + 1}: {success}/{len(batch)} docs")

    print(f"[Indexer] Total uploaded: {uploaded}/{total} chunks")
    return uploaded


def get_index_stats() -> Dict[str, Any]:
    """Return current index document count."""
    index_client = get_index_client()
    stats = index_client.get_index_statistics(settings.AZURE_SEARCH_INDEX_NAME)
    return {
        "document_count": stats.document_count,
        "storage_size_bytes": stats.storage_size,
    }
