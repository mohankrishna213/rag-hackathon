"""
ingest/chunker.py

Smart chunking — different strategies per document type.

- Text/PDF/DOCX  → recursive character splitter (preserves paragraph structure)
- Code files     → function/class aware splitter (splits at def/class boundaries)
- Tabular/JSON   → row-aware splitter (keeps logical units together)
- Markdown       → header-aware splitter

Each chunk carries its parent doc metadata so retrieval is traceable.
"""
import re
import json
from typing import List, Dict, Any
from config.settings import settings


# ── Token estimator (rough, no tokenizer needed) ─────────────────────────────
def estimate_tokens(text: str) -> int:
    return len(text) // 4   # ~4 chars per token for English


# ── Generic recursive text splitter ─────────────────────────────────────────
def recursive_split(
    text: str,
    chunk_size: int  = None,
    chunk_overlap: int = None,
    separators: List[str] = None,
) -> List[str]:
    chunk_size    = chunk_size    or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
    separators    = separators    or ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, sep_index: int) -> List[str]:
        if estimate_tokens(text) <= chunk_size:
            return [text] if text.strip() else []
        if sep_index >= len(separators):
            # Force-split by character count
            step = chunk_size * 4
            return [text[i:i+step] for i in range(0, len(text), step - chunk_overlap * 4)]

        sep    = separators[sep_index]
        splits = text.split(sep) if sep else list(text)
        chunks, current = [], ""

        for s in splits:
            candidate = (current + sep + s).strip() if current else s.strip()
            if estimate_tokens(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if estimate_tokens(s) > chunk_size:
                    chunks.extend(_split(s, sep_index + 1))
                    current = ""
                else:
                    current = s

        if current:
            chunks.append(current)

        # Apply overlap: prepend tail of previous chunk to next
        overlapped = []
        for i, chunk in enumerate(chunks):
            if i > 0 and chunk_overlap > 0:
                prev_tail = chunks[i-1].split()[-chunk_overlap:]
                chunk     = " ".join(prev_tail) + " " + chunk
            overlapped.append(chunk.strip())

        return overlapped

    return _split(text, 0)


# ── Code-aware splitter ──────────────────────────────────────────────────────
def code_split(text: str, language: str = "") -> List[str]:
    """
    Splits code at function and class boundaries.
    Falls back to recursive_split if no boundaries found.
    """
    # Patterns that mark a logical code boundary
    boundary_patterns = [
        r"(?=\ndef )",         # Python function
        r"(?=\nclass )",       # Python class
        r"(?=\nasync def )",   # Python async function
        r"(?=\nfunction )",    # JS function
        r"(?=\nconst .+ = \()", # JS arrow function
        r"(?=\npublic |(?=\nprivate )|(?=\nprotected ))",  # Java/C#
        r"(?=\nfunc )",        # Go
        r"(?=\nfn )",          # Rust
    ]

    combined = "|".join(boundary_patterns)
    parts    = re.split(combined, text)
    parts    = [p.strip() for p in parts if p.strip()]

    chunks = []
    for part in parts:
        if estimate_tokens(part) <= settings.CHUNK_SIZE:
            chunks.append(part)
        else:
            # Large function — split further
            chunks.extend(recursive_split(part, separators=["\n\n", "\n"]))

    return chunks if chunks else recursive_split(text)


# ── Markdown header-aware splitter ──────────────────────────────────────────
def markdown_split(text: str) -> List[str]:
    """Split at # / ## / ### headers, keeping the header with its content."""
    sections = re.split(r"(?=\n#{1,3} )", text)
    chunks   = []
    for section in sections:
        if estimate_tokens(section) <= settings.CHUNK_SIZE:
            if section.strip():
                chunks.append(section.strip())
        else:
            chunks.extend(recursive_split(section))
    return chunks


# ── JSON / structured splitter ───────────────────────────────────────────────
def structured_split(text: str) -> List[str]:
    """
    For JSON files: if it's a list, each item becomes a chunk.
    For nested objects: split by top-level keys.
    Falls back to recursive_split.
    """
    try:
        data = json.loads(text)
        if isinstance(data, list):
            chunks = []
            batch, batch_tokens = [], 0
            for item in data:
                item_str = json.dumps(item, indent=2)
                t = estimate_tokens(item_str)
                if batch_tokens + t > settings.CHUNK_SIZE and batch:
                    chunks.append("\n".join(json.dumps(b, indent=2) for b in batch))
                    batch, batch_tokens = [], 0
                batch.append(item)
                batch_tokens += t
            if batch:
                chunks.append("\n".join(json.dumps(b, indent=2) for b in batch))
            return chunks

        elif isinstance(data, dict):
            chunks = []
            for key, val in data.items():
                chunk_str = json.dumps({key: val}, indent=2)
                if estimate_tokens(chunk_str) <= settings.CHUNK_SIZE:
                    chunks.append(chunk_str)
                else:
                    chunks.extend(recursive_split(chunk_str))
            return chunks
    except Exception:
        pass
    return recursive_split(text)


# ── CSV / tabular splitter ───────────────────────────────────────────────────
def tabular_split(text: str) -> List[str]:
    """Keep header + N rows per chunk so each chunk is independently meaningful."""
    lines  = text.strip().split("\n")
    if not lines:
        return []

    header = lines[0]
    rows   = lines[1:]
    chunks, current_rows, current_tokens = [], [], estimate_tokens(header)

    for row in rows:
        t = estimate_tokens(row)
        if current_tokens + t > settings.CHUNK_SIZE * 4 and current_rows:
            chunks.append(header + "\n" + "\n".join(current_rows))
            current_rows, current_tokens = [], estimate_tokens(header)
        current_rows.append(row)
        current_tokens += t

    if current_rows:
        chunks.append(header + "\n" + "\n".join(current_rows))

    return chunks


# ── Main dispatcher ──────────────────────────────────────────────────────────
def chunk_document(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Takes a loaded document dict and returns a list of chunk dicts.
    Each chunk dict:
    {
        content     : str,
        source      : str,
        doc_type    : str,
        language    : str,
        chunk_index : int,
        chunk_total : int,
        metadata    : dict   (extra info for filtering)
    }
    """
    content  = doc["content"]
    doc_type = doc["doc_type"]
    language = doc.get("language", "")

    # Choose splitting strategy
    if doc_type == "code":
        raw_chunks = code_split(content, language)
    elif doc_type == "structured":
        raw_chunks = structured_split(content)
    elif doc_type == "tabular":
        raw_chunks = tabular_split(content)
    elif doc_type == "text" and doc["extension"] == ".md":
        raw_chunks = markdown_split(content)
    else:
        raw_chunks = recursive_split(content)

    # Remove empty chunks
    raw_chunks = [c for c in raw_chunks if c.strip()]

    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        chunks.append({
            "content":     chunk_text,
            "source":      doc["source"],
            "filepath":    doc.get("filepath", ""),
            "doc_type":    doc_type,
            "language":    language,
            "chunk_index": i,
            "chunk_total": len(raw_chunks),
            "metadata": {
                "extension": doc.get("extension", ""),
                "language":  language,
                "doc_type":  doc_type,
            }
        })

    return chunks


def chunk_documents(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Chunk a list of documents. Returns flat list of all chunks."""
    all_chunks = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  Chunked '{doc['source']}' → {len(chunks)} chunks")
    print(f"[Chunker] Total chunks: {len(all_chunks)}")
    return all_chunks
