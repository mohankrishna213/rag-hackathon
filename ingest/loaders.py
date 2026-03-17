"""
ingest/loaders.py

Handles ALL document types you might receive tomorrow:
  - PDF, DOCX, TXT, MD        → text documents
  - PY, JS, TS, JAVA, CS, CPP → source code files
  - JSON, YAML, TOML          → structured config / data
  - CSV, XLSX                 → tabular data
  - HTML                      → web content

Returns a list of dicts: {content, source, doc_type, metadata}
"""
import os
import json
import csv
import chardet
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any

# ── Document type mappings ───────────────────────────────────────────────────

CODE_EXTENSIONS = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".java": "java", ".cs": "csharp", ".cpp": "cpp", ".c": "c",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php",
    ".sh": "bash", ".ps1": "powershell", ".sql": "sql",
    ".kt": "kotlin", ".swift": "swift", ".r": "r",
}

TEXT_EXTENSIONS  = {".txt", ".md", ".rst", ".log"}
PDF_EXTENSIONS   = {".pdf"}
DOCX_EXTENSIONS  = {".docx", ".doc"}
JSON_EXTENSIONS  = {".json", ".jsonl", ".jsonld"}
YAML_EXTENSIONS  = {".yaml", ".yml", ".toml"}
TABLE_EXTENSIONS = {".csv", ".xlsx", ".xls"}
HTML_EXTENSIONS  = {".html", ".htm"}


def detect_doc_type(filepath: str) -> str:
    ext = Path(filepath).suffix.lower()
    if ext in CODE_EXTENSIONS:   return "code"
    if ext in PDF_EXTENSIONS:    return "pdf"
    if ext in DOCX_EXTENSIONS:   return "document"
    if ext in JSON_EXTENSIONS:   return "structured"
    if ext in YAML_EXTENSIONS:   return "structured"
    if ext in TABLE_EXTENSIONS:  return "tabular"
    if ext in HTML_EXTENSIONS:   return "html"
    return "text"


# ── Individual loaders ───────────────────────────────────────────────────────

def load_pdf(filepath: str) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    except Exception as e:
        print(f"[PDF loader] Failed for {filepath}: {e}")
        return ""


def load_docx(filepath: str) -> str:
    try:
        from docx import Document
        doc = Document(filepath)
        parts = [para.text for para in doc.paragraphs if para.text.strip()]
        # Also extract tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    parts.append(row_text)
        return "\n\n".join(parts)
    except Exception as e:
        print(f"[DOCX loader] Failed for {filepath}: {e}")
        return ""


def load_text(filepath: str) -> str:
    """Load plain text, markdown, rst — auto-detect encoding."""
    with open(filepath, "rb") as f:
        raw = f.read()
    encoding = chardet.detect(raw)["encoding"] or "utf-8"
    return raw.decode(encoding, errors="replace")


def load_code(filepath: str) -> str:
    """Load source code file — wraps in a language-tagged block for context."""
    ext   = Path(filepath).suffix.lower()
    lang  = CODE_EXTENSIONS.get(ext, "text")
    fname = Path(filepath).name
    code  = load_text(filepath)
    # Wrap with file context so the LLM knows what it's reading
    return f"# File: {fname}\n# Language: {lang}\n\n{code}"


def load_json(filepath: str) -> str:
    """Load JSON — pretty print so it's readable in chunks."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return json.dumps(data, indent=2)
    except Exception:
        # Fall back to raw text for JSONL
        return load_text(filepath)


def load_yaml(filepath: str) -> str:
    try:
        import yaml
        with open(filepath, "r") as f:
            data = yaml.safe_load(f)
        return json.dumps(data, indent=2)
    except Exception:
        return load_text(filepath)


def load_csv(filepath: str) -> str:
    """Convert CSV to a human-readable text block."""
    try:
        df = pd.read_csv(filepath)
        rows, cols = df.shape
        header = f"# CSV: {Path(filepath).name} | {rows} rows × {cols} columns\n"
        return header + df.to_string(index=False)
    except Exception as e:
        print(f"[CSV loader] Failed for {filepath}: {e}")
        return load_text(filepath)


def load_excel(filepath: str) -> str:
    """Convert XLSX — handle multiple sheets."""
    try:
        xl   = pd.ExcelFile(filepath)
        parts = []
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            parts.append(f"## Sheet: {sheet}\n{df.to_string(index=False)}")
        return "\n\n".join(parts)
    except Exception as e:
        print(f"[Excel loader] Failed for {filepath}: {e}")
        return ""


def load_html(filepath: str) -> str:
    try:
        from html.parser import HTMLParser
        class TextExtractor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.texts = []
                self._skip = False
            def handle_starttag(self, tag, attrs):
                if tag in ("script", "style"):
                    self._skip = True
            def handle_endtag(self, tag):
                if tag in ("script", "style"):
                    self._skip = False
            def handle_data(self, data):
                if not self._skip and data.strip():
                    self.texts.append(data.strip())
        parser = TextExtractor()
        parser.feed(load_text(filepath))
        return "\n".join(parser.texts)
    except Exception as e:
        print(f"[HTML loader] Failed for {filepath}: {e}")
        return load_text(filepath)


# ── Main entry point ─────────────────────────────────────────────────────────

def load_document(filepath: str) -> Dict[str, Any]:
    """
    Load a single file. Returns:
    {
        content   : str,
        source    : str   (filename),
        filepath  : str   (full path),
        doc_type  : str   (pdf | code | document | structured | tabular | text | html),
        language  : str   (e.g. "python" for code files, "" otherwise),
        extension : str
    }
    """
    ext      = Path(filepath).suffix.lower()
    doc_type = detect_doc_type(filepath)
    language = CODE_EXTENSIONS.get(ext, "")

    loaders = {
        "pdf":        load_pdf,
        "document":   load_docx,
        "code":       load_code,
        "tabular":    load_csv if ext == ".csv" else load_excel,
        "structured": load_json if ext in JSON_EXTENSIONS else load_yaml,
        "html":       load_html,
        "text":       load_text,
    }

    loader_fn = loaders.get(doc_type, load_text)
    content   = loader_fn(filepath)

    return {
        "content":   content,
        "source":    Path(filepath).name,
        "filepath":  filepath,
        "doc_type":  doc_type,
        "language":  language,
        "extension": ext,
    }


def load_directory(directory: str, recursive: bool = True) -> List[Dict[str, Any]]:
    """
    Load ALL supported files from a directory.
    Recursively traverses sub-folders if recursive=True.
    """
    supported_exts = (
        set(CODE_EXTENSIONS.keys()) | TEXT_EXTENSIONS | PDF_EXTENSIONS
        | DOCX_EXTENSIONS | JSON_EXTENSIONS | YAML_EXTENSIONS
        | TABLE_EXTENSIONS | HTML_EXTENSIONS
    )

    docs = []
    pattern = "**/*" if recursive else "*"

    for path in sorted(Path(directory).glob(pattern)):
        if path.is_file() and path.suffix.lower() in supported_exts:
            # Skip hidden files and common junk
            if any(part.startswith(".") for part in path.parts):
                continue
            if path.name in {"__init__.py", "package-lock.json"}:
                continue

            print(f"  Loading: {path.name} ({detect_doc_type(str(path))})")
            doc = load_document(str(path))
            if doc["content"].strip():
                docs.append(doc)

    print(f"[Loader] Total documents loaded: {len(docs)}")
    return docs
