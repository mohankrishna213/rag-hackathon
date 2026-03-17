# 🔍 Agentic RAG Intelligence Hub
### Azure AI Foundry · LangGraph · RAGAS Evaluation · LangSmith Telemetry

---

## ⚡ Hackathon Day — Step-by-Step Execution Order

### Step 0: Install dependencies (do tonight)
```bash
pip install -r requirements.txt
```

### Step 1: Configure credentials
```bash
cp .env.template .env
# Edit .env and fill in all YOUR_* values
```

### Step 2: Verify everything is connected
```bash
python scripts/setup_check.py
```
All 7 checks must show ✅ before proceeding.

### Step 3: Put your data in the data folder
```bash
# Copy whatever data resources you receive into:
mkdir -p data/resources
cp /path/to/received/files/* data/resources/
# Supports: PDF, DOCX, TXT, MD, PY, JS, TS, JAVA, JSON, CSV, XLSX, YAML, HTML
```

### Step 4: Run ingestion (load → chunk → embed → index)
```bash
python -m ingest.pipeline --data-dir ./data/resources
```
This creates the Azure AI Search index and uploads all embeddings.
Takes ~2-5 minutes depending on data size.

### Step 5: Auto-generate golden evaluation dataset
```bash
python scripts/update_golden_eval.py --num-questions 15
```
Generates real Q&A pairs from your indexed data.

### Step 6: Quick pipeline test
```bash
python scripts/quick_test.py "What does this system do?"
```
Verify end-to-end before launching the UI.

### Step 7: Launch Streamlit UI
```bash
streamlit run ui/app.py
```
Opens at http://localhost:8501

### Step 8: Run batch evaluation (optional — shows judges benchmark scores)
```bash
python scripts/run_eval.py
```

---

## 🏗 Project Structure

```
rag-hackathon/
├── config/
│   └── settings.py          # All env vars in one place
├── ingest/
│   ├── loaders.py           # Handles ALL file types
│   ├── chunker.py           # Smart chunking per doc type
│   ├── embedder.py          # Azure OpenAI text-embedding-ada-002
│   ├── indexer.py           # Azure AI Search index CRUD
│   └── pipeline.py          # One-command ingestion orchestrator
├── agents/
│   ├── state.py             # LangGraph shared state TypedDict
│   ├── router.py            # Classifies query + picks strategy
│   ├── retriever.py         # Hybrid search on Azure AI Search
│   ├── verifier.py          # Groundedness check + dedup + citations
│   └── synthesizer.py       # GPT-4o final answer + confidence
├── graph/
│   └── workflow.py          # LangGraph StateGraph assembly
├── evaluation/
│   └── ragas_eval.py        # RAGAS metrics (faithfulness, relevancy, precision)
├── telemetry/
│   └── tracker.py           # LangSmith (auto) + App Insights (manual)
├── ui/
│   └── app.py               # Streamlit chat + telemetry dashboard
├── scripts/
│   ├── setup_check.py       # Pre-flight connectivity check
│   ├── quick_test.py        # CLI single query test
│   ├── run_eval.py          # Batch RAGAS evaluation
│   └── update_golden_eval.py# Auto-generate golden Q&A dataset
├── data/
│   ├── resources/           # PUT YOUR DATA HERE
│   └── golden_eval/
│       └── golden_dataset.json
├── requirements.txt
├── .env.template
└── README.md
```

---

## 🔄 Data Resource Adaptation Guide

The system detects document types automatically. Here's what each agent does per type:

### If you receive CODE files (py/js/java/ts)
- **Loader**: wraps each file with language context header
- **Chunker**: splits at function/class boundaries (not mid-function)
- **Router**: detects code questions → sets `doc_type eq 'code'` filter
- **Retriever**: hybrid search finds semantically similar functions
- **Synthesizer**: uses code-specific prompt — quotes snippets, explains behaviour
- **Demo query**: "How does the authentication module handle token expiry?"

### If you receive POLICY/HR documents (PDF/DOCX)
- **Loader**: extracts text + tables from PDFs and Word docs
- **Chunker**: paragraph-aware splitting — keeps policy clauses intact
- **Router**: detects policy questions → no filter (search all text docs)
- **Retriever**: hybrid — both keyword ("GDPR", "30 days") and semantic
- **Demo query**: "What is the data retention period for EU customer records?"

### If you receive TABULAR data (CSV/XLSX)
- **Loader**: converts to readable text preserving column headers
- **Chunker**: row-batching — header repeated in every chunk
- **Router**: detects data questions → `doc_type eq 'tabular'` filter
- **Synthesizer**: uses data analyst prompt — cites exact values, never estimates
- **Demo query**: "What is the average value in column X?"

### If you receive STRUCTURED data (JSON/YAML)
- **Loader**: pretty-prints JSON, groups by top-level keys
- **Chunker**: splits list items into batches, dict by key
- **Router**: treats as mixed type
- **Demo query**: "What configuration keys are required to deploy this service?"

### If you receive MIXED (everything above)
- The system handles all types simultaneously in one index
- Router picks the right filter per query
- Demo: ask a code question → only code chunks returned; ask policy → only docs

---

## 🎯 Demo Script (3 minutes for judges)

1. **Show the problem**: "Traditional chatbots hallucinate. They make up policies."
2. **Show the architecture**: Point at LangSmith trace waterfall after first query
3. **Run live query**: Ask something that spans multiple sources
4. **Show confidence scoring**: Ask an unanswerable question → watch Low confidence + honest response
5. **Show RAGAS scores**: Point at the eval metrics panel — "these update per query, live"
6. **Open LangSmith**: Show the full agent trace graph

---

## 🚨 Troubleshooting

| Issue | Fix |
|---|---|
| `Missing required environment variables` | Check your .env — copy from .env.template |
| `ResourceNotFoundError` on search | Run ingestion first; index may not exist |
| `AuthenticationError` | Verify AZURE_OPENAI_API_KEY in .env |
| RAGAS scores all 0.5 | RAGAS fallback triggered — check LLM connectivity |
| Streamlit port in use | `streamlit run ui/app.py --server.port 8502` |
| Chunker produces 0 chunks | Check file encoding; try `--chunk-size 256` |
