"""
scripts/setup_check.py

Run this FIRST on hackathon day after filling in .env to verify everything works.

    python scripts/setup_check.py

Checks:
  1. .env loaded correctly (all required fields present)
  2. Azure OpenAI reachable (test embedding)
  3. Azure AI Search reachable (list indexes)
  4. LangSmith configured (env var set)
  5. RAGAS import works
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def check(name, fn):
    try:
        result = fn()
        print(f"  ✅  {name}: {result}")
        return True
    except Exception as e:
        print(f"  ❌  {name}: {e}")
        return False

print("\n" + "="*55)
print("  RAG HACKATHON — SETUP CHECK")
print("="*55)

passed = 0
total  = 0

# 1. Settings
total += 1
try:
    from config.settings import settings
    settings.validate()
    print(f"  ✅  Config loaded: endpoint={settings.AZURE_OPENAI_ENDPOINT[:40]}...")
    passed += 1
except Exception as e:
    print(f"  ❌  Config: {e}")

# 2. Azure OpenAI embedding
total += 1
def test_embed():
    from ingest.embedder import embed_text
    vec = embed_text("test")
    assert len(vec) == 1536
    return f"1536-dim vector OK"
passed += check("Azure OpenAI (embedding)", test_embed)

# 3. Azure OpenAI chat
total += 1
def test_chat():
    from langchain_openai import AzureChatOpenAI
    from langchain_core.messages import HumanMessage
    from config.settings import settings
    llm = AzureChatOpenAI(
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_key=settings.AZURE_OPENAI_API_KEY,
        api_version=settings.AZURE_OPENAI_API_VERSION,
        azure_deployment=settings.AZURE_OPENAI_DEPLOYMENT,
        max_tokens=10,
    )
    resp = llm.invoke([HumanMessage(content="Say OK")])
    return f"GPT-4o response: '{resp.content[:20]}'"
passed += check("Azure OpenAI (chat)", test_chat)

# 4. Azure AI Search
total += 1
def test_search():
    from azure.search.documents.indexes import SearchIndexClient
    from azure.core.credentials import AzureKeyCredential
    from config.settings import settings
    client = SearchIndexClient(
        endpoint=settings.AZURE_SEARCH_ENDPOINT,
        credential=AzureKeyCredential(settings.AZURE_SEARCH_KEY),
    )
    indexes = list(client.list_index_names())
    return f"Connected. Indexes: {indexes or '(none yet)'}"
passed += check("Azure AI Search", test_search)

# 5. LangSmith
total += 1
def test_langsmith():
    from config.settings import settings
    if not settings.LANGCHAIN_API_KEY or "YOUR" in settings.LANGCHAIN_API_KEY:
        raise ValueError("LANGCHAIN_API_KEY not set — get free key at smith.langchain.com")
    return f"Project: {settings.LANGCHAIN_PROJECT}"
passed += check("LangSmith config", test_langsmith)

# 6. RAGAS import
total += 1
def test_ragas():
    from ragas.metrics import faithfulness, answer_relevancy, context_precision
    return "ragas metrics imported OK"
passed += check("RAGAS import", test_ragas)

# 7. LangGraph
total += 1
def test_langgraph():
    from graph.workflow import get_workflow
    g = get_workflow()
    return f"Graph compiled: {type(g).__name__}"
passed += check("LangGraph workflow", test_langgraph)

print("="*55)
print(f"  Result: {passed}/{total} checks passed")
if passed == total:
    print("  🎉 All systems go! You are ready to ingest data.")
    print("  Next step: python -m ingest.pipeline --data-dir ./data/resources")
else:
    print("  ⚠️  Fix the failing checks above before proceeding.")
print("="*55 + "\n")
