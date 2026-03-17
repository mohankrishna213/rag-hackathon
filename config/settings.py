"""
config/settings.py
Central configuration — loads from .env file.
Import `settings` anywhere in the project.
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # ── Azure OpenAI / AI Foundry ────────────────────────────────
    AZURE_OPENAI_ENDPOINT: str       = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    AZURE_OPENAI_API_KEY: str        = os.getenv("AZURE_OPENAI_API_KEY", "")
    AZURE_OPENAI_API_VERSION: str    = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    AZURE_OPENAI_DEPLOYMENT: str     = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    AZURE_EMBEDDING_DEPLOYMENT: str  = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002")

    # ── Azure AI Search ──────────────────────────────────────────
    AZURE_SEARCH_ENDPOINT: str       = os.getenv("AZURE_SEARCH_ENDPOINT", "")
    AZURE_SEARCH_KEY: str            = os.getenv("AZURE_SEARCH_KEY", "")
    AZURE_SEARCH_INDEX_NAME: str     = os.getenv("AZURE_SEARCH_INDEX_NAME", "rag-hackathon-index")

    # ── LangSmith ────────────────────────────────────────────────
    LANGCHAIN_TRACING_V2: str        = os.getenv("LANGCHAIN_TRACING_V2", "true")
    LANGCHAIN_API_KEY: str           = os.getenv("LANGCHAIN_API_KEY", "")
    LANGCHAIN_PROJECT: str           = os.getenv("LANGCHAIN_PROJECT", "hackathon-rag-2025")

    # ── App Insights ─────────────────────────────────────────────
    APPINSIGHTS_CONNECTION_STRING: str = os.getenv("APPINSIGHTS_CONNECTION_STRING", "")

    # ── Chunking ─────────────────────────────────────────────────
    CHUNK_SIZE: int                  = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int               = int(os.getenv("CHUNK_OVERLAP", "64"))

    # ── Retrieval ────────────────────────────────────────────────
    MAX_RETRIEVED_CHUNKS: int        = int(os.getenv("MAX_RETRIEVED_CHUNKS", "5"))
    CONFIDENCE_THRESHOLD: float      = float(os.getenv("CONFIDENCE_THRESHOLD", "0.4"))

    # ── Misc ─────────────────────────────────────────────────────
    APP_ENV: str                     = os.getenv("APP_ENV", "development")
    LOG_LEVEL: str                   = os.getenv("LOG_LEVEL", "INFO")

    def validate(self):
        """Call this at startup to catch missing config early."""
        required = [
            ("AZURE_OPENAI_ENDPOINT", self.AZURE_OPENAI_ENDPOINT),
            ("AZURE_OPENAI_API_KEY",  self.AZURE_OPENAI_API_KEY),
            ("AZURE_SEARCH_ENDPOINT", self.AZURE_SEARCH_ENDPOINT),
            ("AZURE_SEARCH_KEY",      self.AZURE_SEARCH_KEY),
        ]
        missing = [name for name, val in required if not val]
        if missing:
            raise EnvironmentError(
                f"Missing required environment variables: {', '.join(missing)}\n"
                "Copy .env.template to .env and fill in the values."
            )
        return True

settings = Settings()
