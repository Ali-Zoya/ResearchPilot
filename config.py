"""
ResearchPilot Configuration Module.
Centralizes all settings, environment variables, defaults, and directory structures.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings and constants."""

    # Application Branding
    APP_NAME: str = "ResearchPilot"
    TAGLINE: str = "Your Intelligent Research Companion"
    VERSION: str = "1.0.0"

    # API Keys & LLM Settings
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    DEFAULT_MODEL: str = os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash")
    AVAILABLE_MODELS: tuple = (
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-2.5-flash",
        "gemini-1.5-flash",
    )

    # Embedding Settings
    DEFAULT_EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    EMBEDDING_DIMENSION: int = 384  # Dimension for all-MiniLM-L6-v2

    # Storage Paths
    PERSIST_DIRECTORY: Path = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    DOCUMENTS_DIRECTORY: Path = BASE_DIR / os.getenv("DOCUMENTS_STORAGE_DIR", "data/documents")
    EVALUATION_DIR: Path = BASE_DIR / "evaluation"

    # Default RAG Parameters
    DEFAULT_CHUNK_SIZE: int = int(os.getenv("DEFAULT_CHUNK_SIZE", "500"))
    DEFAULT_CHUNK_OVERLAP: int = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "100"))
    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "4"))
    DEFAULT_SIMILARITY_THRESHOLD: float = float(os.getenv("DEFAULT_SIMILARITY_THRESHOLD", "0.35"))
    MAX_RESPONSE_TOKENS: int = 1024

    # Upload Constraints
    MAX_UPLOAD_SIZE_MB: int = 25
    ALLOWED_EXTENSIONS: tuple = (".pdf",)

    # Chroma Collection Name
    CHROMA_COLLECTION_NAME: str = "researchpilot_documents"


# Global singleton instance
config = AppConfig()

# Ensure required local directories exist
config.PERSIST_DIRECTORY.mkdir(parents=True, exist_ok=True)
config.DOCUMENTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
