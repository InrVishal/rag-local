"""Static/bootstrap configuration loaded from environment variables and ``.env``.

This module holds *infrastructure* configuration and model **defaults** only. User-
tunable runtime settings (top-k, temperature, chunk size, selected model) are managed
separately by the settings service (Module 7) and override the defaults declared here.

All settings are grouped into cohesive nested models so that they can be injected and
tested in isolation. Access the singleton via :func:`get_settings`.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Repository/backend root — used to resolve default relative paths deterministically.
BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


class Environment(StrEnum):
    """Deployment environment; controls logging format and error verbosity."""

    development = "development"
    production = "production"
    test = "test"


class LogLevel(StrEnum):
    debug = "DEBUG"
    info = "INFO"
    warning = "WARNING"
    error = "ERROR"


class VectorStoreProvider(StrEnum):
    """Selects the vector store adapter. Only ``chroma`` is implemented today; the
    others are reserved so the abstraction can grow without breaking config."""

    chroma = "chroma"
    faiss = "faiss"
    qdrant = "qdrant"


class OCREngine(StrEnum):
    """OCR backend. ``auto`` picks the best available engine at runtime."""

    auto = "auto"
    tesseract = "tesseract"
    paddleocr = "paddleocr"
    none = "none"


class Settings(BaseSettings):
    """Root settings object. Values are read from environment variables (optionally via
    a ``.env`` file). Nested groups use ``__`` as the delimiter, e.g.
    ``EMBEDDING__MODEL_NAME=BAAI/bge-base-en-v1.5``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
    )

    # -- Application ---------------------------------------------------------------
    environment: Environment = Environment.development
    log_level: LogLevel = LogLevel.info
    api_prefix: str = "/api"
    host: str = "0.0.0.0"
    port: int = 8000
    # NoDecode: skip pydantic-settings' automatic JSON decoding so the validator below
    # can accept either a comma-separated string or a JSON array from the environment.
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000"]
    )

    # -- Filesystem paths ----------------------------------------------------------
    upload_dir: Path = PROJECT_ROOT / "uploads"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    logs_dir: Path = PROJECT_ROOT / "logs"
    model_cache_dir: Path = PROJECT_ROOT / ".model_cache"
    database_url: str = f"sqlite+aiosqlite:///{(PROJECT_ROOT / 'rag_local.db').as_posix()}"

    # -- Upload validation ---------------------------------------------------------
    max_upload_size_mb: int = 50
    allowed_extensions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [".pdf", ".docx", ".txt", ".md", ".markdown"]
    )

    # -- Chunking defaults ---------------------------------------------------------
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # -- Embedding defaults --------------------------------------------------------
    embedding__model_name: str = "BAAI/bge-base-en-v1.5"
    embedding__device: str = "cpu"  # "cpu" | "cuda" | "mps"
    embedding__batch_size: int = 32
    embedding__normalize: bool = True
    # bge models recommend prefixing queries; leave empty for models that don't need it.
    embedding__query_prefix: str = "Represent this sentence for searching relevant passages: "

    # -- Vector store --------------------------------------------------------------
    vectorstore__provider: VectorStoreProvider = VectorStoreProvider.chroma
    vectorstore__collection: str = "documents"

    # -- LLM (Ollama) --------------------------------------------------------------
    ollama__base_url: str = "http://localhost:11434"
    ollama__model: str = "llama3.1"
    ollama__temperature: float = 0.2
    ollama__max_tokens: int = 1024
    ollama__request_timeout_s: float = 120.0
    ollama__keep_alive: str = "5m"

    # -- Retrieval -----------------------------------------------------------------
    retrieval__top_k: int = 5
    retrieval__fetch_k: int = 20  # candidates fetched before reranking
    retrieval__min_score: float = 0.0
    reranker__enabled: bool = False
    reranker__model_name: str = "BAAI/bge-reranker-base"
    # Hybrid search: fuse dense (embedding) + sparse (BM25) candidates via RRF.
    retrieval__hybrid_enabled: bool = True
    retrieval__rrf_k: int = 60  # RRF damping constant; higher flattens rank influence
    # Query decomposition: split compound questions into per-topic sub-questions.
    retrieval__decompose_enabled: bool = True
    retrieval__decompose_min_chars: int = 180  # gate: only decompose longer questions
    retrieval__max_subqueries: int = 10
    # Upper bound on chunks fed to the LLM after merging multi-sub-question retrievals.
    retrieval__max_context_chunks: int = 14

    # -- OCR -----------------------------------------------------------------------
    ocr__engine: OCREngine = OCREngine.auto
    ocr__languages: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["eng"])
    ocr__tesseract_cmd: str | None = None  # explicit path to the tesseract binary
    ocr__dpi: int = 300
    # If a PDF page yields fewer than this many characters of embedded text, treat the
    # page as scanned and route it through OCR.
    ocr__min_chars_per_page: int = 40

    @field_validator("cors_origins", "allowed_extensions", "ocr__languages", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Allow comma-separated strings in env vars in addition to JSON arrays."""
        if isinstance(value, str) and not value.strip().startswith("["):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("allowed_extensions")
    @classmethod
    def _normalize_extensions(cls, value: list[str]) -> list[str]:
        return [ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in value]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.environment is Environment.production

    def ensure_directories(self) -> None:
        """Create all filesystem directories the app depends on. Idempotent."""
        for path in (self.upload_dir, self.chroma_dir, self.logs_dir, self.model_cache_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton.

    Cached so environment parsing happens once. Tests can clear the cache via
    ``get_settings.cache_clear()`` after monkeypatching the environment.
    """
    return Settings()
