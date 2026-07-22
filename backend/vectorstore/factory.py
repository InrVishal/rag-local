"""Vector store factory. Selects the adapter from configuration."""

from __future__ import annotations

from config.settings import Settings, VectorStoreProvider
from core.exceptions import ConfigurationError
from core.logging import get_logger
from vectorstore.base import VectorStore
from vectorstore.chroma_store import ChromaVectorStore

log = get_logger("vectorstore.factory")


def create_vector_store(settings: Settings) -> VectorStore:
    """Build the configured vector store adapter."""
    provider = settings.vectorstore__provider
    if provider is VectorStoreProvider.chroma:
        return ChromaVectorStore(
            persist_dir=settings.chroma_dir,
            collection_name=settings.vectorstore__collection,
        )
    # FAISS/Qdrant adapters plug in here without touching service code.
    raise ConfigurationError(
        f"Vector store provider '{provider.value}' is not yet implemented. "
        "Set VECTORSTORE__PROVIDER=chroma.",
        details={"provider": provider.value},
    )
