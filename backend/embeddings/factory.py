"""Embedding model factory.

Centralizes construction so the rest of the system depends only on the
:class:`EmbeddingModel` port. Swapping the embedding backend is a one-line change here
plus a new adapter — no service code changes.
"""

from __future__ import annotations

from config.settings import Settings
from core.logging import get_logger
from embeddings.base import EmbeddingModel
from embeddings.sentence_transformer import SentenceTransformersEmbedder

log = get_logger("embeddings.factory")


def create_embedding_model(settings: Settings) -> EmbeddingModel:
    """Build the configured embedding model."""
    model = SentenceTransformersEmbedder(
        model_name=settings.embedding__model_name,
        device=settings.embedding__device,
        batch_size=settings.embedding__batch_size,
        normalize=settings.embedding__normalize,
        query_prefix=settings.embedding__query_prefix,
        cache_dir=settings.model_cache_dir,
    )
    log.info(
        "embedding.factory",
        model=settings.embedding__model_name,
        device=settings.embedding__device,
        batch_size=settings.embedding__batch_size,
    )
    return model
