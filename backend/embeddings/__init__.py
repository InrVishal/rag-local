"""Embedding abstraction: a pluggable model port + a SentenceTransformers adapter."""

from embeddings.base import EmbeddingModel, ProgressCallback
from embeddings.factory import create_embedding_model

__all__ = ["EmbeddingModel", "ProgressCallback", "create_embedding_model"]
