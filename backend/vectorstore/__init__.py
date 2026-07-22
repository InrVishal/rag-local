"""Vector store abstraction: a provider-agnostic port + a ChromaDB adapter.

The port (:class:`VectorStore`) is the only type service code depends on, so adding a
FAISS or Qdrant adapter later requires no changes outside this package.
"""

from vectorstore.base import VectorStore
from vectorstore.factory import create_vector_store

__all__ = ["VectorStore", "create_vector_store"]
