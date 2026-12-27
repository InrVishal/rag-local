"""Vector store port.

Defines the minimal, provider-agnostic operations the ingestion and retrieval layers
need. Scores returned by :meth:`query` are normalized so that higher means more similar,
irrespective of the adapter's native distance metric.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from embeddings.base import Vector
from models.chunks import Chunk
from models.retrieval import SearchResult

# A metadata filter expression (adapter-interpreted, Chroma-style ``where`` dict).
MetadataFilter = dict[str, object]


class VectorStore(ABC):
    """Abstract vector database."""

    _version: int = 0

    @property
    def version(self) -> int:
        """Changes after every write, so derived indexes can tell when they are stale.

        A count is not enough: deleting a document and adding one of equal size leaves it
        unchanged. Adapters must call :meth:`_touch` whenever they write.
        """
        return self._version

    def _touch(self) -> None:
        self._version += 1

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: list[Vector]) -> None:
        """Upsert chunks and their embeddings. ``chunks[i]`` pairs with ``embeddings[i]``."""

    @abstractmethod
    def query(
        self,
        embedding: Vector,
        *,
        top_k: int,
        where: MetadataFilter | None = None,
    ) -> list[SearchResult]:
        """Return the ``top_k`` most similar chunks, optionally filtered by metadata."""

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to a document. Returns the number removed."""

    def replace_document(
        self, document_id: str, chunks: list[Chunk], embeddings: list[Vector]
    ) -> None:
        """Re-index a document: remove its existing chunks, then add the new ones.

        Default implementation composes ``delete_document`` + ``add``; adapters may
        override for a transactional variant.
        """
        self.delete_document(document_id)
        if chunks:
            self.add(chunks, embeddings)

    def all_records(self) -> list[SearchResult]:
        """Return every stored chunk (id, text, metadata) with ``score=0.0``.

        Used to build auxiliary indexes such as the BM25 keyword index for hybrid search.
        Adapters that cannot enumerate their contents may leave this unimplemented; callers
        must degrade gracefully (dense-only) on :class:`NotImplementedError`.
        """
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        """Total number of stored vectors."""

    @abstractmethod
    def count_by_document(self, document_id: str) -> int:
        """Number of stored vectors for one document."""

    @abstractmethod
    def reset(self) -> None:
        """Drop all vectors (used for a full rebuild)."""

    @abstractmethod
    def health(self) -> tuple[bool, str]:
        """Readiness probe: (ok, detail)."""
