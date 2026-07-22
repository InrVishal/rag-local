"""Embedding model port.

The batching + progress-reporting loop lives here (in the base class) so it is shared by
every adapter and can be unit-tested without loading a real model. Concrete adapters only
implement :meth:`_encode` (embed one batch) plus the ``model_name``/``dimension``
properties. Documents and queries are embedded through distinct entrypoints because some
models (e.g. BGE) prepend an instruction prefix to queries only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from core.exceptions import EmbeddingError
from core.logging import get_logger

log = get_logger("embeddings")

Vector = list[float]
# Called after each batch with (completed_count, total_count).
ProgressCallback = Callable[[int, int], None]


class EmbeddingModel(ABC):
    """Abstract local embedding model."""

    #: Preferred batch size for document embedding (adapters set this).
    batch_size: int = 32

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying model (persisted alongside vectors)."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the produced vectors."""

    @abstractmethod
    def _encode(self, texts: list[str], *, is_query: bool) -> list[Vector]:
        """Embed a single batch of texts. Adapters implement this. Must raise
        :class:`EmbeddingError` on failure."""

    def embed_query(self, text: str) -> Vector:
        """Embed a single search query."""
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self._encode([text], is_query=True)[0]

    def embed_documents(
        self,
        texts: list[str],
        *,
        on_progress: ProgressCallback | None = None,
        batch_size: int | None = None,
    ) -> list[Vector]:
        """Embed many document chunks in batches, reporting progress after each batch.

        Order is preserved: ``result[i]`` is the embedding of ``texts[i]``.
        """
        if not texts:
            return []
        size = batch_size or self.batch_size
        total = len(texts)
        vectors: list[Vector] = []
        for start in range(0, total, size):
            batch = texts[start : start + size]
            vectors.extend(self._encode(batch, is_query=False))
            if on_progress is not None:
                on_progress(min(start + size, total), total)
        if len(vectors) != total:  # invariant guard
            raise EmbeddingError(
                "Embedding count does not match input count.",
                details={"expected": total, "got": len(vectors)},
            )
        return vectors

    def health(self) -> tuple[bool, str]:
        """Readiness probe: attempt a trivial embedding."""
        try:
            self.embed_query("healthcheck")
            return True, f"{self.model_name} (dim={self.dimension})"
        except Exception as exc:
            return False, str(exc)
