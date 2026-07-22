"""Reranking abstraction.

Reranking is optional and pluggable. The default :class:`NoOpReranker` simply truncates
the similarity-ordered candidates. When enabled, :class:`CrossEncoderReranker` rescores
(query, chunk) pairs with a local cross-encoder for higher precision. If the model can't
be loaded, the factory degrades gracefully to the no-op reranker rather than failing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from config.settings import Settings
from core.logging import get_logger
from models.retrieval import SearchResult

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

log = get_logger("retrieval.reranker")


class Reranker(ABC):
    """Reorders candidate chunks for a query and returns the best ``top_k``."""

    name: str
    #: Whether this reranker actually rescores (vs. pass-through). Surfaced in metrics.
    reranks: bool = True

    @abstractmethod
    def rerank(
        self, query: str, results: list[SearchResult], *, top_k: int
    ) -> list[SearchResult]: ...


class NoOpReranker(Reranker):
    """Identity reranker: keeps similarity order, truncates to ``top_k``."""

    name = "none"
    reranks = False

    def rerank(self, query: str, results: list[SearchResult], *, top_k: int) -> list[SearchResult]:
        return results[:top_k]


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranker (e.g. ``BAAI/bge-reranker-base``), loaded lazily."""

    name = "cross-encoder"

    def __init__(self, model_name: str, *, device: str = "cpu") -> None:
        self._model_name = model_name
        self._device = device
        self._model: CrossEncoder | None = None

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("reranker.loading", model=self._model_name)
            self._model = CrossEncoder(self._model_name, device=self._device)
        return self._model

    def rerank(self, query: str, results: list[SearchResult], *, top_k: int) -> list[SearchResult]:
        if not results:
            return []
        model = self._get_model()
        scores: Any = model.predict([(query, r.text) for r in results])
        rescored = [
            r.model_copy(update={"rerank_score": float(score)})
            for r, score in zip(results, scores, strict=True)
        ]
        rescored.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
        return rescored[:top_k]


def create_reranker(settings: Settings) -> Reranker:
    """Build a reranker from settings, degrading to no-op on failure."""
    if not settings.reranker__enabled:
        return NoOpReranker()
    try:
        reranker = CrossEncoderReranker(
            settings.reranker__model_name, device=settings.embedding__device
        )
        log.info("reranker.enabled", model=settings.reranker__model_name)
        return reranker
    except Exception as exc:
        log.warning("reranker.fallback_noop", error=str(exc))
        return NoOpReranker()
