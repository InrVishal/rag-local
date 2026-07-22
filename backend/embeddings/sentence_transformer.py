"""SentenceTransformers embedding adapter (fully local).

The model is loaded lazily on first use so importing this module is cheap and app
startup stays fast; call :meth:`warmup` at startup to pre-load and download weights. All
inference is CPU/GPU-local — no network calls after the model is cached.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.exceptions import EmbeddingError
from core.logging import get_logger
from embeddings.base import EmbeddingModel, Vector

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

log = get_logger("embeddings.sentence_transformer")


class SentenceTransformersEmbedder(EmbeddingModel):
    """Embeddings via the ``sentence-transformers`` library."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        normalize: bool = True,
        query_prefix: str = "",
        cache_dir: Path | str | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self.batch_size = batch_size
        self._normalize = normalize
        self._query_prefix = query_prefix
        self._cache_dir = str(cache_dir) if cache_dir else None
        self._model: SentenceTransformer | None = None
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = int(self._get_model().get_sentence_embedding_dimension())
        return self._dimension

    def warmup(self) -> None:
        """Eagerly load the model (triggers weight download on first run)."""
        self._get_model()
        _ = self.dimension
        log.info("embedder.ready", model=self._model_name, dim=self._dimension, device=self._device)

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                log.info("embedder.loading", model=self._model_name, device=self._device)
                self._model = SentenceTransformer(
                    self._model_name,
                    device=self._device,
                    cache_folder=self._cache_dir,
                )
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self._model_name}'.",
                    details={"reason": str(exc)},
                ) from exc
        return self._model

    def _encode(self, texts: list[str], *, is_query: bool) -> list[Vector]:
        model = self._get_model()
        inputs = (
            [f"{self._query_prefix}{t}" for t in texts]
            if is_query and self._query_prefix
            else texts
        )
        try:
            result: Any = model.encode(
                inputs,
                batch_size=max(1, len(inputs)),
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return result.tolist()
        except Exception as exc:
            raise EmbeddingError(
                "Embedding inference failed.",
                details={"model": self._model_name, "reason": str(exc)},
            ) from exc
