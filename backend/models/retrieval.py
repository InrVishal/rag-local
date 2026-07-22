"""Models shared by the vector store and retrieval layers."""

from __future__ import annotations

from pydantic import BaseModel, Field

from models.chunks import ChunkMetadata


class SearchResult(BaseModel):
    """A single retrieved chunk with its similarity score.

    ``score`` is normalized so that **higher is more similar**, regardless of the
    underlying distance metric, giving the rest of the system a consistent contract.
    """

    id: str
    text: str
    score: float = Field(description="Similarity in [0, 1]; higher is more relevant")
    metadata: ChunkMetadata

    # Populated by the reranker (Module 5) when reranking is enabled.
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    """Outcome of a retrieval call, including latency for metrics/logging."""

    query: str
    results: list[SearchResult] = Field(default_factory=list)
    latency_ms: float = 0.0
    reranked: bool = False
