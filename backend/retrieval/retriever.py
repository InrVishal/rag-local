"""Retriever: composes embedding + vector search + reranking into one operation.

Pipeline: embed the query → fetch ``fetch_k`` candidates from the vector store (optionally
metadata-filtered) → drop candidates below ``min_score`` → rerank → return ``top_k``.

Defined as an abstract :class:`Retriever` with a concrete :class:`VectorRetriever` so a
future ``HybridRetriever`` (dense + keyword/BM25) can be introduced without changing the
chat service — satisfying the "hybrid search abstraction (future-ready)" requirement.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod

from core.logging import get_logger
from embeddings.base import EmbeddingModel
from models.retrieval import RetrievalResult, SearchResult
from retrieval.keyword_index import KeywordIndex
from retrieval.reranker import NoOpReranker, Reranker
from vectorstore.base import MetadataFilter, VectorStore

log = get_logger("retrieval.retriever")


class Retriever(ABC):
    @abstractmethod
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        fetch_k: int | None = None,
        where: MetadataFilter | None = None,
    ) -> RetrievalResult: ...


class VectorRetriever(Retriever):
    def __init__(
        self,
        embedder: EmbeddingModel,
        store: VectorStore,
        *,
        reranker: Reranker | None = None,
        default_top_k: int = 5,
        default_fetch_k: int = 20,
        min_score: float = 0.0,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker or NoOpReranker()
        self._default_top_k = default_top_k
        self._default_fetch_k = default_fetch_k
        self._min_score = min_score

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        fetch_k: int | None = None,
        where: MetadataFilter | None = None,
    ) -> RetrievalResult:
        k = top_k or self._default_top_k
        # Fetch a wider candidate pool than we return, so the reranker has material to
        # work with; never fetch fewer than we intend to return.
        pool = max(fetch_k or self._default_fetch_k, k)

        start = time.perf_counter()
        query_vector = self._embedder.embed_query(query)
        candidates = self._store.query(query_vector, top_k=pool, where=where)
        candidates = [c for c in candidates if c.score >= self._min_score]
        results = self._reranker.rerank(query, candidates, top_k=k)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        reranked = self._reranker.reranks
        log.info(
            "retrieval.completed",
            candidates=len(candidates),
            returned=len(results),
            reranked=reranked,
            latency_ms=latency_ms,
        )
        return RetrievalResult(
            query=query, results=results, latency_ms=latency_ms, reranked=reranked
        )


def _reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]], *, rrf_k: int
) -> list[SearchResult]:
    """Fuse several ranked candidate lists into one via Reciprocal Rank Fusion.

    Each list contributes ``1 / (rrf_k + rank)`` per item (rank is 0-based). Scores for the
    same chunk id sum across lists, so a chunk ranked highly by *both* dense and keyword
    search rises to the top. Score-agnostic by design — it fuses ranks, not raw scores,
    which are on incomparable scales (cosine similarity vs. BM25).
    """
    scores: dict[str, float] = {}
    keep: dict[str, SearchResult] = {}
    for ranked in ranked_lists:
        for rank, result in enumerate(ranked):
            scores[result.id] = scores.get(result.id, 0.0) + 1.0 / (rrf_k + rank + 1)
            keep.setdefault(result.id, result)
    ordered_ids = sorted(scores, key=lambda rid: scores[rid], reverse=True)
    return [keep[rid] for rid in ordered_ids]


class HybridRetriever(Retriever):
    """Dense (embedding) + sparse (BM25) retrieval fused with Reciprocal Rank Fusion.

    Pipeline: embed query → dense candidate pool from the vector store; tokenized query →
    sparse candidate pool from an in-memory BM25 index over the whole corpus; fuse the two
    rankings via RRF; rerank the fused pool; return ``top_k``.

    The BM25 index is built lazily and rebuilt whenever the store changes, so newly
    ingested (or deleted) documents are reflected without any wiring into ingestion. If the
    store cannot enumerate its contents, the retriever degrades to dense-only.
    """

    def __init__(
        self,
        embedder: EmbeddingModel,
        store: VectorStore,
        *,
        reranker: Reranker | None = None,
        default_top_k: int = 5,
        default_fetch_k: int = 20,
        min_score: float = 0.0,
        rrf_k: int = 60,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker or NoOpReranker()
        self._default_top_k = default_top_k
        self._default_fetch_k = default_fetch_k
        self._min_score = min_score
        self._rrf_k = rrf_k
        self._keyword: KeywordIndex | None = None
        self._indexed_state: tuple[int, int] | None = None
        self._index_lock = threading.Lock()

    def _keyword_index(self) -> KeywordIndex | None:
        """Return the BM25 index, (re)building it if the store changed."""
        try:
            current = (self._store.count(), getattr(self._store, "version", 0))
        except Exception as exc:  # counting failed → skip sparse side this call
            log.warning("hybrid.count_failed", error=str(exc))
            return self._keyword
        if self._keyword is not None and self._indexed_state == current:
            return self._keyword
        with self._index_lock:
            if self._keyword is not None and self._indexed_state == current:
                return self._keyword
            try:
                records = self._store.all_records()
            except NotImplementedError:
                log.info("hybrid.sparse_unsupported")
                self._indexed_state = current
                self._keyword = None
                return None
            except Exception as exc:
                log.warning("hybrid.index_build_failed", error=str(exc))
                return self._keyword
            self._keyword = KeywordIndex(records)
            self._indexed_state = current
            return self._keyword

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        fetch_k: int | None = None,
        where: MetadataFilter | None = None,
    ) -> RetrievalResult:
        k = top_k or self._default_top_k
        pool = max(fetch_k or self._default_fetch_k, k)

        start = time.perf_counter()
        query_vector = self._embedder.embed_query(query)
        dense = self._store.query(query_vector, top_k=pool, where=where)
        dense = [c for c in dense if c.score >= self._min_score]

        keyword = self._keyword_index()
        sparse = keyword.search(query, top_k=pool, where=where) if keyword else []

        fused = _reciprocal_rank_fusion([dense, sparse], rrf_k=self._rrf_k) if sparse else dense
        # Cap the fused pool before reranking so the cross-encoder cost stays bounded.
        candidates = fused[:pool]
        results = self._reranker.rerank(query, candidates, top_k=k)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        reranked = self._reranker.reranks
        log.info(
            "retrieval.completed",
            mode="hybrid",
            dense=len(dense),
            sparse=len(sparse),
            fused=len(candidates),
            returned=len(results),
            reranked=reranked,
            latency_ms=latency_ms,
        )
        return RetrievalResult(
            query=query, results=results, latency_ms=latency_ms, reranked=reranked
        )
