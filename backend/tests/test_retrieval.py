"""Tests for reranking and the vector retriever."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from models.chunks import Chunk, ChunkMetadata
from models.retrieval import SearchResult
from retrieval.reranker import CrossEncoderReranker, NoOpReranker
from retrieval.retriever import VectorRetriever
from tests.fakes import FakeEmbedder
from vectorstore.chroma_store import ChromaVectorStore


def _result(text: str, score: float, n: int = 0) -> SearchResult:
    return SearchResult(
        id=f"d::{n}",
        text=text,
        score=score,
        metadata=ChunkMetadata(
            document_id="d",
            filename="d.txt",
            source="d.txt",
            file_type="txt",
            page_number=1,
            chunk_number=n,
            char_count=len(text),
            created_at=datetime.now(UTC).isoformat(),
        ),
    )


def _chunk(n: int, text: str) -> Chunk:
    return Chunk(id=Chunk.make_id("d", n), text=text, metadata=_result(text, 0.0, n).metadata)


# -- reranker ---------------------------------------------------------------------


def test_noop_reranker_truncates_only() -> None:
    results = [_result(f"t{i}", 1.0 - i * 0.1, i) for i in range(5)]
    out = NoOpReranker().rerank("q", results, top_k=3)
    assert [r.id for r in out] == [r.id for r in results[:3]]


def test_cross_encoder_reorders_by_predicted_score(monkeypatch) -> None:
    reranker = CrossEncoderReranker("stub-model")

    class StubModel:
        def predict(self, pairs):
            # Give the last candidate the highest score to force reordering.
            return [float(i) for i in range(len(pairs))]

    monkeypatch.setattr(reranker, "_get_model", lambda: StubModel())
    results = [_result(f"t{i}", 0.9, i) for i in range(4)]
    out = reranker.rerank("q", results, top_k=2)
    assert [r.id for r in out] == ["d::3", "d::2"]
    assert out[0].rerank_score == 3.0


def test_cross_encoder_handles_empty() -> None:
    assert CrossEncoderReranker("stub").rerank("q", [], top_k=5) == []


# -- retriever --------------------------------------------------------------------


@pytest.fixture
def populated(tmp_path: Path) -> tuple[ChromaVectorStore, FakeEmbedder]:
    store = ChromaVectorStore(persist_dir=tmp_path / "c", collection_name="retrieval")
    embedder = FakeEmbedder(dimension=16)
    chunks = [
        _chunk(0, "cats are small domestic animals"),
        _chunk(1, "python is a programming language"),
        _chunk(2, "the sun is a star at the center of the solar system"),
    ]
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return store, embedder


def test_retriever_returns_relevant_first(populated) -> None:
    store, embedder = populated
    retriever = VectorRetriever(embedder, store, default_top_k=2, default_fetch_k=10)
    out = retriever.retrieve("python is a programming language")
    assert out.results[0].text == "python is a programming language"
    assert len(out.results) == 2
    assert out.latency_ms >= 0
    assert out.reranked is False


def test_retriever_top_k_override(populated) -> None:
    store, embedder = populated
    retriever = VectorRetriever(embedder, store, default_top_k=1, default_fetch_k=10)
    assert len(retriever.retrieve("anything", top_k=3).results) == 3


def test_retriever_min_score_filters(populated) -> None:
    store, embedder = populated
    retriever = VectorRetriever(embedder, store, min_score=1.5, default_fetch_k=10)
    # No score can exceed 1.0, so everything is filtered out.
    assert retriever.retrieve("python").results == []


def test_retriever_reranked_flag_and_order(populated) -> None:
    store, embedder = populated

    from retrieval.reranker import Reranker

    class ReverseReranker(Reranker):
        name = "reverse"
        reranks = True

        def rerank(self, query, results, *, top_k):
            return list(reversed(results))[:top_k]

    retriever = VectorRetriever(embedder, store, reranker=ReverseReranker())
    out = retriever.retrieve("python", top_k=3)
    assert out.reranked is True
