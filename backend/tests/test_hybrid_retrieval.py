"""Tests for the BM25 keyword index, RRF fusion, and the hybrid retriever."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from models.chunks import Chunk, ChunkMetadata
from models.retrieval import SearchResult
from retrieval.keyword_index import KeywordIndex
from retrieval.retriever import HybridRetriever, VectorRetriever, _reciprocal_rank_fusion
from tests.fakes import FakeEmbedder
from vectorstore.chroma_store import ChromaVectorStore


def _meta(doc: str, n: int) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=doc,
        filename=f"{doc}.txt",
        source=f"{doc}.txt",
        file_type="txt",
        page_number=1,
        chunk_number=n,
        char_count=1,
        created_at=datetime.now(UTC).isoformat(),
    )


def _result(doc: str, n: int, text: str, score: float = 0.0) -> SearchResult:
    return SearchResult(id=f"{doc}::{n}", text=text, score=score, metadata=_meta(doc, n))


def _chunk(doc: str, n: int, text: str) -> Chunk:
    return Chunk(id=Chunk.make_id(doc, n), text=text, metadata=_meta(doc, n))


# -- KeywordIndex (BM25) ----------------------------------------------------------


def test_keyword_index_ranks_exact_term_match_first() -> None:
    records = [
        _result("a", 0, "the quick brown fox jumps"),
        _result("a", 1, "a lazy dog sleeps all day"),
        _result("a", 2, "elephants are enormous mammals"),
    ]
    index = KeywordIndex(records)
    out = index.search("lazy dog", top_k=2)
    assert out[0].id == "a::1"


def test_keyword_index_empty_query_or_corpus() -> None:
    assert KeywordIndex([]).search("anything", top_k=3) == []
    index = KeywordIndex([_result("a", 0, "hello world")])
    # No overlapping vocabulary → no results.
    assert index.search("zzz", top_k=3) == []


def test_keyword_index_respects_document_filter() -> None:
    records = [
        _result("a", 0, "shared keyword appears here"),
        _result("b", 0, "shared keyword appears here too"),
    ]
    index = KeywordIndex(records)
    out = index.search("shared keyword", top_k=5, where={"document_id": "b"})
    assert {r.metadata.document_id for r in out} == {"b"}

    out_in = index.search("shared keyword", top_k=5, where={"document_id": {"$in": ["a"]}})
    assert {r.metadata.document_id for r in out_in} == {"a"}


# -- RRF fusion -------------------------------------------------------------------


def test_rrf_rewards_agreement_across_lists() -> None:
    dense = [_result("d", 0, "x"), _result("d", 1, "y"), _result("d", 2, "z")]
    sparse = [_result("d", 2, "z"), _result("d", 3, "w")]
    fused = _reciprocal_rank_fusion([dense, sparse], rrf_k=60)
    # d::2 appears in both lists → should outrank d::0 which is only top of one list.
    ids = [r.id for r in fused]
    assert ids[0] == "d::2"
    assert set(ids) == {"d::0", "d::1", "d::2", "d::3"}


# -- HybridRetriever --------------------------------------------------------------


@pytest.fixture
def populated(tmp_path: Path) -> tuple[ChromaVectorStore, FakeEmbedder]:
    store = ChromaVectorStore(persist_dir=tmp_path / "c", collection_name="hybrid")
    embedder = FakeEmbedder(dimension=16)
    chunks = [
        _chunk("a", 0, "cats are small domestic animals"),
        _chunk("a", 1, "python is a programming language named after monty python"),
        _chunk("b", 0, "the sun is a star at the center of the solar system"),
    ]
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return store, embedder


def test_hybrid_retrieves_via_keyword_match(populated) -> None:
    store, embedder = populated
    retriever = HybridRetriever(embedder, store, default_top_k=2, default_fetch_k=10)
    # FakeEmbedder vectors are hash-based (no semantics); the BM25 side is what surfaces
    # the exact keyword match here — proving the sparse path contributes.
    out = retriever.retrieve("monty python programming")
    assert any("python" in r.text for r in out.results)


def test_hybrid_index_rebuilds_when_corpus_grows(populated) -> None:
    store, embedder = populated
    retriever = HybridRetriever(embedder, store, default_top_k=5, default_fetch_k=10)
    retriever.retrieve("cats")  # builds index at count=3
    store.add(
        [_chunk("c", 0, "a brand new document about volcanoes and lava")],
        embedder.embed_documents(["a brand new document about volcanoes and lava"]),
    )
    out = retriever.retrieve("volcanoes lava")
    assert any("volcanoes" in r.text for r in out.results)


def test_hybrid_degrades_to_dense_when_enumeration_unsupported(populated) -> None:
    store, embedder = populated

    class NoEnumStore:
        def __init__(self, inner):
            self._inner = inner

        def count(self):
            return self._inner.count()

        def all_records(self):
            raise NotImplementedError

        def query(self, *args, **kwargs):
            return self._inner.query(*args, **kwargs)

    retriever = HybridRetriever(embedder, NoEnumStore(store), default_top_k=2, default_fetch_k=10)
    out = retriever.retrieve("python")  # must not raise; dense-only
    assert len(out.results) == 2


def test_hybrid_matches_vector_retriever_interface(populated) -> None:
    store, embedder = populated
    hybrid = HybridRetriever(embedder, store, default_top_k=2, default_fetch_k=10)
    vector = VectorRetriever(embedder, store, default_top_k=2, default_fetch_k=10)
    assert type(hybrid.retrieve("cats")) is type(vector.retrieve("cats"))


def test_deleted_document_is_forgotten_when_replaced_by_one_of_equal_size(populated) -> None:
    """Same chunk count, different content: the keyword index must still be rebuilt."""
    store, embedder = populated
    retriever = HybridRetriever(embedder, store, default_top_k=5, default_fetch_k=10)
    retriever.retrieve("solar system")  # builds index at count=3

    text = "volcanoes erupt molten lava"
    store.delete_document("b")
    store.add([_chunk("c", 0, text)], embedder.embed_documents([text]))
    assert store.count() == 3

    assert all(r.metadata.document_id != "b" for r in retriever.retrieve("solar system").results)
    index = retriever._keyword_index()
    assert index is not None
    assert [r.metadata.document_id for r in index.search("volcanoes", top_k=5)] == ["c"]
