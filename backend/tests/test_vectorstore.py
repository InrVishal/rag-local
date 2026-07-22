"""Integration tests for the ChromaDB vector store adapter (real Chroma, temp dir)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from models.chunks import Chunk, ChunkMetadata
from tests.fakes import FakeEmbedder
from vectorstore.chroma_store import ChromaVectorStore


def _chunk(document_id: str, n: int, text: str, page: int = 1) -> Chunk:
    return Chunk(
        id=Chunk.make_id(document_id, n),
        text=text,
        metadata=ChunkMetadata(
            document_id=document_id,
            filename=f"{document_id}.txt",
            source=f"{document_id}.txt",
            file_type="txt",
            page_number=page,
            chunk_number=n,
            char_count=len(text),
            created_at=datetime.now(UTC).isoformat(),
        ),
    )


@pytest.fixture
def store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test")


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=16)


def _add(store: ChromaVectorStore, embedder: FakeEmbedder, chunks: list[Chunk]) -> None:
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))


def test_add_and_count(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    _add(store, embedder, [_chunk("d1", i, f"content number {i}") for i in range(5)])
    assert store.count() == 5


def test_query_returns_most_similar_first(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    chunks = [
        _chunk("d1", 0, "the quick brown fox"),
        _chunk("d1", 1, "machine learning models"),
        _chunk("d1", 2, "retrieval augmented generation"),
    ]
    _add(store, embedder, chunks)

    query_vec = embedder.embed_query("retrieval augmented generation")
    results = store.query(query_vec, top_k=3)
    assert results[0].text == "retrieval augmented generation"
    assert results[0].score == pytest.approx(1.0, abs=1e-4)
    # Scores must be sorted descending.
    assert results == sorted(results, key=lambda r: r.score, reverse=True)


def test_top_k_is_respected(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    _add(store, embedder, [_chunk("d1", i, f"unique text {i}") for i in range(10)])
    assert len(store.query(embedder.embed_query("unique text 3"), top_k=4)) == 4


def test_metadata_filter_scopes_results(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    _add(store, embedder, [_chunk("d1", 0, "alpha document text")])
    _add(store, embedder, [_chunk("d2", 0, "beta document text")])

    results = store.query(
        embedder.embed_query("document text"), top_k=5, where={"document_id": "d2"}
    )
    assert results
    assert all(r.metadata.document_id == "d2" for r in results)


def test_count_by_document(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    _add(store, embedder, [_chunk("d1", i, f"a{i}") for i in range(3)])
    _add(store, embedder, [_chunk("d2", i, f"b{i}") for i in range(2)])
    assert store.count_by_document("d1") == 3
    assert store.count_by_document("d2") == 2


def test_delete_document_removes_only_that_document(
    store: ChromaVectorStore, embedder: FakeEmbedder
) -> None:
    _add(store, embedder, [_chunk("d1", i, f"a{i}") for i in range(3)])
    _add(store, embedder, [_chunk("d2", i, f"b{i}") for i in range(2)])

    removed = store.delete_document("d1")
    assert removed == 3
    assert store.count() == 2
    assert store.count_by_document("d1") == 0


def test_replace_document_reindexes(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    _add(store, embedder, [_chunk("d1", i, f"old {i}") for i in range(4)])
    new_chunks = [_chunk("d1", i, f"new {i}") for i in range(2)]
    store.replace_document("d1", new_chunks, embedder.embed_documents([c.text for c in new_chunks]))

    assert store.count_by_document("d1") == 2
    results = store.query(embedder.embed_query("new 1"), top_k=5)
    assert any("new" in r.text for r in results)
    assert all("old" not in r.text for r in results)


def test_upsert_is_idempotent_on_same_ids(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    chunks = [_chunk("d1", i, f"text {i}") for i in range(3)]
    _add(store, embedder, chunks)
    _add(store, embedder, chunks)  # same ids again
    assert store.count() == 3


def test_reset_clears_all(store: ChromaVectorStore, embedder: FakeEmbedder) -> None:
    _add(store, embedder, [_chunk("d1", i, f"t{i}") for i in range(5)])
    store.reset()
    assert store.count() == 0


def test_health_reports_ok(store: ChromaVectorStore) -> None:
    ok, detail = store.health()
    assert ok is True
    assert "chroma" in detail
