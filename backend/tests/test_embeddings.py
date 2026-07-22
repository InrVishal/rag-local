"""Tests for the embedding port (batching/progress) and the real adapter (opt-in)."""

from __future__ import annotations

import os

import pytest

from core.exceptions import EmbeddingError
from tests.fakes import FakeEmbedder


def test_embed_documents_preserves_order_and_count() -> None:
    embedder = FakeEmbedder(dimension=8)
    texts = [f"chunk {i}" for i in range(10)]
    vectors = embedder.embed_documents(texts)
    assert len(vectors) == 10
    assert all(len(v) == 8 for v in vectors)
    # Determinism: same input → same output.
    assert embedder.embed_documents(texts) == vectors


def test_embed_documents_batches_by_batch_size() -> None:
    embedder = FakeEmbedder(dimension=4, batch_size=3)
    embedder.embed_documents([f"t{i}" for i in range(10)])
    batch_lengths = [n for n, _is_query in embedder.encoded_batches]
    assert batch_lengths == [3, 3, 3, 1]


def test_progress_callback_is_invoked_per_batch() -> None:
    embedder = FakeEmbedder(dimension=4, batch_size=4)
    events: list[tuple[int, int]] = []
    embedder.embed_documents(
        [f"t{i}" for i in range(10)], on_progress=lambda d, t: events.append((d, t))
    )
    assert events == [(4, 10), (8, 10), (10, 10)]


def test_empty_input_returns_empty_list() -> None:
    assert FakeEmbedder().embed_documents([]) == []


def test_embed_query_uses_query_path() -> None:
    embedder = FakeEmbedder(dimension=6)
    vec = embedder.embed_query("what is rag?")
    assert len(vec) == 6
    assert embedder.encoded_batches[-1] == (1, True)


def test_embed_empty_query_raises() -> None:
    with pytest.raises(EmbeddingError):
        FakeEmbedder().embed_query("   ")


def test_health_probe_ok() -> None:
    ok, detail = FakeEmbedder().health()
    assert ok is True
    assert "fake-embedder" in detail


@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="Set RUN_MODEL_TESTS=1 to run the real (downloading) SentenceTransformers test.",
)
def test_sentence_transformers_adapter_real_model(tmp_path) -> None:
    from embeddings.sentence_transformer import SentenceTransformersEmbedder

    embedder = SentenceTransformersEmbedder(
        "sentence-transformers/all-MiniLM-L6-v2", cache_dir=tmp_path
    )
    embedder.warmup()
    assert embedder.dimension == 384
    vectors = embedder.embed_documents(["hello world", "goodbye world"])
    assert len(vectors) == 2 and len(vectors[0]) == 384
    q = embedder.embed_query("a greeting")
    assert len(q) == 384
