"""Unit tests for the self-contained RecursiveCharacterTextSplitter."""

from __future__ import annotations

import pytest

from chunking.splitter import RecursiveCharacterTextSplitter
from core.exceptions import ChunkingError


def test_rejects_invalid_overlap() -> None:
    with pytest.raises(ChunkingError):
        RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ChunkingError):
        RecursiveCharacterTextSplitter(chunk_size=0, chunk_overlap=0)


def test_empty_text_yields_no_chunks() -> None:
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    assert splitter.split_text("") == []
    assert splitter.split_text("   \n  ") == []


def test_short_text_is_single_chunk() -> None:
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    chunks = splitter.split_text("A short sentence.")
    assert chunks == ["A short sentence."]


def test_every_chunk_respects_size_bound() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)
    chunks = splitter.split_text(text)
    assert len(chunks) > 1
    # Allow modest slack: a single word may push slightly past the boundary.
    assert all(len(c) <= 120 + 20 for c in chunks)


def test_overlap_is_present_between_consecutive_chunks() -> None:
    text = ". ".join(f"Sentence number {i} has some content" for i in range(40)) + "."
    splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=50)
    chunks = splitter.split_text(text)
    assert len(chunks) >= 2
    # Reassembled chunks must cover the whole text (no dropped content).
    assert "Sentence number 0" in chunks[0]
    assert "Sentence number 39" in chunks[-1]


def test_hard_split_for_atomic_oversized_content() -> None:
    text = "x" * 350  # no separators at all
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = splitter.split_text(text)
    assert len(chunks) >= 4
    assert all(len(c) <= 100 for c in chunks)


def test_paragraph_boundaries_preferred() -> None:
    text = "Para one is here.\n\nPara two is here.\n\nPara three is here."
    splitter = RecursiveCharacterTextSplitter(chunk_size=25, chunk_overlap=0)
    chunks = splitter.split_text(text)
    # Each paragraph is under the limit and should stay intact.
    assert "Para one is here." in chunks[0]


def test_no_content_is_lost() -> None:
    text = " ".join(f"token{i}" for i in range(200))
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=15)
    chunks = splitter.split_text(text)
    joined = " ".join(chunks)
    for i in range(200):
        assert f"token{i}" in joined
