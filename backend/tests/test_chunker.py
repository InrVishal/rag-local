"""Integration tests for the document chunker (normalization + splitting + metadata)."""

from __future__ import annotations

from chunking.chunker import DocumentChunker
from models.documents import ExtractedDocument, ExtractedPage, FileType


def _doc(pages: list[str]) -> ExtractedDocument:
    return ExtractedDocument(
        filename="report.pdf",
        file_type=FileType.pdf,
        pages=[ExtractedPage(page_number=i + 1, text=t) for i, t in enumerate(pages)],
    )


def test_chunks_carry_complete_metadata() -> None:
    doc = _doc(["Sentence content. " * 100])
    chunks = DocumentChunker(chunk_size=200, chunk_overlap=40).chunk_document(
        doc, document_id="doc-1"
    )
    assert chunks
    first = chunks[0]
    assert first.metadata.document_id == "doc-1"
    assert first.metadata.filename == "report.pdf"
    assert first.metadata.file_type == "pdf"
    assert first.metadata.page_number == 1
    assert first.metadata.chunk_number == 0
    assert first.metadata.char_count == len(first.text)
    assert first.metadata.created_at  # ISO timestamp present


def test_chunk_numbers_are_globally_sequential_across_pages() -> None:
    doc = _doc(["Alpha content here. " * 30, "Beta content here. " * 30])
    chunks = DocumentChunker(chunk_size=150, chunk_overlap=20).chunk_document(
        doc, document_id="doc-2"
    )
    numbers = [c.metadata.chunk_number for c in chunks]
    assert numbers == list(range(len(chunks)))
    pages = {c.metadata.page_number for c in chunks}
    assert pages == {1, 2}


def test_chunk_ids_are_deterministic_and_unique() -> None:
    doc = _doc(["Content sentence. " * 60])
    chunker = DocumentChunker(chunk_size=180, chunk_overlap=30)
    first = chunker.chunk_document(doc, document_id="doc-3")
    second = chunker.chunk_document(doc, document_id="doc-3")
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)
    assert first[0].id == "doc-3::0"


def test_empty_document_produces_no_chunks() -> None:
    doc = _doc(["", "   "])
    chunks = DocumentChunker(chunk_size=100, chunk_overlap=10).chunk_document(
        doc, document_id="doc-4"
    )
    assert chunks == []


def test_store_metadata_is_primitive_only() -> None:
    doc = _doc(["Some content to chunk. " * 20])
    chunk = DocumentChunker(chunk_size=100, chunk_overlap=10).chunk_document(
        doc, document_id="doc-5"
    )[0]
    store = chunk.metadata.as_store_dict()
    assert all(isinstance(v, (str, int, float, bool)) for v in store.values())
