"""Document chunker: orchestrates normalization + splitting into metadata-rich chunks.

Given an :class:`ExtractedDocument` and a document id, produces an ordered list of
:class:`Chunk` objects. Splitting is performed per page so that every chunk carries an
accurate ``page_number`` for citations, while ``chunk_number`` is a document-global,
0-based, monotonically increasing index (stable across re-indexing of the same content).
"""

from __future__ import annotations

from datetime import UTC, datetime

from chunking.normalizer import NormalizationConfig, TextNormalizer
from chunking.splitter import RecursiveCharacterTextSplitter
from core.logging import get_logger
from models.chunks import Chunk, ChunkMetadata
from models.documents import ExtractedDocument

log = get_logger("chunking.chunker")


class DocumentChunker:
    """Turns an extracted document into embeddable chunks."""

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        *,
        normalizer: TextNormalizer | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # An explicit normalizer overrides the per-file-type auto profile.
        self._explicit_normalizer = normalizer

    def chunk_document(self, document: ExtractedDocument, *, document_id: str) -> list[Chunk]:
        normalizer = self._explicit_normalizer or TextNormalizer(
            NormalizationConfig.for_file_type(document.file_type)
        )
        normalized = normalizer.normalize_document(document)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        created_at = datetime.now(UTC).isoformat()

        chunks: list[Chunk] = []
        chunk_number = 0
        for page in normalized.pages:
            for piece in splitter.split_text(page.text):
                metadata = ChunkMetadata(
                    document_id=document_id,
                    filename=document.filename,
                    source=document.filename,
                    file_type=document.file_type.value,
                    page_number=page.page_number,
                    chunk_number=chunk_number,
                    char_count=len(piece),
                    created_at=created_at,
                )
                chunks.append(
                    Chunk(
                        id=Chunk.make_id(document_id, chunk_number),
                        text=piece,
                        metadata=metadata,
                    )
                )
                chunk_number += 1

        log.info(
            "document.chunked",
            document_id=document_id,
            filename=document.filename,
            pages=normalized.page_count,
            chunks=len(chunks),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        return chunks
