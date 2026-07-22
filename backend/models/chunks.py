"""Chunk domain models.

A :class:`Chunk` is the atomic unit stored in the vector database. Its metadata is
deliberately flat (only ``str``/``int``/``float``/``bool`` values) so it can be persisted
directly as vector-store metadata without transformation, and used verbatim for
metadata filtering and citations.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Flat, primitive-only metadata attached to every chunk."""

    document_id: str
    filename: str
    source: str
    file_type: str
    page_number: int = Field(ge=1)
    chunk_number: int = Field(ge=0, description="0-based index within the document")
    char_count: int = Field(ge=0)
    created_at: str = Field(description="ISO-8601 UTC timestamp")

    def as_store_dict(self) -> dict[str, str | int | float | bool]:
        """Return a dict suitable for direct storage as vector metadata."""
        return self.model_dump()


class Chunk(BaseModel):
    """A single text chunk plus its metadata."""

    id: str
    text: str
    metadata: ChunkMetadata

    @staticmethod
    def make_id(document_id: str, chunk_number: int) -> str:
        """Deterministic, collision-free id (stable across re-indexing)."""
        return f"{document_id}::{chunk_number}"
