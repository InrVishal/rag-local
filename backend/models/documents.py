"""Domain models describing extracted document content.

These are transport-agnostic value objects produced by the loader layer and consumed by
the normalization/chunking layer. Keeping them separate from ORM and API schemas means
each layer can evolve independently.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FileType(StrEnum):
    """Canonical document types the system can ingest."""

    pdf = "pdf"
    docx = "docx"
    txt = "txt"
    markdown = "markdown"

    @classmethod
    def from_extension(cls, extension: str) -> FileType:
        """Map a file extension (with or without leading dot) to a :class:`FileType`."""
        ext = extension.lower().lstrip(".")
        mapping = {
            "pdf": cls.pdf,
            "docx": cls.docx,
            "txt": cls.txt,
            "md": cls.markdown,
            "markdown": cls.markdown,
        }
        if ext not in mapping:
            raise ValueError(f"Unsupported extension: {extension!r}")
        return mapping[ext]


class ExtractedPage(BaseModel):
    """Text extracted from a single logical page.

    For formats without a page concept (DOCX/TXT/MD) the whole document is a single
    page with ``page_number == 1``.
    """

    page_number: int = Field(ge=1, description="1-indexed page number")
    text: str
    ocr_used: bool = False

    @property
    def char_count(self) -> int:
        return len(self.text)


class ExtractedDocument(BaseModel):
    """Full text extraction result for one uploaded file."""

    filename: str
    file_type: FileType
    pages: list[ExtractedPage] = Field(default_factory=list)
    # Free-form document properties surfaced by the loader (author, title, producer…).
    properties: dict[str, str] = Field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def total_chars(self) -> int:
        return sum(page.char_count for page in self.pages)

    @property
    def ocr_used(self) -> bool:
        return any(page.ocr_used for page in self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)

    def is_empty(self) -> bool:
        """True when no meaningful text could be extracted (even after OCR)."""
        return self.total_chars == 0


class DocumentStatus(StrEnum):
    """Lifecycle of an uploaded document as it moves through the pipeline."""

    pending = "pending"  # uploaded, not yet processed
    processing = "processing"  # extracting/normalizing/chunking
    indexing = "indexing"  # embedding + writing vectors
    completed = "completed"  # searchable
    failed = "failed"  # see `error`


class DocumentRecord(BaseModel):
    """Persisted metadata for an uploaded document (mirrors the ORM row)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: DocumentStatus
    error: str | None = None
    page_count: int = 0
    chunk_count: int = 0
    ocr_used: bool = False
    embedding_model: str | None = None
    created_at: datetime
    updated_at: datetime
