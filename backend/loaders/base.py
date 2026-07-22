"""Document loader port."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from models.documents import ExtractedDocument


class DocumentLoader(ABC):
    """Abstract loader for one or more file extensions.

    Implementations are synchronous and CPU-bound; the service layer runs them in a
    worker thread so the event loop is never blocked.
    """

    #: File extensions (lowercase, leading dot) this loader handles.
    extensions: tuple[str, ...]

    @abstractmethod
    def load(self, path: Path, *, filename: str) -> ExtractedDocument:
        """Extract text from ``path``.

        Args:
            path: Absolute path to the stored upload.
            filename: Original client-supplied filename (for metadata; already
                sanitized by the upload layer).

        Raises:
            DocumentParsingError: on corrupt/unreadable input.
        """
