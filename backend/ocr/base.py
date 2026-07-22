"""OCR engine port.

Concrete engines (Tesseract, PaddleOCR) implement this interface so the loader layer
depends only on the abstraction. Engines operate on a single in-memory image and return
plain text; rendering PDF pages to images is the caller's responsibility.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid importing Pillow at module import time
    from PIL.Image import Image


class OCREngine(ABC):
    """Abstract OCR engine."""

    #: Human-readable engine identifier (used in logs and metadata).
    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the engine's runtime dependencies are installed/usable."""

    @abstractmethod
    def image_to_text(self, image: Image) -> str:
        """Extract text from a single PIL image. Must raise :class:`OCRProcessingError`
        on failure rather than returning partial/garbage output silently."""
