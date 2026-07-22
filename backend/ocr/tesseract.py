"""Tesseract OCR adapter (via :mod:`pytesseract`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.exceptions import OCRProcessingError
from core.logging import get_logger
from ocr.base import OCREngine

if TYPE_CHECKING:
    from PIL.Image import Image

log = get_logger("ocr.tesseract")


class TesseractEngine(OCREngine):
    """OCR backed by the Tesseract binary.

    Requires the system ``tesseract`` executable to be installed. The Python package
    ``pytesseract`` is only a thin wrapper. On Windows the binary path can be supplied
    explicitly via ``OCR__TESSERACT_CMD``.
    """

    name = "tesseract"

    def __init__(self, languages: list[str], tesseract_cmd: str | None = None) -> None:
        self._lang = "+".join(languages) if languages else "eng"
        self._tesseract_cmd = tesseract_cmd

    def _configure_binary(self) -> None:
        import pytesseract

        if self._tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd

    def is_available(self) -> bool:
        try:
            import pytesseract

            self._configure_binary()
            pytesseract.get_tesseract_version()
            return True
        except Exception as exc:  # binary missing or wrapper import failure
            log.debug("tesseract.unavailable", error=str(exc))
            return False

    def image_to_text(self, image: Image) -> str:
        try:
            import pytesseract

            self._configure_binary()
            return pytesseract.image_to_string(image, lang=self._lang).strip()
        except Exception as exc:
            raise OCRProcessingError(
                "Tesseract OCR failed to process a page image.",
                details={"engine": self.name, "reason": str(exc)},
            ) from exc
