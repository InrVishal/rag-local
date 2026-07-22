"""PDF loader built directly on PyMuPDF (``fitz``), with automatic OCR fallback.

Extraction strategy, per page:
1. Pull the embedded text layer (fast, exact).
2. If a page yields fewer than ``min_chars_per_page`` characters, treat it as scanned:
   render the page to an image at ``dpi`` and run it through the OCR engine (if one is
   available). This is how the system "automatically detects whether OCR is required"
   without any user input.
"""

from __future__ import annotations

import io
from pathlib import Path

import fitz  # PyMuPDF

from core.exceptions import DocumentParsingError
from core.logging import get_logger
from loaders.base import DocumentLoader
from models.documents import ExtractedDocument, ExtractedPage, FileType
from ocr.base import OCREngine

log = get_logger("loader.pdf")


class PdfLoader(DocumentLoader):
    extensions = (".pdf",)

    def __init__(
        self,
        ocr_engine: OCREngine | None = None,
        *,
        min_chars_per_page: int = 40,
        dpi: int = 300,
    ) -> None:
        self._ocr = ocr_engine
        self._min_chars = min_chars_per_page
        self._dpi = dpi

    def load(self, path: Path, *, filename: str) -> ExtractedDocument:
        try:
            doc = fitz.open(path)
        except Exception as exc:
            raise DocumentParsingError(
                "Failed to open PDF; the file may be corrupt or password-protected.",
                details={"filename": filename, "reason": str(exc)},
            ) from exc

        pages: list[ExtractedPage] = []
        try:
            for index, page in enumerate(doc):
                text = (page.get_text("text") or "").strip()
                ocr_used = False
                if len(text) < self._min_chars and self._ocr is not None:
                    ocr_text = self._ocr_page(page, index + 1, filename)
                    if len(ocr_text) > len(text):
                        text, ocr_used = ocr_text, True
                pages.append(ExtractedPage(page_number=index + 1, text=text, ocr_used=ocr_used))
            properties = self._extract_properties(doc)
        finally:
            doc.close()

        document = ExtractedDocument(
            filename=filename, file_type=FileType.pdf, pages=pages, properties=properties
        )
        log.info(
            "pdf.loaded",
            filename=filename,
            pages=document.page_count,
            chars=document.total_chars,
            ocr_used=document.ocr_used,
        )
        return document

    def _ocr_page(self, page: fitz.Page, page_number: int, filename: str) -> str:
        assert self._ocr is not None
        try:
            from PIL import Image

            pix = page.get_pixmap(dpi=self._dpi)
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            text = self._ocr.image_to_text(image).strip()
            log.debug("pdf.ocr_page", filename=filename, page=page_number, chars=len(text))
            return text
        except Exception as exc:
            # OCR failure on a single page is non-fatal; log and continue with no text.
            log.warning("pdf.ocr_page_failed", filename=filename, page=page_number, error=str(exc))
            return ""

    @staticmethod
    def _extract_properties(doc: fitz.Document) -> dict[str, str]:
        meta = doc.metadata or {}
        return {k: str(v) for k, v in meta.items() if v}
