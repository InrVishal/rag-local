"""PaddleOCR adapter.

PaddleOCR is an optional, heavyweight dependency (install with ``pip install -e
".[paddle]"``). Imports are deferred so the rest of the system runs without it. The
engine is initialized lazily on first use because model loading is expensive.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from core.exceptions import OCRProcessingError
from core.logging import get_logger
from ocr.base import OCREngine

if TYPE_CHECKING:
    from PIL.Image import Image

log = get_logger("ocr.paddle")

# PaddleOCR uses ISO-639-1-ish codes; map common Tesseract 3-letter codes across.
_LANG_MAP = {"eng": "en", "deu": "german", "fra": "french", "spa": "spanish", "chi_sim": "ch"}


class PaddleOCREngine(OCREngine):
    """OCR backed by PaddleOCR."""

    name = "paddleocr"

    def __init__(self, languages: list[str]) -> None:
        first = languages[0] if languages else "eng"
        self._lang = _LANG_MAP.get(first, "en")
        self._engine: Any | None = None

    def is_available(self) -> bool:
        try:
            import paddleocr  # noqa: F401

            return True
        except Exception as exc:
            log.debug("paddleocr.unavailable", error=str(exc))
            return False

    def _get_engine(self) -> Any:
        if self._engine is None:
            from paddleocr import PaddleOCR

            log.info("paddleocr.loading", lang=self._lang)
            self._engine = PaddleOCR(use_angle_cls=True, lang=self._lang, show_log=False)
        return self._engine

    def image_to_text(self, image: Image) -> str:
        try:
            import numpy as np

            engine = self._get_engine()
            result = engine.ocr(np.array(image.convert("RGB")), cls=True)
            lines: list[str] = []
            for page in result or []:
                for entry in page or []:
                    # entry == [box, (text, confidence)]
                    if entry and len(entry) >= 2 and entry[1]:
                        lines.append(str(entry[1][0]))
            return "\n".join(lines).strip()
        except Exception as exc:
            raise OCRProcessingError(
                "PaddleOCR failed to process a page image.",
                details={"engine": self.name, "reason": str(exc)},
            ) from exc
