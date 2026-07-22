"""OCR engine selection with runtime auto-detection.

The engine is chosen from :class:`~config.settings.Settings`:

- ``none``      → OCR disabled (returns ``None``).
- ``tesseract`` → Tesseract; raises if requested but unavailable.
- ``paddleocr`` → PaddleOCR; raises if requested but unavailable.
- ``auto``      → try Tesseract first, then PaddleOCR; returns ``None`` if neither is
                  installed (the pipeline then simply skips OCR).
"""

from __future__ import annotations

from config.settings import OCREngine as OCREngineSetting
from config.settings import Settings
from core.exceptions import ConfigurationError
from core.logging import get_logger
from ocr.base import OCREngine
from ocr.paddle import PaddleOCREngine
from ocr.tesseract import TesseractEngine

log = get_logger("ocr.factory")


def create_ocr_engine(settings: Settings) -> OCREngine | None:
    """Build the configured OCR engine, or ``None`` when OCR is unavailable/disabled."""
    choice = settings.ocr__engine

    if choice is OCREngineSetting.none:
        log.info("ocr.disabled")
        return None

    tesseract = TesseractEngine(
        languages=settings.ocr__languages, tesseract_cmd=settings.ocr__tesseract_cmd
    )
    paddle = PaddleOCREngine(languages=settings.ocr__languages)

    if choice is OCREngineSetting.tesseract:
        return _require(tesseract)
    if choice is OCREngineSetting.paddleocr:
        return _require(paddle)

    # auto
    for engine in (tesseract, paddle):
        if engine.is_available():
            log.info("ocr.selected", engine=engine.name, mode="auto")
            return engine
    log.warning("ocr.none_available", mode="auto")
    return None


def _require(engine: OCREngine) -> OCREngine:
    if not engine.is_available():
        raise ConfigurationError(
            f"OCR engine '{engine.name}' was requested but is not available. "
            "Install its runtime dependencies or set OCR__ENGINE=auto.",
            details={"engine": engine.name},
        )
    log.info("ocr.selected", engine=engine.name, mode="explicit")
    return engine
