"""OCR abstraction: a pluggable engine port plus Tesseract/PaddleOCR adapters."""

from ocr.base import OCREngine
from ocr.factory import create_ocr_engine

__all__ = ["OCREngine", "create_ocr_engine"]
