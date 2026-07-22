"""Unit tests for OCR engine adapters and the selection factory."""

from __future__ import annotations

from config.settings import OCREngine as OCREngineSetting
from config.settings import Settings
from ocr.factory import create_ocr_engine
from ocr.paddle import PaddleOCREngine
from ocr.tesseract import TesseractEngine


def test_disabled_engine_returns_none() -> None:
    settings = Settings(ocr__engine=OCREngineSetting.none, _env_file=None)
    assert create_ocr_engine(settings) is None


def test_explicit_unavailable_engine_raises(monkeypatch) -> None:
    from core.exceptions import ConfigurationError

    monkeypatch.setattr(TesseractEngine, "is_available", lambda self: False)
    settings = Settings(ocr__engine=OCREngineSetting.tesseract, _env_file=None)

    try:
        create_ocr_engine(settings)
    except ConfigurationError as exc:
        assert exc.details["engine"] == "tesseract"
    else:  # pragma: no cover
        raise AssertionError("expected ConfigurationError")


def test_auto_prefers_tesseract_then_paddle(monkeypatch) -> None:
    monkeypatch.setattr(TesseractEngine, "is_available", lambda self: False)
    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: True)
    settings = Settings(ocr__engine=OCREngineSetting.auto, _env_file=None)

    engine = create_ocr_engine(settings)
    assert engine is not None
    assert engine.name == "paddleocr"


def test_auto_returns_none_when_nothing_available(monkeypatch) -> None:
    monkeypatch.setattr(TesseractEngine, "is_available", lambda self: False)
    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: False)
    settings = Settings(ocr__engine=OCREngineSetting.auto, _env_file=None)
    assert create_ocr_engine(settings) is None


def test_tesseract_language_join() -> None:
    engine = TesseractEngine(languages=["eng", "deu"])
    assert engine._lang == "eng+deu"
