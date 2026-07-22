"""Unit + integration tests for document loaders and the loader registry."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from config.settings import Settings
from core.exceptions import UnsupportedDocumentError
from loaders.pdf import PdfLoader
from loaders.plaintext import MarkdownLoader, TextLoader
from loaders.registry import build_loader_registry
from loaders.word import DocxLoader
from models.documents import FileType
from ocr.base import OCREngine


class StubOCREngine(OCREngine):
    """Deterministic OCR stub used to exercise the scanned-PDF fallback path."""

    name = "stub"

    def __init__(self, text: str = "OCR EXTRACTED TEXT") -> None:
        self._text = text
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def image_to_text(self, image) -> str:
        self.calls += 1
        return self._text


# -- helpers ----------------------------------------------------------------------


def _make_text_pdf(path: Path, text: str) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def _make_blank_pdf(path: Path) -> None:
    doc = fitz.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()


# -- plain text / markdown --------------------------------------------------------


def test_text_loader_reads_content(tmp_path: Path) -> None:
    p = tmp_path / "note.txt"
    p.write_text("hello world", encoding="utf-8")
    doc = TextLoader().load(p, filename="note.txt")
    assert doc.file_type is FileType.txt
    assert doc.full_text == "hello world"
    assert doc.page_count == 1


def test_markdown_loader_preserves_markup(tmp_path: Path) -> None:
    p = tmp_path / "doc.md"
    p.write_text("# Title\n\nSome **bold** text.", encoding="utf-8")
    doc = MarkdownLoader().load(p, filename="doc.md")
    assert doc.file_type is FileType.markdown
    assert "# Title" in doc.full_text


def test_text_loader_handles_non_utf8(tmp_path: Path) -> None:
    p = tmp_path / "latin.txt"
    p.write_bytes("café résumé".encode("latin-1"))
    doc = TextLoader().load(p, filename="latin.txt")
    assert "caf" in doc.full_text


# -- docx -------------------------------------------------------------------------


def test_docx_loader_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    import docx

    d = docx.Document()
    d.add_paragraph("First paragraph.")
    d.add_paragraph("Second paragraph.")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "A"
    table.rows[0].cells[1].text = "B"
    path = tmp_path / "sample.docx"
    d.save(str(path))

    doc = DocxLoader().load(path, filename="sample.docx")
    assert doc.file_type is FileType.docx
    assert "First paragraph." in doc.full_text
    assert "A | B" in doc.full_text


# -- pdf --------------------------------------------------------------------------


def test_pdf_loader_extracts_embedded_text(tmp_path: Path) -> None:
    path = tmp_path / "text.pdf"
    _make_text_pdf(path, "Embedded PDF text content")
    doc = PdfLoader().load(path, filename="text.pdf")
    assert doc.file_type is FileType.pdf
    assert "Embedded PDF text" in doc.full_text
    assert doc.ocr_used is False


def test_pdf_loader_triggers_ocr_on_scanned_page(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    _make_blank_pdf(path)
    ocr = StubOCREngine("recovered via ocr")
    loader = PdfLoader(ocr_engine=ocr, min_chars_per_page=40)

    doc = loader.load(path, filename="scan.pdf")
    assert ocr.calls == 1
    assert doc.ocr_used is True
    assert "recovered via ocr" in doc.full_text


def test_pdf_loader_skips_ocr_when_text_present(tmp_path: Path) -> None:
    path = tmp_path / "rich.pdf"
    _make_text_pdf(path, "This page has plenty of real embedded text to exceed threshold.")
    ocr = StubOCREngine()
    PdfLoader(ocr_engine=ocr, min_chars_per_page=10).load(path, filename="rich.pdf")
    assert ocr.calls == 0


def test_corrupt_pdf_raises_parse_error(tmp_path: Path) -> None:
    from core.exceptions import DocumentParsingError

    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 not really a pdf")
    with pytest.raises(DocumentParsingError):
        PdfLoader().load(path, filename="broken.pdf")


# -- registry ---------------------------------------------------------------------


def test_registry_dispatches_by_extension(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    registry = build_loader_registry(settings, ocr_engine=None)
    assert set(registry.supported_extensions) >= {".pdf", ".docx", ".txt", ".md", ".markdown"}

    p = tmp_path / "x.txt"
    p.write_text("content", encoding="utf-8")
    assert registry.load(p).full_text == "content"


def test_registry_rejects_unsupported(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    registry = build_loader_registry(settings, ocr_engine=None)
    p = tmp_path / "data.xlsx"
    p.write_bytes(b"binary")
    with pytest.raises(UnsupportedDocumentError):
        registry.get(p)
