"""Unit tests for text normalization."""

from __future__ import annotations

from chunking.normalizer import NormalizationConfig, TextNormalizer
from models.documents import ExtractedDocument, ExtractedPage, FileType


def _doc(pages: list[str], file_type: FileType = FileType.pdf) -> ExtractedDocument:
    return ExtractedDocument(
        filename="doc",
        file_type=file_type,
        pages=[ExtractedPage(page_number=i + 1, text=t) for i, t in enumerate(pages)],
    )


def test_collapses_whitespace() -> None:
    n = TextNormalizer()
    out = n.normalize_text("too    many     spaces\t\there")
    assert "  " not in out
    assert out == "too many spaces here"


def test_fixes_unicode_and_strips_replacement_char() -> None:
    n = TextNormalizer()
    out = n.normalize_text("weird​char� here")
    assert "�" not in out


def test_dehyphenates_line_wraps() -> None:
    n = TextNormalizer(NormalizationConfig(join_wrapped_lines=False))
    out = n.normalize_text("exam-\nple")
    assert "example" in out


def test_strips_standalone_page_numbers() -> None:
    n = TextNormalizer()
    out = n.normalize_text("Real content line.\n12\nMore content.")
    assert "\n12\n" not in f"\n{out}\n"
    assert "Real content line." in out
    assert "More content." in out


def test_reflows_wrapped_paragraph() -> None:
    n = TextNormalizer()
    out = n.normalize_text("This is a paragraph\nthat was soft wrapped\nacross three lines.")
    assert out == "This is a paragraph that was soft wrapped across three lines."


def test_detects_and_removes_repeated_headers() -> None:
    header = "CONFIDENTIAL — ACME CORP"
    pages = [f"{header}\nUnique body {i} with enough text." for i in range(5)]
    result = TextNormalizer().normalize_document(_doc(pages))
    assert all(header not in p.text for p in result.pages)
    assert all(f"Unique body {i}" in result.pages[i].text for i in range(5))


def test_markdown_profile_preserves_structure() -> None:
    md = "# Heading\n\n- item one\n- item two\n\nParagraph line one\nand line two."
    result = TextNormalizer(NormalizationConfig.for_file_type(FileType.markdown)).normalize_text(md)
    assert "# Heading" in result
    assert "- item one" in result
    assert "- item two" in result
