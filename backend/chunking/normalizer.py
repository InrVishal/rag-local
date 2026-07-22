"""Text normalization.

Cleans extracted text before chunking. Operates at the *document* level (rather than
per isolated page) so that repeated headers/footers can be detected by their frequency
across pages. Every step is individually toggleable via :class:`NormalizationConfig`,
and a lighter default profile is used for Markdown to preserve its structure.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel

from core.logging import get_logger
from models.documents import ExtractedDocument, ExtractedPage, FileType

log = get_logger("chunking.normalizer")

# A line that is nothing but a page number, optionally decorated: "12", "- 12 -",
# "Page 12", "12 / 340".
_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:page\s+)?[-–—]?\s*\d+\s*(?:\s*/\s*\d+)?\s*[-–—]?\s*$",
    re.IGNORECASE,
)
_MULTI_SPACE_RE = re.compile(r"[ \t ]+")
_MULTI_BLANK_LINE_RE = re.compile(r"\n\s*\n\s*(?:\n\s*)+")
# End-of-line hyphenation: "exam-\nple" -> "example".
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
# Markdown lines whose leading structure must survive line-reflow.
_MD_STRUCTURE_RE = re.compile(r"^\s*(#{1,6}\s|[-*+]\s|\d+\.\s|>|\||```)")


class NormalizationConfig(BaseModel):
    """Feature flags controlling normalization steps."""

    fix_unicode: bool = True
    strip_page_numbers: bool = True
    strip_headers_footers: bool = True
    dehyphenate: bool = True
    join_wrapped_lines: bool = True
    collapse_whitespace: bool = True
    # A candidate header/footer line must appear on at least this fraction of pages.
    header_footer_min_ratio: float = 0.6
    # Only attempt header/footer detection when there are at least this many pages.
    header_footer_min_pages: int = 3

    @classmethod
    def for_file_type(cls, file_type: FileType) -> NormalizationConfig:
        """Return a profile tuned per format. Markdown keeps its line structure."""
        if file_type is FileType.markdown:
            return cls(
                join_wrapped_lines=False,
                dehyphenate=False,
                strip_headers_footers=False,
            )
        return cls()


class TextNormalizer:
    """Applies the configured normalization pipeline to a document."""

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self.config = config or NormalizationConfig()

    def normalize_document(self, document: ExtractedDocument) -> ExtractedDocument:
        cfg = self.config
        pages = document.pages

        if cfg.fix_unicode:
            pages = [p.model_copy(update={"text": self._fix_unicode(p.text)}) for p in pages]

        header_footer_lines: set[str] = set()
        if cfg.strip_headers_footers:
            header_footer_lines = self._detect_headers_footers(pages)

        cleaned: list[ExtractedPage] = []
        for page in pages:
            text = self._clean_page(page.text, header_footer_lines)
            cleaned.append(page.model_copy(update={"text": text}))

        result = document.model_copy(update={"pages": cleaned})
        log.debug(
            "normalized",
            filename=document.filename,
            before_chars=document.total_chars,
            after_chars=result.total_chars,
        )
        return result

    def normalize_text(self, text: str) -> str:
        """Normalize a standalone string (no cross-page header/footer detection)."""
        if self.config.fix_unicode:
            text = self._fix_unicode(text)
        return self._clean_page(text, header_footer_lines=set())

    # -- steps --------------------------------------------------------------------

    def _fix_unicode(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("�", "")  # Unicode replacement char
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Drop control chars except tab/newline.
        return "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")

    def _detect_headers_footers(self, pages: list[ExtractedPage]) -> set[str]:
        cfg = self.config
        if len(pages) < cfg.header_footer_min_pages:
            return set()
        from collections import Counter

        counter: Counter[str] = Counter()
        for page in pages:
            lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
            if not lines:
                continue
            # Consider the first two and last two non-empty lines as candidates.
            for candidate in {lines[0], lines[-1], *lines[:2], *lines[-2:]}:
                if 0 < len(candidate) <= 120 and not _PAGE_NUMBER_RE.match(candidate):
                    counter[candidate] += 1

        threshold = max(2, int(len(pages) * cfg.header_footer_min_ratio))
        repeated = {line for line, count in counter.items() if count >= threshold}
        if repeated:
            log.debug("headers_footers.detected", count=len(repeated))
        return repeated

    def _clean_page(self, text: str, header_footer_lines: set[str]) -> str:
        cfg = self.config
        if cfg.dehyphenate:
            text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

        lines = text.splitlines()
        kept: list[str] = []
        for line in lines:
            stripped = line.strip()
            if cfg.strip_headers_footers and stripped in header_footer_lines:
                continue
            if cfg.strip_page_numbers and _PAGE_NUMBER_RE.match(stripped):
                continue
            kept.append(line)
        text = "\n".join(kept)

        if cfg.join_wrapped_lines:
            text = self._reflow(text)

        if cfg.collapse_whitespace:
            text = _MULTI_SPACE_RE.sub(" ", text)
            text = _MULTI_BLANK_LINE_RE.sub("\n\n", text)
            text = "\n".join(line.rstrip() for line in text.splitlines())

        return text.strip()

    @staticmethod
    def _reflow(text: str) -> str:
        """Join soft-wrapped lines within a paragraph into single lines, while keeping
        blank-line paragraph breaks and structural (list/heading/code) lines intact."""
        paragraphs = re.split(r"\n\s*\n", text)
        reflowed: list[str] = []
        for para in paragraphs:
            lines = para.splitlines()
            if any(_MD_STRUCTURE_RE.match(ln) for ln in lines):
                reflowed.append("\n".join(lines))  # preserve structured blocks verbatim
                continue
            joined = " ".join(ln.strip() for ln in lines if ln.strip())
            if joined:
                reflowed.append(joined)
        return "\n\n".join(reflowed)
