"""Plain-text and Markdown loaders.

Both read UTF-8 (with a tolerant fallback) and preserve the raw text — structural
normalization happens later in the chunking layer. Markdown is kept verbatim so the
splitter can use heading boundaries.
"""

from __future__ import annotations

from pathlib import Path

from core.exceptions import DocumentParsingError
from core.logging import get_logger
from loaders.base import DocumentLoader
from models.documents import ExtractedDocument, ExtractedPage, FileType

log = get_logger("loader.text")


def _read_text(path: Path, filename: str) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise DocumentParsingError(
                "Failed to read text file.",
                details={"filename": filename, "reason": str(exc)},
            ) from exc
    # Last resort: decode with replacement so we never hard-fail on odd bytes.
    return path.read_bytes().decode("utf-8", errors="replace")


class TextLoader(DocumentLoader):
    extensions = (".txt",)

    def load(self, path: Path, *, filename: str) -> ExtractedDocument:
        text = _read_text(path, filename).strip()
        result = ExtractedDocument(
            filename=filename,
            file_type=FileType.txt,
            pages=[ExtractedPage(page_number=1, text=text)],
        )
        log.info("txt.loaded", filename=filename, chars=result.total_chars)
        return result


class MarkdownLoader(DocumentLoader):
    extensions = (".md", ".markdown")

    def load(self, path: Path, *, filename: str) -> ExtractedDocument:
        text = _read_text(path, filename).strip()
        result = ExtractedDocument(
            filename=filename,
            file_type=FileType.markdown,
            pages=[ExtractedPage(page_number=1, text=text)],
        )
        log.info("markdown.loaded", filename=filename, chars=result.total_chars)
        return result
