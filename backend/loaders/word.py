"""DOCX loader built directly on ``python-docx``.

Word documents have no reliable page boundaries at the XML level, so the whole document
is represented as a single :class:`ExtractedPage`. Paragraphs and table cell text are
extracted in document order.
"""

from __future__ import annotations

from pathlib import Path

from core.exceptions import DocumentParsingError
from core.logging import get_logger
from loaders.base import DocumentLoader
from models.documents import ExtractedDocument, ExtractedPage, FileType

log = get_logger("loader.docx")


class DocxLoader(DocumentLoader):
    extensions = (".docx",)

    def load(self, path: Path, *, filename: str) -> ExtractedDocument:
        try:
            import docx

            document = docx.Document(str(path))
        except Exception as exc:
            raise DocumentParsingError(
                "Failed to open DOCX; the file may be corrupt or not a valid .docx.",
                details={"filename": filename, "reason": str(exc)},
            ) from exc

        parts: list[str] = [p.text for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))

        text = "\n".join(parts).strip()
        properties = self._extract_properties(document)
        result = ExtractedDocument(
            filename=filename,
            file_type=FileType.docx,
            pages=[ExtractedPage(page_number=1, text=text)],
            properties=properties,
        )
        log.info("docx.loaded", filename=filename, chars=result.total_chars)
        return result

    @staticmethod
    def _extract_properties(document: object) -> dict[str, str]:
        props: dict[str, str] = {}
        try:
            core = document.core_properties  # type: ignore[attr-defined]
            for key in ("author", "title", "subject", "category"):
                value = getattr(core, key, None)
                if value:
                    props[key] = str(value)
        except Exception:  # properties are best-effort metadata
            pass
        return props
