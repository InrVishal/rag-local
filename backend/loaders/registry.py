"""Loader registry: dispatch a file to the correct loader by extension.

New formats (HTML, CSV, PPTX) are added by implementing :class:`DocumentLoader` and
registering it here — no changes required in the calling service.
"""

from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from core.exceptions import UnsupportedDocumentError
from core.logging import get_logger
from loaders.base import DocumentLoader
from loaders.pdf import PdfLoader
from loaders.plaintext import MarkdownLoader, TextLoader
from loaders.word import DocxLoader
from models.documents import ExtractedDocument
from ocr.base import OCREngine

log = get_logger("loader.registry")


class LoaderRegistry:
    """Maps file extensions to loader instances."""

    def __init__(self, loaders: list[DocumentLoader]) -> None:
        self._by_extension: dict[str, DocumentLoader] = {}
        for loader in loaders:
            for ext in loader.extensions:
                self._by_extension[ext.lower()] = loader

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_extension))

    def get(self, path: Path) -> DocumentLoader:
        ext = path.suffix.lower()
        loader = self._by_extension.get(ext)
        if loader is None:
            raise UnsupportedDocumentError(
                f"Unsupported document type: '{ext or path.name}'.",
                details={"extension": ext, "supported": list(self.supported_extensions)},
            )
        return loader

    def load(self, path: Path, *, filename: str | None = None) -> ExtractedDocument:
        return self.get(path).load(path, filename=filename or path.name)


def build_loader_registry(settings: Settings, ocr_engine: OCREngine | None) -> LoaderRegistry:
    """Construct the default registry with all built-in loaders wired up."""
    loaders: list[DocumentLoader] = [
        PdfLoader(
            ocr_engine=ocr_engine,
            min_chars_per_page=settings.ocr__min_chars_per_page,
            dpi=settings.ocr__dpi,
        ),
        DocxLoader(),
        TextLoader(),
        MarkdownLoader(),
    ]
    registry = LoaderRegistry(loaders)
    log.info("loader.registry_ready", extensions=list(registry.supported_extensions))
    return registry
