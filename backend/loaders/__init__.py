"""Document loaders: convert an uploaded file into an :class:`ExtractedDocument`.

The public entrypoint is :func:`build_loader_registry`, which wires the concrete loaders
(and the OCR engine, for PDFs) according to :class:`~config.settings.Settings`.
"""

from loaders.base import DocumentLoader
from loaders.registry import LoaderRegistry, build_loader_registry

__all__ = ["DocumentLoader", "LoaderRegistry", "build_loader_registry"]
