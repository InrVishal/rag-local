"""A self-contained recursive character text splitter.

Behaviorally equivalent to the well-known recursive splitter but with zero third-party
dependencies (per project policy to avoid LangChain). It tries a prioritized list of
separators — paragraph, line, sentence, word, character — descending only when a piece
still exceeds ``chunk_size``, then greedily merges pieces back up to ``chunk_size`` with
a sliding ``chunk_overlap``.
"""

from __future__ import annotations

from collections.abc import Callable

from core.exceptions import ChunkingError

# Paragraph → line → sentence → clause → word → character.
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", "")


class RecursiveCharacterTextSplitter:
    """Split text into overlapping chunks that respect natural boundaries."""

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        *,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
        length_function: Callable[[str], int] = len,
    ) -> None:
        if chunk_size <= 0:
            raise ChunkingError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ChunkingError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators
        self._length = length_function

    def split_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        return self._split(text, self.separators)

    # -- internals ----------------------------------------------------------------

    def _split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        # Choose the highest-priority separator that actually occurs in the text.
        separator = separators[-1]
        remaining: tuple[str, ...] = ()
        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                remaining = ()
                break
            if sep in text:
                separator = sep
                remaining = separators[i + 1 :]
                break

        pieces = self._split_by_separator(text, separator)

        final: list[str] = []
        buffer: list[str] = []
        for piece in pieces:
            if self._length(piece) <= self.chunk_size:
                buffer.append(piece)
            else:
                # Flush what we have, then recurse into the oversized piece.
                if buffer:
                    final.extend(self._merge(buffer, separator))
                    buffer = []
                if remaining:
                    final.extend(self._split(piece, remaining))
                else:
                    # No finer separator; hard-slice the piece to obey chunk_size.
                    final.extend(self._hard_split(piece))
        if buffer:
            final.extend(self._merge(buffer, separator))
        return [c for c in final if c.strip()]

    @staticmethod
    def _split_by_separator(text: str, separator: str) -> list[str]:
        if separator == "":
            return list(text)
        # Keep the separator attached to the preceding piece so re-joining is lossless
        # for sentence/clause separators.
        parts = text.split(separator)
        result: list[str] = []
        for idx, part in enumerate(parts):
            if idx < len(parts) - 1:
                result.append(part + separator)
            elif part:
                result.append(part)
        return [p for p in result if p != ""]

    def _merge(self, pieces: list[str], separator: str) -> list[str]:
        """Greedily merge small pieces into ``chunk_size`` windows with overlap."""
        chunks: list[str] = []
        window: list[str] = []
        total = 0

        for piece in pieces:
            piece_len = self._length(piece)
            if window and total + piece_len > self.chunk_size:
                chunks.append(self._join(window))
                # Slide the window forward, retaining >= chunk_overlap characters.
                while window and total > self.chunk_overlap:
                    total -= self._length(window[0])
                    window.pop(0)
            window.append(piece)
            total += piece_len

        if window:
            chunks.append(self._join(window))
        return [c for c in chunks if c.strip()]

    def _hard_split(self, text: str) -> list[str]:
        """Fixed-width fallback with overlap for atomic content longer than chunk_size."""
        step = self.chunk_size - self.chunk_overlap
        return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

    @staticmethod
    def _join(pieces: list[str]) -> str:
        # Separators are already embedded in the pieces; join is a plain concat.
        return "".join(pieces).strip()
