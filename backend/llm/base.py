"""LLM client port.

The interface is async because generation is I/O-bound (HTTP to a local model server).
Adapters provide both a buffered :meth:`generate` and a token-streaming :meth:`stream`,
plus health/model-listing for the dashboard and readiness checks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from pydantic import BaseModel

from models.chat import Message


class LLMOptions(BaseModel):
    """Per-request generation overrides. Unset fields fall back to client defaults."""

    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None


class LLMClient(ABC):
    @abstractmethod
    async def generate(self, messages: list[Message], *, options: LLMOptions | None = None) -> str:
        """Return the complete generated text (buffered)."""

    @abstractmethod
    def stream(
        self, messages: list[Message], *, options: LLMOptions | None = None
    ) -> AsyncIterator[str]:
        """Yield generated text incrementally as tokens/chunks arrive."""

    @abstractmethod
    async def list_models(self) -> list[str]:
        """List models available on the local runtime."""

    @abstractmethod
    async def health(self) -> tuple[bool, str]:
        """Readiness probe: (ok, detail)."""

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        """Release any held resources (HTTP connections)."""
