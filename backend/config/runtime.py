"""Runtime-tunable configuration.

The static :class:`Settings` (env) provides *defaults*; this mutable holder carries the
values a user can change live from the Settings page. Services read from it at call time
so changes take effect without a restart, except for a couple of fields (embedding model,
Ollama base URL) whose change requires a restart/re-index — flagged via
:data:`REQUIRES_RESTART`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from config.settings import Settings

# Editable field -> whether changing it requires an app restart / re-index to take effect.
REQUIRES_RESTART: dict[str, bool] = {
    "llm_model": False,
    "temperature": False,
    "max_tokens": False,
    "top_k": False,
    "fetch_k": False,
    "chunk_size": False,
    "chunk_overlap": False,
    "embedding_model": True,  # model is loaded once at startup
    "ollama_base_url": True,  # client is constructed once at startup
}


@dataclass
class RuntimeConfig:
    """Live, user-tunable configuration."""

    llm_model: str
    temperature: float
    max_tokens: int
    top_k: int
    fetch_k: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    ollama_base_url: str

    @classmethod
    def from_settings(cls, settings: Settings) -> RuntimeConfig:
        return cls(
            llm_model=settings.ollama__model,
            temperature=settings.ollama__temperature,
            max_tokens=settings.ollama__max_tokens,
            top_k=settings.retrieval__top_k,
            fetch_k=settings.retrieval__fetch_k,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            embedding_model=settings.embedding__model_name,
            ollama_base_url=settings.ollama__base_url,
        )

    def apply(self, overrides: dict[str, Any]) -> None:
        """Apply a validated subset of overrides in place (unknown keys ignored)."""
        for key, value in overrides.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
