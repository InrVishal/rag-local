"""Settings service: merges persisted user overrides onto the live runtime config.

Validates and persists the subset of settings exposed on the Settings page. Values are
applied to the shared :class:`RuntimeConfig` so services pick them up immediately (except
fields flagged in ``REQUIRES_RESTART``).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from config.runtime import REQUIRES_RESTART, RuntimeConfig
from core.exceptions import ValidationError
from core.logging import get_logger
from repositories.settings import SettingsRepository

log = get_logger("settings")


class SettingsUpdate(BaseModel):
    """Validated, all-optional patch of user-editable settings."""

    llm_model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=16, le=32768)
    top_k: int | None = Field(default=None, ge=1, le=50)
    fetch_k: int | None = Field(default=None, ge=1, le=200)
    chunk_size: int | None = Field(default=None, ge=100, le=8000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=2000)
    embedding_model: str | None = None
    ollama_base_url: str | None = None

    def non_null(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class SettingsService:
    def __init__(self, repository: SettingsRepository, runtime: RuntimeConfig) -> None:
        self._repo = repository
        self._runtime = runtime

    async def load(self) -> None:
        """Apply any persisted overrides to the runtime config at startup."""
        overrides = await self._repo.get_overrides()
        if overrides:
            self._runtime.apply(overrides)
            log.info("settings.loaded", overrides=sorted(overrides.keys()))

    def current(self) -> dict[str, Any]:
        values = self._runtime.to_dict()
        return {"values": values, "requires_restart": REQUIRES_RESTART}

    async def update(self, patch: SettingsUpdate) -> dict[str, Any]:
        changes = patch.non_null()
        if not changes:
            raise ValidationError("No settings provided to update.")
        if (
            changes.get("chunk_overlap") is not None
            and changes.get("chunk_size") is not None
            and changes["chunk_overlap"] >= changes["chunk_size"]
        ):
            raise ValidationError("chunk_overlap must be smaller than chunk_size.")

        merged = {**(await self._repo.get_overrides()), **changes}
        await self._repo.replace_overrides(merged)
        self._runtime.apply(changes)
        log.info("settings.applied", changed=sorted(changes.keys()))
        return self.current()
