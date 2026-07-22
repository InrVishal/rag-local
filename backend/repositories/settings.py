"""Runtime settings repository (single-row JSON store of user overrides)."""

from __future__ import annotations

from typing import Any

from core.logging import get_logger
from models.db import RuntimeSettingsORM
from repositories.database import Database

log = get_logger("repo.settings")

_SINGLETON_ID = 1


class SettingsRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def get_overrides(self) -> dict[str, Any]:
        async with self._db.session() as session:
            row = await session.get(RuntimeSettingsORM, _SINGLETON_ID)
            return dict(row.data) if row and row.data else {}

    async def replace_overrides(self, data: dict[str, Any]) -> dict[str, Any]:
        async with self._db.session() as session:
            row = await session.get(RuntimeSettingsORM, _SINGLETON_ID)
            if row is None:
                row = RuntimeSettingsORM(id=_SINGLETON_ID, data=data)
                session.add(row)
            else:
                row.data = data
            await session.flush()
            log.info("settings.updated", keys=sorted(data.keys()))
            return dict(data)
