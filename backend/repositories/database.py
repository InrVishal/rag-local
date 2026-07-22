"""Async database engine and unit-of-work session management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from core.logging import get_logger
from models.db import Base

log = get_logger("db")


class Database:
    """Owns the async engine and hands out transactional sessions.

    Each :meth:`session` is a unit of work: it commits on success and rolls back on any
    exception, so repositories don't manage transactions themselves.
    """

    def __init__(self, url: str, *, echo: bool = False) -> None:
        self._engine = create_async_engine(url, echo=echo, future=True)
        self._factory = async_sessionmaker(self._engine, expire_on_commit=False)

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self._factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def create_all(self) -> None:
        """Create tables if they don't exist (simple bootstrap; migrations are future work)."""
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await self._ensure_columns(conn)
        log.info("db.ready")

    async def _ensure_columns(self, conn) -> None:
        """Add columns introduced after a DB was first created.

        ``create_all`` only creates missing *tables*, never alters existing ones, so a
        database created before a new column was added would lack it. We additively
        ``ALTER TABLE`` on SQLite for the few nullable columns we've introduced. Safe to
        run every startup: we skip any column that already exists.
        """
        if not self._engine.url.get_backend_name().startswith("sqlite"):
            return
        added_columns = {"documents": {"content_hash": "VARCHAR(64)"}}
        for table, columns in added_columns.items():
            existing = {
                row[1]
                for row in (await conn.execute(text(f"PRAGMA table_info({table})"))).fetchall()
            }
            for name, ddl in columns.items():
                if name not in existing:
                    await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
                    await conn.execute(
                        text(
                            f"CREATE INDEX IF NOT EXISTS ix_{table}_{name} "
                            f"ON {table} ({name})"
                        )
                    )
                    log.info("db.column_added", table=table, column=name)

    async def dispose(self) -> None:
        await self._engine.dispose()
