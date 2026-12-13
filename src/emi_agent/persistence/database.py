"""Async database engine/session lifecycle with bounded local resource use."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from ..config import Settings


class Database:
    def __init__(self, database_url: str) -> None:
        if not database_url.startswith("postgresql+asyncpg://"):
            raise ValueError("DATABASE_URL must use postgresql+asyncpg://")
        self.engine = create_async_engine(
            database_url,
            pool_size=5,
            max_overflow=3,
            pool_timeout=2,
            pool_recycle=1800,
            pool_pre_ping=True,
            connect_args={"timeout": 3, "command_timeout": 8},
        )
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False, class_=AsyncSession)

    @classmethod
    def from_settings(cls, settings: Settings) -> Database:
        if settings.database_url is None or not settings.database_url.get_secret_value():
            raise ValueError("DATABASE_URL is required for PostgreSQL persistence")
        return cls(settings.database_url.get_secret_value())

    async def close(self) -> None:
        await self.engine.dispose()
