"""PostgreSQL access through asyncpg; vector queries intentionally use explicit SQL."""

from contextlib import asynccontextmanager
from typing import Any

import asyncpg

from documind.config import get_settings


class Database:
    def __init__(self, url: str | None = None):
        self.url = url or get_settings().database_url
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(self.url, min_size=1, max_size=10)

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def transaction(self):
        assert self._pool, "Database is not connected"
        async with self._pool.acquire() as connection, connection.transaction():
            yield connection

    async def fetch(self, query: str, *args: Any) -> list[asyncpg.Record]:
        assert self._pool, "Database is not connected"
        return await self._pool.fetch(query, *args)

    async def fetchrow(self, query: str, *args: Any) -> asyncpg.Record | None:
        assert self._pool, "Database is not connected"
        return await self._pool.fetchrow(query, *args)

    async def execute(self, query: str, *args: Any) -> str:
        assert self._pool, "Database is not connected"
        return await self._pool.execute(query, *args)


_db: Database | None = None


async def get_db() -> Database:
    global _db
    if _db is None:
        _db = Database()
    await _db.connect()
    return _db
