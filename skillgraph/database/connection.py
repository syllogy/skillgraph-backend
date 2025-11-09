"""
Database connection manager with asyncpg pooling.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import os
from typing import Optional

import asyncpg
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

# Load environment variables from .env file
load_dotenv()


class DatabaseManager:
    """
    Database connection manager with connection pooling.

    Manages PostgreSQL connections using asyncpg with connection pooling
    for high performance async database operations.
    """

    def __init__(
        self,
        database_url: Optional[str] = None,
        pool_min_size: int = 10,
        pool_max_size: int = 20,
        pool_max_queries: int = 50000,
        pool_max_inactive_connection_lifetime: float = 300.0,
    ) -> None:
        """
        Initialize database manager.

        Args:
            database_url: PostgreSQL connection URL (defaults to env var)
            pool_min_size: Minimum pool size
            pool_max_size: Maximum pool size
            pool_max_queries: Max queries per connection before recycling
            pool_max_inactive_connection_lifetime: Max inactive time in seconds
        """
        self.database_url = database_url or os.getenv(
            "DATABASE_URL",
            "postgresql+asyncpg://postgres:postgres@localhost:5432/skillgraph"
        )
        self.pool_min_size = pool_min_size
        self.pool_max_size = pool_max_size
        self.pool_max_queries = pool_max_queries
        self.pool_max_inactive_connection_lifetime = pool_max_inactive_connection_lifetime

        self._engine: Optional[AsyncEngine] = None
        self._session_factory: Optional[sessionmaker] = None
        self._pool: Optional[asyncpg.Pool] = None

    async def connect(self) -> None:
        """
        Initialize database connections and connection pool.

        Creates both SQLAlchemy engine for ORM operations and
        asyncpg pool for raw SQL operations.
        """
        # Create SQLAlchemy async engine
        self._engine = create_async_engine(
            self.database_url,
            echo=False,
            pool_pre_ping=True,
            pool_size=self.pool_min_size,
            max_overflow=self.pool_max_size - self.pool_min_size,
        )

        # Create session factory
        self._session_factory = sessionmaker(
            self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

        # Create asyncpg connection pool for raw queries
        # Extract connection params from URL
        db_url_raw = self.database_url.replace("postgresql+asyncpg://", "postgresql://")
        self._pool = await asyncpg.create_pool(
            db_url_raw,
            min_size=self.pool_min_size,
            max_size=self.pool_max_size,
            max_queries=self.pool_max_queries,
            max_inactive_connection_lifetime=self.pool_max_inactive_connection_lifetime,
        )

    async def disconnect(self) -> None:
        """Close all database connections."""
        if self._pool:
            await self._pool.close()
            self._pool = None

        if self._engine:
            await self._engine.dispose()
            self._engine = None

        self._session_factory = None

    def get_session(self) -> AsyncSession:
        """
        Get a new database session.

        Returns:
            AsyncSession for ORM operations

        Raises:
            RuntimeError: If database is not connected
        """
        if not self._session_factory:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._session_factory()

    async def execute_raw(self, query: str, *args: object) -> list[asyncpg.Record]:
        """
        Execute raw SQL query using asyncpg pool.

        Args:
            query: SQL query string
            *args: Query parameters

        Returns:
            List of result records

        Raises:
            RuntimeError: If database pool is not initialized
        """
        if not self._pool:
            raise RuntimeError("Database pool not initialized. Call connect() first.")

        async with self._pool.acquire() as conn:
            return await conn.fetch(query, *args)

    async def execute_raw_one(self, query: str, *args: object) -> Optional[asyncpg.Record]:
        """
        Execute raw SQL query and return single result.

        Args:
            query: SQL query string
            *args: Query parameters

        Returns:
            Single result record or None

        Raises:
            RuntimeError: If database pool is not initialized
        """
        if not self._pool:
            raise RuntimeError("Database pool not initialized. Call connect() first.")

        async with self._pool.acquire() as conn:
            return await conn.fetchrow(query, *args)

    async def execute_raw_many(self, query: str, args_list: list[tuple]) -> None:
        """
        Execute raw SQL query with multiple parameter sets.

        Args:
            query: SQL query string
            args_list: List of parameter tuples

        Raises:
            RuntimeError: If database pool is not initialized
        """
        if not self._pool:
            raise RuntimeError("Database pool not initialized. Call connect() first.")

        async with self._pool.acquire() as conn:
            await conn.executemany(query, args_list)

    async def health_check(self) -> bool:
        """
        Check database connection health.

        Returns:
            True if database is healthy, False otherwise
        """
        try:
            if not self._pool:
                return False

            result = await self.execute_raw_one("SELECT 1")
            return result is not None
        except Exception:
            return False

    @property
    def is_connected(self) -> bool:
        """Check if database is connected."""
        return self._engine is not None and self._pool is not None


# Global database manager instance
db_manager = DatabaseManager()


# Helper functions for easy usage
async def get_db_session() -> AsyncSession:
    """
    Get a database session (auto-connects if needed).

    Returns:
        AsyncSession for database operations

    Usage:
        ```python
        session = await get_db_session()
        # Use session...
        await session.close()
        ```
    """
    if not db_manager.is_connected:
        await db_manager.connect()

    return db_manager.get_session()


async def init_database() -> None:
    """Initialize database connection pool."""
    await db_manager.connect()


async def close_database() -> None:
    """Close database connections."""
    await db_manager.disconnect()
