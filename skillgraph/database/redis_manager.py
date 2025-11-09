"""
Redis connection manager for caching.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

import json
import os
from typing import Any, Optional

import redis.asyncio as aioredis
from redis.asyncio import Redis


class RedisManager:
    """
    Redis connection manager for caching operations.

    Manages Redis connections with connection pooling for high-performance
    caching of conversations, embeddings, and other frequently accessed data.
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        max_connections: int = 50,
        decode_responses: bool = True,
    ) -> None:
        """
        Initialize Redis manager.

        Args:
            redis_url: Redis connection URL (defaults to env var)
            max_connections: Maximum number of connections in pool
            decode_responses: Whether to decode byte responses to strings
        """
        self.redis_url = redis_url or os.getenv(
            "REDIS_URL",
            "redis://localhost:6379/0"
        )
        self.max_connections = max_connections
        self.decode_responses = decode_responses

        self._client: Optional[Redis] = None
        self._pool: Optional[aioredis.ConnectionPool] = None

    async def connect(self) -> None:
        """Initialize Redis connection pool."""
        self._pool = aioredis.ConnectionPool.from_url(
            self.redis_url,
            max_connections=self.max_connections,
            decode_responses=self.decode_responses,
        )
        self._client = aioredis.Redis(connection_pool=self._pool)

    async def disconnect(self) -> None:
        """Close Redis connections."""
        if self._client:
            await self._client.close()
            self._client = None

        if self._pool:
            await self._pool.disconnect()
            self._pool = None

    async def get(self, key: str) -> Optional[str]:
        """
        Get value from Redis.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found

        Raises:
            RuntimeError: If Redis is not connected
        """
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")

        return await self._client.get(key)

    async def set(
        self,
        key: str,
        value: str,
        ttl: Optional[int] = None
    ) -> None:
        """
        Set value in Redis.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (None = no expiration)

        Raises:
            RuntimeError: If Redis is not connected
        """
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")

        if ttl:
            await self._client.setex(key, ttl, value)
        else:
            await self._client.set(key, value)

    async def get_json(self, key: str) -> Optional[Any]:
        """
        Get JSON value from Redis.

        Args:
            key: Cache key

        Returns:
            Deserialized JSON value or None

        Raises:
            RuntimeError: If Redis is not connected
        """
        value = await self.get(key)
        if value is None:
            return None
        return json.loads(value)

    async def set_json(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None
    ) -> None:
        """
        Set JSON value in Redis.

        Args:
            key: Cache key
            value: Value to serialize and cache
            ttl: Time-to-live in seconds

        Raises:
            RuntimeError: If Redis is not connected
        """
        json_value = json.dumps(value)
        await self.set(key, json_value, ttl)

    async def delete(self, key: str) -> None:
        """
        Delete key from Redis.

        Args:
            key: Cache key to delete

        Raises:
            RuntimeError: If Redis is not connected
        """
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")

        await self._client.delete(key)

    async def delete_pattern(self, pattern: str) -> int:
        """
        Delete all keys matching pattern.

        Args:
            pattern: Key pattern (e.g., "conversation:*")

        Returns:
            Number of keys deleted

        Raises:
            RuntimeError: If Redis is not connected
        """
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")

        keys = await self._client.keys(pattern)
        if keys:
            return await self._client.delete(*keys)
        return 0

    async def exists(self, key: str) -> bool:
        """
        Check if key exists in Redis.

        Args:
            key: Cache key

        Returns:
            True if key exists, False otherwise

        Raises:
            RuntimeError: If Redis is not connected
        """
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")

        return await self._client.exists(key) > 0

    async def expire(self, key: str, ttl: int) -> None:
        """
        Set expiration time for key.

        Args:
            key: Cache key
            ttl: Time-to-live in seconds

        Raises:
            RuntimeError: If Redis is not connected
        """
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")

        await self._client.expire(key, ttl)

    async def increment(self, key: str, amount: int = 1) -> int:
        """
        Increment integer value.

        Args:
            key: Cache key
            amount: Amount to increment by

        Returns:
            New value after increment

        Raises:
            RuntimeError: If Redis is not connected
        """
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")

        return await self._client.incrby(key, amount)

    async def health_check(self) -> bool:
        """
        Check Redis connection health.

        Returns:
            True if Redis is healthy, False otherwise
        """
        try:
            if not self._client:
                return False

            await self._client.ping()
            return True
        except Exception:
            return False

    @property
    def is_connected(self) -> bool:
        """Check if Redis is connected."""
        return self._client is not None


# Global Redis manager instance
redis_manager = RedisManager()
