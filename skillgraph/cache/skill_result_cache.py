"""
Skill Result Cache - Caches skill execution results for repeated queries

Caches skill execution results based on query+parameters hash to avoid
re-executing expensive skills for identical queries.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Dict, Any, Optional
import hashlib
import json

from ..database.redis_manager import RedisManager


class SkillResultCache:
    """
    Redis-based caching for skill execution results.

    Features:
    - Query-based caching (hash of query + params)
    - TTL-based expiration
    - Skill-specific TTLs
    - Cache hit rate monitoring
    - Automatic invalidation

    TTL Strategy:
    - Default: 5 minutes (most skills)
    - Web search: 1 hour (search results change slowly)
    - Database queries: 2 minutes (data changes frequently)
    - Analytics: 10 minutes (aggregated data)
    """

    # Cache TTLs by skill type (in seconds)
    DEFAULT_TTL = 300  # 5 minutes
    SKILL_TTLS = {
        "web_search": 3600,  # 1 hour
        "database_query": 120,  # 2 minutes
        "analytics": 600,  # 10 minutes
        "ticket_booking": 0,  # Never cache interactive skills
    }

    # Cache key prefix
    SKILL_RESULT_PREFIX = "skill_result:"

    def __init__(self, redis_manager: RedisManager):
        """
        Initialize SkillResultCache.

        Args:
            redis_manager: Redis connection manager
        """
        self.redis = redis_manager
        self._cache_hits = 0
        self._cache_misses = 0

    def _generate_cache_key(
        self,
        skill_name: str,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> str:
        """
        Generate cache key from skill name, query, and params.

        Args:
            skill_name: Name of skill
            query: User query
            params: Optional skill parameters
            user_id: Optional user ID (for user-specific caching)

        Returns:
            Cache key string
        """
        # Create deterministic hash of query + params
        hash_input = {
            "skill": skill_name,
            "query": query,
            "params": params or {},
            "user_id": user_id or "",
        }

        # Sort keys for deterministic hashing
        hash_str = json.dumps(hash_input, sort_keys=True)
        cache_hash = hashlib.md5(hash_str.encode()).hexdigest()

        return f"{self.SKILL_RESULT_PREFIX}{skill_name}:{cache_hash}"

    async def get_cached_result(
        self,
        skill_name: str,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached skill result.

        Args:
            skill_name: Name of skill
            query: User query
            params: Optional skill parameters
            user_id: Optional user ID

        Returns:
            Cached result dict or None if not cached
        """
        key = self._generate_cache_key(skill_name, query, params, user_id)

        try:
            result = await self.redis.get_json(key)
            if result:
                self._cache_hits += 1
                return result
            else:
                self._cache_misses += 1
                return None
        except Exception:
            self._cache_misses += 1
            return None

    async def cache_result(
        self,
        skill_name: str,
        query: str,
        result: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache skill execution result.

        Args:
            skill_name: Name of skill
            query: User query
            result: Skill execution result
            params: Optional skill parameters
            user_id: Optional user ID
            ttl: Optional custom TTL (overrides default)
        """
        key = self._generate_cache_key(skill_name, query, params, user_id)

        # Determine TTL
        if ttl is None:
            ttl = self.SKILL_TTLS.get(skill_name, self.DEFAULT_TTL)

        # Don't cache if TTL is 0 (interactive skills)
        if ttl == 0:
            return

        try:
            await self.redis.set_json(key, result, ttl)
        except Exception:
            # Fail silently - caching is optional
            pass

    async def invalidate_skill(self, skill_name: str) -> int:
        """
        Invalidate all cached results for a skill.

        Useful when skill logic changes or data source updates.

        Args:
            skill_name: Name of skill

        Returns:
            Number of keys invalidated
        """
        pattern = f"{self.SKILL_RESULT_PREFIX}{skill_name}:*"
        return await self.redis.delete_pattern(pattern)

    async def invalidate_all(self) -> int:
        """
        Invalidate entire skill result cache.

        Returns:
            Number of keys invalidated
        """
        pattern = f"{self.SKILL_RESULT_PREFIX}*"
        return await self.redis.delete_pattern(pattern)

    async def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache performance statistics.

        Returns:
            Cache stats dict
        """
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_requests * 100) if total_requests > 0 else 0.0

        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "total_requests": total_requests,
            "hit_rate_percent": round(hit_rate, 2),
        }

    def reset_stats(self) -> None:
        """Reset cache statistics counters."""
        self._cache_hits = 0
        self._cache_misses = 0
