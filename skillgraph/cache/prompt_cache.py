"""
Prompt Cache - Caches skill and tool definitions for agent initialization

Caches skill definitions, tool signatures, and system prompts to reduce
repeated prompt construction costs. Supports cache warming on agent init.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Dict, List, Any, Optional
import hashlib
import json

from ..database.redis_manager import RedisManager


class PromptCache:
    """
    Caches prompt components for fast agent initialization.

    Caches:
    - Skill definitions (name, description, use_cases)
    - Tool signatures (for skill execution)
    - System prompts
    - Skill embeddings

    Features:
    - Cache warming on agent init
    - Invalidation on skill/tool updates
    - TTL-based expiration
    - Cache hit rate monitoring
    """

    # Default TTL: 1 hour (skills don't change frequently)
    DEFAULT_TTL = 3600

    # Cache key prefixes
    SKILL_DEF_PREFIX = "prompt_cache:skill_def:"
    TOOL_SIG_PREFIX = "prompt_cache:tool_sig:"
    SYSTEM_PROMPT_PREFIX = "prompt_cache:system_prompt:"
    SKILL_EMBEDDING_PREFIX = "prompt_cache:skill_embedding:"
    CACHE_STATS_KEY = "prompt_cache:stats"

    def __init__(self, redis_manager: RedisManager):
        """
        Initialize PromptCache.

        Args:
            redis_manager: Redis connection manager
        """
        self.redis = redis_manager
        self._cache_hits = 0
        self._cache_misses = 0

    async def warm_cache(
        self,
        skills: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        Warm cache with skill/tool definitions on agent initialization.

        Pre-loads all skill and tool definitions into cache.
        Should be called once during agent startup.

        Args:
            skills: List of skill definitions
            tools: List of tool definitions
            system_prompt: Optional system prompt to cache

        Returns:
            Dict with cache warming stats
        """
        stats = {
            "skills_cached": 0,
            "tools_cached": 0,
            "system_prompt_cached": 0,
        }

        # Cache skill definitions
        for skill in skills:
            await self.cache_skill_definition(
                skill_id=skill["id"],
                definition=skill,
                ttl=self.DEFAULT_TTL,
            )
            stats["skills_cached"] += 1

        # Cache tool signatures
        for tool in tools:
            await self.cache_tool_signature(
                tool_id=tool["id"],
                signature=tool,
                ttl=self.DEFAULT_TTL,
            )
            stats["tools_cached"] += 1

        # Cache system prompt
        if system_prompt:
            await self.cache_system_prompt(
                prompt=system_prompt,
                ttl=self.DEFAULT_TTL * 24,  # 24 hours (rarely changes)
            )
            stats["system_prompt_cached"] = 1

        return stats

    async def cache_skill_definition(
        self,
        skill_id: str,
        definition: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache a skill definition.

        Args:
            skill_id: Unique skill ID
            definition: Skill definition dict
            ttl: Time-to-live in seconds
        """
        key = f"{self.SKILL_DEF_PREFIX}{skill_id}"
        await self.redis.set_json(key, definition, ttl or self.DEFAULT_TTL)

    async def get_skill_definition(
        self,
        skill_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached skill definition.

        Args:
            skill_id: Skill ID

        Returns:
            Skill definition or None if not cached
        """
        key = f"{self.SKILL_DEF_PREFIX}{skill_id}"
        definition = await self.redis.get_json(key)

        if definition:
            self._cache_hits += 1
        else:
            self._cache_misses += 1

        return definition

    async def cache_tool_signature(
        self,
        tool_id: str,
        signature: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache a tool signature.

        Args:
            tool_id: Unique tool ID
            signature: Tool signature dict (name, params, description)
            ttl: Time-to-live in seconds
        """
        key = f"{self.TOOL_SIG_PREFIX}{tool_id}"
        await self.redis.set_json(key, signature, ttl or self.DEFAULT_TTL)

    async def get_tool_signature(
        self,
        tool_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached tool signature.

        Args:
            tool_id: Tool ID

        Returns:
            Tool signature or None if not cached
        """
        key = f"{self.TOOL_SIG_PREFIX}{tool_id}"
        signature = await self.redis.get_json(key)

        if signature:
            self._cache_hits += 1
        else:
            self._cache_misses += 1

        return signature

    async def cache_system_prompt(
        self,
        prompt: str,
        prompt_hash: Optional[str] = None,
        ttl: Optional[int] = None,
    ) -> str:
        """
        Cache system prompt.

        Args:
            prompt: System prompt text
            prompt_hash: Optional hash (auto-generated if not provided)
            ttl: Time-to-live in seconds

        Returns:
            Prompt hash (for versioning)
        """
        if not prompt_hash:
            prompt_hash = self._hash_prompt(prompt)

        key = f"{self.SYSTEM_PROMPT_PREFIX}{prompt_hash}"
        await self.redis.set(key, prompt, ttl or (self.DEFAULT_TTL * 24))

        return prompt_hash

    async def get_system_prompt(
        self,
        prompt_hash: str,
    ) -> Optional[str]:
        """
        Get cached system prompt by hash.

        Args:
            prompt_hash: Prompt hash

        Returns:
            System prompt or None if not cached
        """
        key = f"{self.SYSTEM_PROMPT_PREFIX}{prompt_hash}"
        prompt = await self.redis.get(key)

        if prompt:
            self._cache_hits += 1
        else:
            self._cache_misses += 1

        return prompt

    async def cache_skill_embedding(
        self,
        skill_id: str,
        embedding: List[float],
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache skill embedding for semantic search.

        Args:
            skill_id: Skill ID
            embedding: Embedding vector
            ttl: Time-to-live in seconds
        """
        key = f"{self.SKILL_EMBEDDING_PREFIX}{skill_id}"
        # Store as JSON array
        await self.redis.set_json(key, embedding, ttl or (self.DEFAULT_TTL * 24))

    async def get_skill_embedding(
        self,
        skill_id: str,
    ) -> Optional[List[float]]:
        """
        Get cached skill embedding.

        Args:
            skill_id: Skill ID

        Returns:
            Embedding vector or None if not cached
        """
        key = f"{self.SKILL_EMBEDDING_PREFIX}{skill_id}"
        embedding = await self.redis.get_json(key)

        if embedding:
            self._cache_hits += 1
        else:
            self._cache_misses += 1

        return embedding

    async def invalidate_skill(self, skill_id: str) -> None:
        """
        Invalidate cached skill definition and embedding.

        Call this when a skill is updated.

        Args:
            skill_id: Skill ID
        """
        await self.redis.delete(f"{self.SKILL_DEF_PREFIX}{skill_id}")
        await self.redis.delete(f"{self.SKILL_EMBEDDING_PREFIX}{skill_id}")

    async def invalidate_tool(self, tool_id: str) -> None:
        """
        Invalidate cached tool signature.

        Call this when a tool is updated.

        Args:
            tool_id: Tool ID
        """
        await self.redis.delete(f"{self.TOOL_SIG_PREFIX}{tool_id}")

    async def invalidate_all(self) -> int:
        """
        Invalidate entire prompt cache.

        Call this after major skill/tool registry changes.

        Returns:
            Number of keys invalidated
        """
        patterns = [
            f"{self.SKILL_DEF_PREFIX}*",
            f"{self.TOOL_SIG_PREFIX}*",
            f"{self.SYSTEM_PROMPT_PREFIX}*",
            f"{self.SKILL_EMBEDDING_PREFIX}*",
        ]

        total_deleted = 0
        for pattern in patterns:
            total_deleted += await self.redis.delete_pattern(pattern)

        return total_deleted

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

    async def persist_cache_stats(self) -> None:
        """
        Persist cache statistics to Redis.

        Call this periodically to track cache performance over time.
        """
        stats = await self.get_cache_stats()
        await self.redis.set_json(self.CACHE_STATS_KEY, stats, ttl=86400)  # 24 hours

    def _hash_prompt(self, prompt: str) -> str:
        """
        Generate hash for prompt versioning.

        Args:
            prompt: Prompt text

        Returns:
            MD5 hash (first 16 chars)
        """
        return hashlib.md5(prompt.encode()).hexdigest()[:16]

    def reset_stats(self) -> None:
        """Reset cache statistics counters."""
        self._cache_hits = 0
        self._cache_misses = 0
