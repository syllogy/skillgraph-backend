"""
Skill Cache Manager - Smart caching of skill results across conversation

Caches skill results in conversation.skill_cache (JSONB) to avoid redundant
expensive API calls. Utility LLM decides when to re-execute vs use cached data.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import logging
from typing import Optional, Dict, Any
from datetime import datetime, timedelta

from ..llm.base import BaseLLM

logger = logging.getLogger(__name__)


class SkillCacheManager:
    """
    Manages skill result caching across conversation.

    Features:
    - Store skill results with TTL
    - Utility LLM decides when to re-execute
    - Cache key generation
    - Expiration management
    """

    def __init__(self, utility_llm: BaseLLM):
        """
        Initialize cache manager.

        Args:
            utility_llm: Fast utility LLM for re-execution decisions
        """
        self.utility_llm = utility_llm

    async def get_cached_result(
        self,
        skill_name: str,
        query: str,
        skill_cache: Dict[str, Any],
        current_query: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached skill result if valid and relevant.

        Args:
            skill_name: Name of the skill
            query: Original query that produced cached result
            skill_cache: Conversation's skill_cache dict
            current_query: Current user query

        Returns:
            Cached result dict if valid, None if should re-execute
        """
        # Check if skill has cached results
        cache_key = self._generate_cache_key(skill_name, query)
        cached_entry = skill_cache.get(cache_key)

        if not cached_entry:
            logger.info(f"[SKILL_CACHE] No cached result for {skill_name}")
            return None

        # Check expiration
        expires_at_str = cached_entry.get("expires_at")
        if expires_at_str:
            expires_at = datetime.fromisoformat(expires_at_str)
            if datetime.utcnow() > expires_at:
                logger.info(f"[SKILL_CACHE] Cached result for {skill_name} expired")
                return None

        # Ask utility LLM if cached result is still relevant
        should_reuse = await self._should_reuse_cached_result(
            skill_name=skill_name,
            original_query=cached_entry.get("query", ""),
            current_query=current_query,
            cached_result=cached_entry.get("result", {})
        )

        if should_reuse:
            logger.info(f"[SKILL_CACHE] ✓ Reusing cached result for {skill_name}")
            return cached_entry.get("result")
        else:
            logger.info(f"[SKILL_CACHE] ✗ Cached result not relevant, will re-execute {skill_name}")
            return None

    async def store_result(
        self,
        skill_name: str,
        query: str,
        result: Dict[str, Any],
        skill_cache: Dict[str, Any],
        ttl_minutes: int = 15
    ) -> Dict[str, Any]:
        """
        Store skill result in cache.

        Args:
            skill_name: Name of the skill
            query: Query that produced this result
            result: Skill execution result
            skill_cache: Conversation's skill_cache dict (will be modified)
            ttl_minutes: Cache time-to-live in minutes

        Returns:
            Updated skill_cache dict
        """
        cache_key = self._generate_cache_key(skill_name, query)

        cached_at = datetime.utcnow()
        expires_at = cached_at + timedelta(minutes=ttl_minutes)

        skill_cache[cache_key] = {
            "skill_name": skill_name,
            "query": query,
            "result": result,
            "cached_at": cached_at.isoformat(),
            "expires_at": expires_at.isoformat(),
        }

        logger.info(f"[SKILL_CACHE] ✓ Cached result for {skill_name} (expires in {ttl_minutes} min)")

        return skill_cache

    async def _should_reuse_cached_result(
        self,
        skill_name: str,
        original_query: str,
        current_query: str,
        cached_result: Dict[str, Any]
    ) -> bool:
        """
        Use utility LLM to decide if cached result is still relevant.

        Args:
            skill_name: Name of the skill
            original_query: Query that produced cached result
            current_query: Current user query
            cached_result: The cached result

        Returns:
            True if should reuse cache, False if should re-execute
        """
        prompt = f"""Analyze if a cached skill result is still relevant for the current query.

Skill: {skill_name}
Original Query: "{original_query}"
Current Query: "{current_query}"

Cached Result Summary: {self._summarize_result(cached_result)}

Should we reuse the cached result, or re-execute the skill?

Guidelines:
- Reuse if queries are semantically similar and cached data is still relevant
- Re-execute if query has different intent, location, time constraints, or specific details
- Re-execute if current query asks for updates, fresh data, or "now"

Examples:

Original: "Find pen stores near me"
Current: "Tell me about Store A"
Decision: REUSE (asking about specific store from search results)

Original: "Find pen stores near me"
Current: "Find pen stores in New York"
Decision: RE-EXECUTE (different location)

Original: "Weather in Paris"
Current: "What's the weather in Paris now?"
Decision: RE-EXECUTE (asking for current/fresh data)

Respond with ONLY "REUSE" or "RE-EXECUTE":"""

        try:
            response = await self.utility_llm.generate(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=20
            )

            decision = response.content.strip().upper()

            if "REUSE" in decision:
                return True
            else:
                return False

        except Exception as e:
            logger.error(f"[SKILL_CACHE] Error in LLM decision: {e}")
            # Default to re-execute on error (safer)
            return False

    def _generate_cache_key(self, skill_name: str, query: str) -> str:
        """
        Generate cache key for skill result.

        Args:
            skill_name: Name of the skill
            query: Query that produced result

        Returns:
            Cache key string
        """
        # Simple key: skill_name + normalized query
        normalized_query = query.lower().strip()[:100]  # Limit length
        # Replace spaces with underscores for cleaner keys
        normalized_query = normalized_query.replace(" ", "_")
        return f"{skill_name}_{normalized_query}"

    def _summarize_result(self, result: Dict[str, Any], max_length: int = 200) -> str:
        """
        Create brief summary of result for LLM prompt.

        Args:
            result: Skill result dict
            max_length: Max summary length

        Returns:
            Summary string
        """
        # Get result type
        if "data" in result:
            data = result["data"]
            if isinstance(data, dict):
                # Show keys and sample values
                summary_parts = []
                for key, value in list(data.items())[:3]:  # First 3 keys
                    if isinstance(value, list):
                        summary_parts.append(f"{key}: [{len(value)} items]")
                    elif isinstance(value, dict):
                        summary_parts.append(f"{key}: {{...}}")
                    else:
                        summary_parts.append(f"{key}: {str(value)[:50]}")
                return ", ".join(summary_parts)
            elif isinstance(data, list):
                return f"List with {len(data)} items"
            else:
                return str(data)[:max_length]

        # Fallback: stringify result
        result_str = str(result)
        if len(result_str) > max_length:
            return result_str[:max_length] + "..."
        return result_str

    def clean_expired_cache(self, skill_cache: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove expired entries from cache.

        Args:
            skill_cache: Conversation's skill_cache dict

        Returns:
            Cleaned skill_cache dict
        """
        now = datetime.utcnow()
        cleaned_cache = {}

        for cache_key, cached_entry in skill_cache.items():
            expires_at_str = cached_entry.get("expires_at")
            if expires_at_str:
                expires_at = datetime.fromisoformat(expires_at_str)
                if now <= expires_at:
                    # Still valid
                    cleaned_cache[cache_key] = cached_entry
            else:
                # No expiration, keep it
                cleaned_cache[cache_key] = cached_entry

        removed_count = len(skill_cache) - len(cleaned_cache)
        if removed_count > 0:
            logger.info(f"[SKILL_CACHE] Cleaned {removed_count} expired entries")

        return cleaned_cache
