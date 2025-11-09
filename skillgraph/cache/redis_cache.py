"""
Redis Cache - Caches conversations and messages for fast retrieval

Uses Redis for high-performance caching of conversation data, reducing
database queries and improving response times.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Dict, List, Any, Optional
from uuid import UUID
from datetime import datetime

from ..database.redis_manager import RedisManager


def _serialize_for_cache(data: Any) -> Any:
    """
    Convert non-JSON-serializable types to JSON-serializable format.

    Handles:
    - UUID → str
    - datetime → ISO format string
    - dict → recursively serialize values
    - list → recursively serialize items
    """
    if isinstance(data, UUID):
        return str(data)
    elif isinstance(data, datetime):
        return data.isoformat()
    elif isinstance(data, dict):
        return {k: _serialize_for_cache(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_serialize_for_cache(item) for item in data]
    else:
        return data


class RedisConversationCache:
    """
    Redis-based caching for conversations and messages.

    Features:
    - Conversation metadata caching
    - Recent messages caching
    - Conversation state caching
    - TTL-based expiration
    - Automatic invalidation
    - Cache warming

    TTL Strategy:
    - Conversation metadata: 1 hour (rarely changes)
    - Recent messages: 5 minutes (actively updated)
    - Conversation state: 5 minutes (Subject-Object state)
    """

    # Cache TTLs (in seconds)
    CONVERSATION_TTL = 3600  # 1 hour
    MESSAGES_TTL = 300  # 5 minutes
    STATE_TTL = 300  # 5 minutes

    # Cache key prefixes
    CONVERSATION_PREFIX = "conv:"
    MESSAGES_PREFIX = "conv:messages:"
    STATE_PREFIX = "conv:state:"
    RECENT_CONVERSATIONS_PREFIX = "user:recent_convs:"

    def __init__(self, redis_manager: RedisManager):
        """
        Initialize RedisConversationCache.

        Args:
            redis_manager: Redis connection manager
        """
        self.redis = redis_manager

    async def cache_conversation(
        self,
        conversation_id: UUID,
        conversation_data: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache conversation metadata.

        Args:
            conversation_id: Conversation ID
            conversation_data: Conversation dict (id, user_id, title, created_at, etc.)
            ttl: Time-to-live in seconds
        """
        key = f"{self.CONVERSATION_PREFIX}{conversation_id}"
        # Serialize UUIDs and datetimes to JSON-compatible format
        serialized_data = _serialize_for_cache(conversation_data)
        await self.redis.set_json(key, serialized_data, ttl or self.CONVERSATION_TTL)

    async def get_conversation(
        self,
        conversation_id: UUID,
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached conversation metadata.

        Args:
            conversation_id: Conversation ID

        Returns:
            Conversation dict or None if not cached
        """
        key = f"{self.CONVERSATION_PREFIX}{conversation_id}"
        return await self.redis.get_json(key)

    async def cache_messages(
        self,
        conversation_id: UUID,
        messages: List[Dict[str, Any]],
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache recent messages for a conversation.

        Typically caches last 5-10 messages for quick retrieval.

        Args:
            conversation_id: Conversation ID
            messages: List of message dicts
            ttl: Time-to-live in seconds
        """
        key = f"{self.MESSAGES_PREFIX}{conversation_id}"
        # Serialize UUIDs and datetimes to JSON-compatible format
        serialized_messages = _serialize_for_cache(messages)
        await self.redis.set_json(key, serialized_messages, ttl or self.MESSAGES_TTL)

    async def get_messages(
        self,
        conversation_id: UUID,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get cached messages for a conversation.

        Args:
            conversation_id: Conversation ID

        Returns:
            List of message dicts or None if not cached
        """
        key = f"{self.MESSAGES_PREFIX}{conversation_id}"
        return await self.redis.get_json(key)

    async def append_message(
        self,
        conversation_id: UUID,
        message: Dict[str, Any],
        max_messages: int = 10,
    ) -> None:
        """
        Append a new message to cached messages.

        Maintains a sliding window of recent messages.
        If cache doesn't exist, this is a no-op (will be cached on next retrieval).

        Args:
            conversation_id: Conversation ID
            message: Message dict to append
            max_messages: Maximum messages to keep in cache
        """
        messages = await self.get_messages(conversation_id)

        if messages is not None:
            # Append new message
            messages.append(message)

            # Keep only last N messages
            if len(messages) > max_messages:
                messages = messages[-max_messages:]

            # Re-cache
            await self.cache_messages(conversation_id, messages)

    async def cache_conversation_state(
        self,
        conversation_id: UUID,
        state_data: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache conversation state (Subject-Object memory).

        Args:
            conversation_id: Conversation ID
            state_data: State dict (subject, current_object, object_history)
            ttl: Time-to-live in seconds
        """
        key = f"{self.STATE_PREFIX}{conversation_id}"
        # Serialize UUIDs and datetimes to JSON-compatible format
        serialized_state = _serialize_for_cache(state_data)
        await self.redis.set_json(key, serialized_state, ttl or self.STATE_TTL)

    async def get_conversation_state(
        self,
        conversation_id: UUID,
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached conversation state.

        Args:
            conversation_id: Conversation ID

        Returns:
            State dict or None if not cached
        """
        key = f"{self.STATE_PREFIX}{conversation_id}"
        return await self.redis.get_json(key)

    async def cache_recent_conversations(
        self,
        user_id: str,
        conversation_ids: List[UUID],
        ttl: Optional[int] = None,
    ) -> None:
        """
        Cache list of recent conversations for a user.

        Useful for quick "list user conversations" queries.

        Args:
            user_id: User ID
            conversation_ids: List of conversation IDs
            ttl: Time-to-live in seconds
        """
        key = f"{self.RECENT_CONVERSATIONS_PREFIX}{user_id}"
        # Convert UUIDs to strings for JSON serialization
        conv_ids_str = [str(cid) for cid in conversation_ids]
        await self.redis.set_json(key, conv_ids_str, ttl or self.CONVERSATION_TTL)

    async def get_recent_conversations(
        self,
        user_id: str,
    ) -> Optional[List[str]]:
        """
        Get cached list of recent conversations for a user.

        Args:
            user_id: User ID

        Returns:
            List of conversation ID strings or None if not cached
        """
        key = f"{self.RECENT_CONVERSATIONS_PREFIX}{user_id}"
        return await self.redis.get_json(key)

    async def invalidate_conversation(
        self,
        conversation_id: UUID,
    ) -> None:
        """
        Invalidate all cached data for a conversation.

        Call this when conversation is updated or deleted.

        Args:
            conversation_id: Conversation ID
        """
        # Delete all related keys
        await self.redis.delete(f"{self.CONVERSATION_PREFIX}{conversation_id}")
        await self.redis.delete(f"{self.MESSAGES_PREFIX}{conversation_id}")
        await self.redis.delete(f"{self.STATE_PREFIX}{conversation_id}")

    async def invalidate_user_conversations(
        self,
        user_id: str,
    ) -> None:
        """
        Invalidate cached list of user's recent conversations.

        Call this when user creates/deletes a conversation.

        Args:
            user_id: User ID
        """
        await self.redis.delete(f"{self.RECENT_CONVERSATIONS_PREFIX}{user_id}")

    async def warm_conversation_cache(
        self,
        conversation_id: UUID,
        conversation_data: Dict[str, Any],
        messages: List[Dict[str, Any]],
        state_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Warm cache for a conversation (pre-load all data).

        Useful when loading a conversation from DB - cache it immediately.

        Args:
            conversation_id: Conversation ID
            conversation_data: Conversation metadata
            messages: Recent messages
            state_data: Optional conversation state
        """
        # Cache conversation metadata
        await self.cache_conversation(conversation_id, conversation_data)

        # Cache messages
        await self.cache_messages(conversation_id, messages)

        # Cache state if provided
        if state_data:
            await self.cache_conversation_state(conversation_id, state_data)

    async def get_cache_key_count(self) -> Dict[str, int]:
        """
        Get count of cached keys by type.

        Useful for monitoring cache usage.

        Returns:
            Dict with key counts
        """
        patterns = {
            "conversations": f"{self.CONVERSATION_PREFIX}*",
            "messages": f"{self.MESSAGES_PREFIX}*",
            "states": f"{self.STATE_PREFIX}*",
            "recent_lists": f"{self.RECENT_CONVERSATIONS_PREFIX}*",
        }

        counts = {}
        for name, pattern in patterns.items():
            keys = await self.redis._client.keys(pattern) if self.redis._client else []
            counts[name] = len(keys)

        return counts

    async def cleanup_expired_keys(self) -> int:
        """
        Cleanup expired keys (manual expiration).

        Redis handles TTL automatically, but this can be used for
        additional cleanup logic if needed.

        Returns:
            Number of keys cleaned up
        """
        # Redis handles TTL automatically via EXPIRE
        # This is here for potential custom cleanup logic
        # For now, it's a no-op
        return 0


# Helper functions for common caching patterns

async def cache_conversation_with_messages(
    cache: RedisConversationCache,
    conversation_id: UUID,
    conversation_data: Dict[str, Any],
    messages: List[Dict[str, Any]],
    state_data: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Helper: Cache conversation with messages in one call.

    Args:
        cache: RedisConversationCache instance
        conversation_id: Conversation ID
        conversation_data: Conversation metadata
        messages: Recent messages
        state_data: Optional state
    """
    await cache.warm_conversation_cache(
        conversation_id=conversation_id,
        conversation_data=conversation_data,
        messages=messages,
        state_data=state_data,
    )


async def get_or_cache_conversation(
    cache: RedisConversationCache,
    conversation_id: UUID,
    fetch_fn: callable,
) -> Dict[str, Any]:
    """
    Helper: Get from cache or fetch and cache.

    Args:
        cache: RedisConversationCache instance
        conversation_id: Conversation ID
        fetch_fn: Async function to fetch from DB if not cached

    Returns:
        Conversation data
    """
    # Try cache first
    cached = await cache.get_conversation(conversation_id)

    if cached:
        return cached

    # Fetch from DB
    data = await fetch_fn()

    # Cache it
    if data:
        await cache.cache_conversation(conversation_id, data)

    return data
