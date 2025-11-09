"""
Database module for skillgraph.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from .connection import DatabaseManager, db_manager
from .models import (
    Base,
    Conversation,
    Message,
    ConversationState,
    ConversationCacheState,
    CacheAnalytics,
    ObjectIndex,
    ConversationSummary,
    Skill,
    SkillLearning,
    SkillExecution,
    ReflexionStat,
)
from .redis_manager import RedisManager, redis_manager

__all__ = [
    # Managers
    "DatabaseManager",
    "db_manager",
    "RedisManager",
    "redis_manager",
    # Models
    "Base",
    "Conversation",
    "Message",
    "ConversationState",
    "ConversationCacheState",
    "CacheAnalytics",
    "ObjectIndex",
    "ConversationSummary",
    "Skill",
    "SkillLearning",
    "SkillExecution",
    "ReflexionStat",
]
