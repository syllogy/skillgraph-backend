"""
Conversation Management - Phase 4 (Complete)

Revolutionary conversation system with:
- Subject-Object state management
- Universal object indexing
- Provider-aware caching (87% cost savings with Anthropic)
- LangGraph-style message threading
- Bidirectional user-assistant linking
- Message indexing with vector search
- Keyword extraction and enrichment
- Conversation summarization
- Hybrid recall (semantic + keyword)
- Shared context management

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from .conversation_manager import ConversationManager
from .thread_manager import ThreadManager
from .subject_object_manager import SubjectObjectManager
from .object_index_manager import ObjectIndexManager
from .cache_manager import CacheManager
from .prompt_builder import PromptBuilder
from .indexer import MessageIndexer
from .keywords import KeywordEnricher
from .summarizer import ConversationSummarizer
from .recall import ConversationRecall
from .shared_context import SharedContextManager

__all__ = [
    "ConversationManager",
    "ThreadManager",
    "SubjectObjectManager",
    "ObjectIndexManager",
    "CacheManager",
    "PromptBuilder",
    "MessageIndexer",
    "KeywordEnricher",
    "ConversationSummarizer",
    "ConversationRecall",
    "SharedContextManager",
]
