"""
Conversation Recall - Hybrid search over conversation history

Combines semantic search (pgvector) with keyword search for optimal recall.
Uses MessageIndexer for the underlying search operations.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import List, Dict, Any, Optional
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from ..llm.base import BaseLLM
from .indexer import MessageIndexer
from .keywords import KeywordEnricher


class ConversationRecall:
    """
    Retrieves relevant messages from conversation history.

    Search Modes:
    1. Semantic: Vector similarity search (best for conceptual queries)
    2. Keyword: Fast keyword matching (best for specific terms)
    3. Hybrid: Combines both (best overall performance)

    Features:
    - Multi-modal search (semantic + keyword)
    - Relevance scoring and ranking
    - Deduplication of results
    - Configurable search parameters
    """

    def __init__(
        self,
        db_session: AsyncSession,
        utility_llm: BaseLLM,
        embedding_llm: BaseLLM,
    ):
        """
        Initialize ConversationRecall.

        Args:
            db_session: Database session
            utility_llm: Utility LLM for keyword extraction
            embedding_llm: LLM for embeddings
        """
        self.db = db_session
        self.indexer = MessageIndexer(db_session, utility_llm, embedding_llm)
        self.keyword_enricher = KeywordEnricher(utility_llm)

    async def recall_semantic(
        self,
        conversation_id: UUID,
        query: str,
        limit: int = 5,
        similarity_threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search over conversation history.

        Uses vector similarity (pgvector cosine distance).
        Best for conceptual queries like "when did we discuss pricing?"

        Args:
            conversation_id: Conversation ID
            query: Search query
            limit: Max results
            similarity_threshold: Minimum similarity (0-1)

        Returns:
            Ranked list of relevant messages
        """
        results = await self.indexer.search_semantic(
            conversation_id=conversation_id,
            query=query,
            limit=limit,
            similarity_threshold=similarity_threshold,
        )

        return results

    async def recall_keyword(
        self,
        conversation_id: UUID,
        query: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Keyword search over conversation history.

        Extracts keywords from query and searches indexed messages.
        Best for specific term searches like "revenue" or "Q3 results".

        Args:
            conversation_id: Conversation ID
            query: Search query
            limit: Max results

        Returns:
            List of matching messages
        """
        # Extract keywords from query
        keywords = await self.keyword_enricher.extract_keywords(
            content=query,
            role="user",
            max_keywords=5,
        )

        if not keywords:
            return []

        # Search by keywords
        results = await self.indexer.search_keyword(
            conversation_id=conversation_id,
            keywords=keywords,
            limit=limit,
        )

        return results

    async def recall_hybrid(
        self,
        conversation_id: UUID,
        query: str,
        limit: int = 5,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
        similarity_threshold: float = 0.6,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining semantic and keyword approaches.

        Performs both searches and merges results with weighted scoring.
        This is the RECOMMENDED search mode for best results.

        Algorithm:
        1. Semantic search (vector similarity)
        2. Keyword search (term matching)
        3. Merge results with weighted scores
        4. Deduplicate and rank
        5. Return top N

        Args:
            conversation_id: Conversation ID
            query: Search query
            limit: Max results to return
            semantic_weight: Weight for semantic scores (0-1)
            keyword_weight: Weight for keyword scores (0-1)
            similarity_threshold: Minimum semantic similarity

        Returns:
            Ranked list of relevant messages with hybrid scores
        """
        # Run both searches in parallel (conceptually - could use asyncio.gather)
        semantic_results = await self.recall_semantic(
            conversation_id=conversation_id,
            query=query,
            limit=limit * 2,  # Get more candidates
            similarity_threshold=similarity_threshold,
        )

        keyword_results = await self.recall_keyword(
            conversation_id=conversation_id,
            query=query,
            limit=limit * 2,  # Get more candidates
        )

        # Merge and score results
        merged = self._merge_results(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

        # Sort by hybrid score
        merged.sort(key=lambda x: x["hybrid_score"], reverse=True)

        # Return top N
        return merged[:limit]

    async def recall_by_timeframe(
        self,
        conversation_id: UUID,
        query: str,
        hours_ago: Optional[int] = None,
        days_ago: Optional[int] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Recall messages from a specific timeframe.

        Useful for queries like "what did we discuss yesterday?"

        Args:
            conversation_id: Conversation ID
            query: Search query
            hours_ago: Search within last N hours
            days_ago: Search within last N days
            limit: Max results

        Returns:
            Time-filtered relevant messages
        """
        # Get hybrid results
        results = await self.recall_hybrid(
            conversation_id=conversation_id,
            query=query,
            limit=limit * 2,  # Get more candidates for filtering
        )

        # Filter by timeframe
        if hours_ago or days_ago:
            from datetime import datetime, timezone, timedelta

            now = datetime.now(timezone.utc)

            if hours_ago:
                cutoff = now - timedelta(hours=hours_ago)
            else:
                cutoff = now - timedelta(days=days_ago)

            results = [
                r for r in results
                if r.get("timestamp") and r["timestamp"] >= cutoff
            ]

        return results[:limit]

    def _merge_results(
        self,
        semantic_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        semantic_weight: float,
        keyword_weight: float,
    ) -> List[Dict[str, Any]]:
        """
        Merge semantic and keyword results with weighted scoring.

        Handles deduplication and score normalization.

        Args:
            semantic_results: Results from semantic search
            keyword_results: Results from keyword search
            semantic_weight: Weight for semantic scores
            keyword_weight: Weight for keyword scores

        Returns:
            Merged results with hybrid scores
        """
        # Index results by message_id
        results_map: Dict[UUID, Dict[str, Any]] = {}

        # Add semantic results
        for result in semantic_results:
            msg_id = result["message_id"]
            results_map[msg_id] = {
                **result,
                "semantic_score": result.get("similarity", 0.0),
                "keyword_score": 0.0,
            }

        # Add/update with keyword results
        for result in keyword_results:
            msg_id = result["message_id"]

            if msg_id in results_map:
                # Already have this message from semantic search
                # Give keyword score of 1.0 (it matched keywords)
                results_map[msg_id]["keyword_score"] = 1.0
            else:
                # New message from keyword search
                results_map[msg_id] = {
                    **result,
                    "semantic_score": 0.0,
                    "keyword_score": 1.0,
                }

        # Calculate hybrid scores
        for msg_id, result in results_map.items():
            hybrid_score = (
                result["semantic_score"] * semantic_weight +
                result["keyword_score"] * keyword_weight
            )
            result["hybrid_score"] = hybrid_score

        return list(results_map.values())

    async def recall_similar_conversations(
        self,
        conversation_id: UUID,
        current_message: str,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Find similar past conversations based on current message.

        Useful for "have we discussed this before?" queries.

        Args:
            conversation_id: Current conversation ID
            current_message: Current message content
            limit: Max similar messages to return

        Returns:
            Similar messages from past conversations
        """
        # Use semantic search
        results = await self.indexer.search_semantic(
            conversation_id=conversation_id,
            query=current_message,
            limit=limit,
            similarity_threshold=0.75,  # Higher threshold for "similar"
        )

        return results
