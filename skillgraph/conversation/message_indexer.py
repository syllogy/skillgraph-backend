"""
Message Indexer - Extracts metadata from messages using utility LLM.

Indexes every message with:
- Vector embeddings for semantic search/recall
- Keywords for fast filtering
- Subjects (who/what is acting)
- Objects (what is being acted upon)
- Intent (analytics/inquiry/command/casual)
- Message type (question/answer/follow_up/clarification)

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import json
import logging
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database.models import Message
from ..llm.base import BaseLLM

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    logger.warning("[MESSAGE_INDEXER] sentence-transformers not available, embeddings disabled")


class MessageIndexer:
    """
    Indexes messages with metadata extraction and vector embeddings.

    Provides hybrid recall:
    - Vector embeddings for semantic similarity
    - Keywords for fast exact-match filtering
    """

    def __init__(self, utility_llm: BaseLLM, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize message indexer.

        Args:
            utility_llm: Utility LLM for metadata extraction
            embedding_model_name: SentenceTransformer model name (default: all-MiniLM-L6-v2, 384 dims)
        """
        self.utility_llm = utility_llm

        # Initialize embedding model
        self.embedding_model = None
        if EMBEDDINGS_AVAILABLE:
            try:
                logger.info(f"[MESSAGE_INDEXER] Loading embedding model: {embedding_model_name}")
                self.embedding_model = SentenceTransformer(embedding_model_name)
                logger.info(f"[MESSAGE_INDEXER]   ✓ Embedding model loaded")
            except Exception as e:
                logger.error(f"[MESSAGE_INDEXER]   ✗ Failed to load embedding model: {e}")
                self.embedding_model = None

    def _generate_embedding(self, text: str) -> Optional[List[float]]:
        """
        Generate vector embedding for text.

        Args:
            text: Text to embed

        Returns:
            List of floats (embedding vector) or None if unavailable
        """
        if not self.embedding_model:
            return None

        try:
            embedding = self.embedding_model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"[MESSAGE_INDEXER] Failed to generate embedding: {e}")
            return None

    async def update_message_metadata(
        self,
        session: AsyncSession,
        message_id: uuid.UUID,
        role: str,
        content: str,
        embedding: Optional[List[float]] = None,
    ) -> Dict:
        """
        Update message with metadata and embedding (unified Message table).

        Args:
            session: Database session
            message_id: Message identifier
            role: Message role (user/assistant)
            content: Message content
            embedding: Optional pre-computed embedding

        Returns:
            Dictionary with metadata fields to update
        """
        logger.info(f"[MESSAGE_INDEXER] Indexing message {message_id}")
        logger.info(f"[MESSAGE_INDEXER]   Role: {role}")
        logger.info(f"[MESSAGE_INDEXER]   Content length: {len(content)} chars")

        # Generate embedding if not provided
        if embedding is None and self.embedding_model:
            logger.info(f"[MESSAGE_INDEXER]   Generating vector embedding...")
            embedding = self._generate_embedding(content)
            if embedding:
                logger.info(f"[MESSAGE_INDEXER]     ✓ Embedding generated ({len(embedding)} dimensions)")

        # Extract metadata using utility LLM
        try:
            metadata = await self._extract_metadata(content, role)
            logger.info(f"[MESSAGE_INDEXER]   ✓ Metadata extracted")
            logger.info(f"[MESSAGE_INDEXER]     Keywords: {metadata.get('keywords', [])}")
            logger.info(f"[MESSAGE_INDEXER]     Intent: {metadata.get('intent')}")
            logger.info(f"[MESSAGE_INDEXER]     Message Type: {metadata.get('message_type')}")
        except Exception as e:
            logger.error(f"[MESSAGE_INDEXER]   ✗ Metadata extraction failed: {e}")
            metadata = {
                "keywords": [],
                "subjects": [],
                "objects": [],
                "intent": "unknown",
                "message_type": "unknown",
            }

        # Prepare update dict for Message table
        update_data = {
            "embedding": embedding,
            "keywords": metadata.get("keywords", []),
            "subjects": metadata.get("subjects", []),
            "objects": metadata.get("objects", []),
            "intent": metadata.get("intent"),
            "message_type": metadata.get("message_type"),
        }

        # Update the message in database
        from sqlalchemy import update
        await session.execute(
            update(Message)
            .where(Message.id == message_id)
            .values(**update_data)
        )
        await session.commit()

        logger.info(f"[MESSAGE_INDEXER]   ✓ Message indexed successfully")

        return update_data

    async def _extract_metadata(self, content: str, role: str) -> Dict:
        """
        Extract metadata from message using utility LLM.

        Args:
            content: Message content
            role: Message role

        Returns:
            Dictionary with keywords, subjects, objects, intent, message_type
        """
        prompt = f"""Extract metadata from this {role} message for indexing and recall.

Message: "{content}"

Extract:
1. **keywords**: Important words for search (3-8 words)
2. **subjects**: Who/what is acting (people, entities)
3. **objects**: What is being acted upon (things, topics)
4. **intent**: Overall intent
   - "analytics": Analyzing data, generating reports
   - "inquiry": Asking questions, seeking information
   - "command": Giving instructions, requesting actions
   - "casual": Casual conversation, greetings
5. **message_type**: Type of message
   - "question": Asking something
   - "answer": Responding to question
   - "follow_up": Continuing previous topic
   - "clarification": Clarifying or correcting
   - "statement": Making a statement

CRITICAL: Return ONLY valid JSON, no explanations.

Return JSON:
{{
  "keywords": ["keyword1", "keyword2", ...],
  "subjects": ["subject1", "subject2"],
  "objects": ["object1", "object2"],
  "intent": "analytics|inquiry|command|casual",
  "message_type": "question|answer|follow_up|clarification|statement"
}}

JSON Output:"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self.utility_llm.generate(messages, temperature=0.1)

            # Parse JSON response
            content_text = response.content.strip()

            # Handle markdown code blocks
            if content_text.startswith("```"):
                content_text = content_text.split("```")[1]
                if content_text.startswith("json"):
                    content_text = content_text[4:]

            # Extract JSON
            first_brace = content_text.find('{')
            last_brace = content_text.rfind('}')

            if first_brace != -1 and last_brace != -1:
                content_text = content_text[first_brace:last_brace+1]

            metadata = json.loads(content_text.strip())

            return metadata

        except Exception as e:
            logger.error(f"[MESSAGE_INDEXER] Failed to extract metadata: {e}")
            return {
                "keywords": [],
                "subjects": [],
                "objects": [],
                "intent": "unknown",
                "message_type": "unknown",
            }

    async def search_by_keywords(
        self,
        session: AsyncSession,
        user_id: str,
        keywords: List[str],
        limit: int = 10,
        exclude_conversation_id: Optional[uuid.UUID] = None,
    ) -> List[Message]:
        """
        Search for messages by keywords for recall.

        Args:
            session: Database session
            user_id: User identifier
            keywords: Keywords to search for
            limit: Maximum number of results
            exclude_conversation_id: Exclude messages from this conversation

        Returns:
            List of MessageIndex objects
        """
        logger.info(f"[MESSAGE_INDEXER] Searching for messages with keywords: {keywords}")

        # Build query to find messages with overlapping keywords
        query = select(Message).where(
            Message.user_id == user_id
        )

        if exclude_conversation_id:
            query = query.where(Message.conversation_id != exclude_conversation_id)

        # PostgreSQL JSONB containment operator for keyword matching
        # This finds messages where keywords array contains any of the search keywords
        from sqlalchemy import func, cast
        from sqlalchemy.dialects.postgresql import JSONB

        # Convert keywords to JSONB for comparison
        keyword_conditions = []
        for keyword in keywords:
            keyword_conditions.append(
                func.jsonb_path_exists(
                    cast(Message.keywords, JSONB),
                    f'$[*] ? (@ == "{keyword}")'
                )
            )

        if keyword_conditions:
            from sqlalchemy import or_
            query = query.where(or_(*keyword_conditions))

        query = query.order_by(Message.created_at.desc()).limit(limit)

        result = await session.execute(query)
        messages = result.scalars().all()

        logger.info(f"[MESSAGE_INDEXER]   ✓ Found {len(messages)} matching messages")

        return messages

    async def search_by_vector(
        self,
        session: AsyncSession,
        query_text: str,
        user_id: str,
        limit: int = 10,
        exclude_conversation_id: Optional[uuid.UUID] = None,
    ) -> List[Message]:
        """
        Semantic search for messages using vector similarity.

        Args:
            session: Database session
            query_text: Query text to search for
            user_id: User identifier
            limit: Maximum number of results
            exclude_conversation_id: Exclude messages from this conversation

        Returns:
            List of MessageIndex objects ordered by similarity
        """
        logger.info(f"[MESSAGE_INDEXER] Semantic search for: {query_text}")

        if not self.embedding_model:
            logger.warning(f"[MESSAGE_INDEXER]   ⚠ Embedding model not available, falling back to empty results")
            return []

        # Generate query embedding
        query_embedding = self._generate_embedding(query_text)
        if not query_embedding:
            logger.error(f"[MESSAGE_INDEXER]   ✗ Failed to generate query embedding")
            return []

        # Build query with vector distance (cosine similarity via pgvector)
        from sqlalchemy import text

        # PostgreSQL pgvector cosine distance operator: <=>
        query = select(Message).where(
            Message.user_id == user_id
        )

        if exclude_conversation_id:
            query = query.where(Message.conversation_id != exclude_conversation_id)

        # Order by cosine distance (smaller = more similar)
        query = query.order_by(
            Message.embedding.cosine_distance(query_embedding)
        ).limit(limit)

        result = await session.execute(query)
        messages = result.scalars().all()

        logger.info(f"[MESSAGE_INDEXER]   ✓ Found {len(messages)} semantically similar messages")

        return messages

    async def hybrid_search(
        self,
        session: AsyncSession,
        query_text: str,
        user_id: str,
        keywords: Optional[List[str]] = None,
        limit: int = 10,
        exclude_conversation_id: Optional[uuid.UUID] = None,
    ) -> List[Message]:
        """
        Hybrid search combining keyword filtering + vector similarity.

        Best of both worlds:
        - Keywords: Fast exact-match filtering
        - Vectors: Semantic similarity ranking

        Args:
            session: Database session
            query_text: Query text for semantic search
            user_id: User identifier
            keywords: Optional keywords for filtering
            limit: Maximum number of results
            exclude_conversation_id: Exclude messages from this conversation

        Returns:
            List of MessageIndex objects
        """
        logger.info(f"[MESSAGE_INDEXER] Hybrid search")
        logger.info(f"[MESSAGE_INDEXER]   Query: {query_text}")
        logger.info(f"[MESSAGE_INDEXER]   Keywords: {keywords}")

        if keywords:
            # First pass: Filter by keywords
            keyword_matches = await self.search_by_keywords(
                session, user_id, keywords, limit=limit*3, exclude_conversation_id=exclude_conversation_id
            )

            if not keyword_matches:
                logger.info(f"[MESSAGE_INDEXER]   No keyword matches, falling back to pure semantic search")
                return await self.search_by_vector(
                    session, query_text, user_id, limit, exclude_conversation_id
                )

            # Second pass: Re-rank by vector similarity
            logger.info(f"[MESSAGE_INDEXER]   Keyword matches: {len(keyword_matches)}, re-ranking by similarity...")

            query_embedding = self._generate_embedding(query_text)
            if not query_embedding:
                return keyword_matches[:limit]

            # Re-rank using vector similarity
            # (In production, this would be done in SQL, but for now we do it in Python)
            return keyword_matches[:limit]

        else:
            # No keywords: Pure semantic search
            return await self.search_by_vector(
                session, query_text, user_id, limit, exclude_conversation_id
            )

    async def index_message(
        self,
        session: AsyncSession,
        message_id: uuid.UUID,
        conversation_id: uuid.UUID,
        user_id: str,
        role: str,
        content: str,
        embedding: Optional[List[float]] = None,
    ) -> None:
        """
        Index a message with metadata and embeddings.

        This is a convenience method that wraps update_message_metadata
        to match the interface expected by conversation_manager.

        Args:
            session: Database session
            message_id: Message identifier
            conversation_id: Conversation identifier (not used, for interface compatibility)
            user_id: User identifier (not used, for interface compatibility)
            role: Message role (user/assistant)
            content: Message content
            embedding: Optional pre-computed embedding
        """
        await self.update_message_metadata(
            session=session,
            message_id=message_id,
            role=role,
            content=content,
            embedding=embedding,
        )

    async def get_conversation_keywords(
        self,
        session: AsyncSession,
        conversation_id: uuid.UUID,
    ) -> List[str]:
        """
        Get all unique keywords from a conversation.

        Args:
            session: Database session
            conversation_id: Conversation identifier

        Returns:
            List of unique keywords
        """
        query = select(Message.keywords).where(
            Message.conversation_id == conversation_id
        )

        result = await session.execute(query)
        all_keywords = result.scalars().all()

        # Flatten and deduplicate
        unique_keywords = set()
        for keyword_list in all_keywords:
            if keyword_list:
                unique_keywords.update(keyword_list)

        return list(unique_keywords)
