"""
Message Indexer - Indexes messages with metadata, embeddings, and keywords

Extracts metadata via Utility LLM, generates embeddings, and stores in DB
for semantic search capability.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional, List, Dict, Any
from uuid import UUID
import json

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert

from ..llm.base import BaseLLM


class MessageIndexer:
    """
    Indexes messages with rich metadata for search and recall.

    Features:
    - Metadata extraction via Utility LLM
    - Embedding generation for semantic search
    - Vector similarity search with pgvector
    - Stores in messages table
    """

    def __init__(self, db_session: AsyncSession, utility_llm: BaseLLM, embedding_llm: BaseLLM):
        """
        Initialize MessageIndexer.

        Args:
            db_session: Database session
            utility_llm: Utility LLM for metadata extraction (Qwen 0.6B)
            embedding_llm: LLM for generating embeddings (e.g., text-embedding-3-small)
        """
        self.db = db_session
        self.utility_llm = utility_llm
        self.embedding_llm = embedding_llm

    async def index_message(
        self,
        conversation_id: UUID,
        message_id: UUID,
        role: str,
        content: str,
        keywords: Optional[List[str]] = None,
    ) -> UUID:
        """
        Index a message with metadata and embeddings.

        Flow:
        1. Extract metadata via Utility LLM (topics, entities, intent)
        2. Generate embedding via embedding LLM
        3. Store in messages table

        Args:
            conversation_id: Conversation ID
            message_id: Message ID (from messages table)
            role: Message role (user/assistant)
            content: Message content
            keywords: Optional pre-extracted keywords

        Returns:
            Index entry ID
        """
        # Extract metadata via Utility LLM
        metadata = await self._extract_metadata(content, role)

        # Generate embedding
        embedding = await self._generate_embedding(content)

        # Use provided keywords or extract from metadata
        if keywords is None:
            keywords = metadata.get("keywords", [])

        # Store in database
        result = await self.db.execute(
            insert(self._messages_table()).values(
                conversation_id=conversation_id,
                message_id=message_id,
                role=role,
                content=content,
                embedding=embedding,
                keywords=keywords,
                extra_metadata=metadata,
            ).returning(self._messages_table().c.id)
        )
        await self.db.commit()

        index_id = result.scalar_one()
        return index_id

    async def search_semantic(
        self,
        conversation_id: UUID,
        query: str,
        limit: int = 5,
        similarity_threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search over indexed messages using vector similarity.

        Uses pgvector cosine similarity (<=> operator).

        Args:
            conversation_id: Conversation ID to search within
            query: Search query
            limit: Max results to return
            similarity_threshold: Minimum cosine similarity (0-1)

        Returns:
            List of matching messages with similarity scores
        """
        # Generate query embedding
        query_embedding = await self._generate_embedding(query)

        # Vector similarity search with pgvector
        # Note: <=> is cosine distance (lower is better, 0 = identical)
        # We convert to similarity: 1 - distance
        query_text = f"""
        SELECT
            id,
            conversation_id,
            message_id,
            role,
            content,
            keywords,
            extra_metadata,
            created_at,
            1 - (embedding <=> :query_embedding::vector) as similarity
        FROM messages
        WHERE conversation_id = :conversation_id
            AND 1 - (embedding <=> :query_embedding::vector) >= :similarity_threshold
        ORDER BY embedding <=> :query_embedding::vector
        LIMIT :limit
        """

        result = await self.db.execute(
            text(query_text),
            {
                "query_embedding": str(query_embedding),
                "conversation_id": str(conversation_id),
                "similarity_threshold": similarity_threshold,
                "limit": limit,
            }
        )

        rows = result.fetchall()

        return [
            {
                "id": row.id,
                "conversation_id": row.conversation_id,
                "message_id": row.message_id,
                "role": row.role,
                "content": row.content,
                "keywords": row.keywords,
                "metadata": row.extra_metadata,
                "created_at": row.created_at,
                "similarity": float(row.similarity),
            }
            for row in rows
        ]

    async def search_keyword(
        self,
        conversation_id: UUID,
        keywords: List[str],
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Keyword-based search over indexed messages.

        Uses PostgreSQL GIN index for fast keyword matching.

        Args:
            conversation_id: Conversation ID to search within
            keywords: Keywords to search for
            limit: Max results to return

        Returns:
            List of matching messages
        """
        # Use PostgreSQL array overlap operator (&&)
        query_text = """
        SELECT
            id,
            conversation_id,
            message_id,
            role,
            content,
            keywords,
            extra_metadata,
            created_at
        FROM messages
        WHERE conversation_id = :conversation_id
            AND keywords && :keywords
        ORDER BY created_at DESC
        LIMIT :limit
        """

        result = await self.db.execute(
            text(query_text),
            {
                "conversation_id": str(conversation_id),
                "keywords": keywords,
                "limit": limit,
            }
        )

        rows = result.fetchall()

        return [
            {
                "id": row.id,
                "conversation_id": row.conversation_id,
                "message_id": row.message_id,
                "role": row.role,
                "content": row.content,
                "keywords": row.keywords,
                "metadata": row.extra_metadata,
                "created_at": row.created_at,
            }
            for row in rows
        ]

    async def _extract_metadata(self, content: str, role: str) -> Dict[str, Any]:
        """
        Extract metadata from message using Utility LLM.

        Extracts:
        - Topics discussed
        - Named entities (people, companies, products, locations)
        - User intent (for user messages)
        - Key points (for assistant messages)
        - Keywords (for search)

        Args:
            content: Message content
            role: Message role

        Returns:
            Metadata dictionary
        """
        prompt = f"""Extract metadata from this {role} message.

Message: {content}

Extract the following as JSON:
{{
    "topics": ["topic1", "topic2"],
    "entities": {{
        "people": ["person1"],
        "companies": ["company1"],
        "products": ["product1"],
        "locations": ["location1"]
    }},
    {"intent": "user_intent" if role == "user" else "key_points": ["point1", "point2"]},
    "keywords": ["keyword1", "keyword2", "keyword3"]
}}

Be concise. Return ONLY the JSON object."""

        response = await self.utility_llm.generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.3,
        )

        # Parse JSON response
        try:
            metadata = json.loads(response)
        except json.JSONDecodeError:
            # Fallback if LLM returns invalid JSON
            metadata = {
                "topics": [],
                "entities": {"people": [], "companies": [], "products": [], "locations": []},
                "intent" if role == "user" else "key_points": "",
                "keywords": [],
            }

        return metadata

    async def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text.

        Uses embedding LLM (e.g., OpenAI text-embedding-3-small).

        Args:
            text: Text to embed

        Returns:
            Embedding vector (1536 dimensions for text-embedding-3-small)
        """
        # Check if embedding_llm has embed() method
        if hasattr(self.embedding_llm, 'embed'):
            embedding = await self.embedding_llm.embed(text)
        else:
            # Fallback: use generate() with special prompt
            # This is for LLMs that don't have dedicated embedding support
            # In practice, you'd use a proper embedding model
            raise NotImplementedError(
                "Embedding LLM must have embed() method. "
                "Use OpenAI's text-embedding-3-small or similar."
            )

        return embedding

    def _messages_table(self):
        """Get messages table reference."""
        from sqlalchemy import MetaData, Table
        metadata = MetaData()
        return Table('messages', metadata, autoload_with=self.db.get_bind())
