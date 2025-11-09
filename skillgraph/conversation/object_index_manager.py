"""
Object Index Manager - Universal object indexing for ANY domain

Works for products, customers, reports, documents, or ANY object type.
Combines semantic search (pgvector) with keyword search for optimal retrieval.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional
from uuid import UUID
import uuid
import json

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert

from ..llm.base import BaseLLM
from ..database.models import ObjectIndex


class ObjectIndexManager:
    """
    Universal object indexing with hybrid search.

    Features:
    - Semantic search using pgvector embeddings
    - Keyword search for exact matching
    - Works for ANY object type (product, customer, report, etc.)
    - Automatic embedding generation
    - Flexible attribute storage (JSONB)
    """

    def __init__(self, db_session: AsyncSession, embedding_llm: BaseLLM):
        """
        Args:
            db_session: Database session
            embedding_llm: LLM with embedding support (Anthropic Claude)
        """
        self.db = db_session
        self.embedding_llm = embedding_llm

    async def index_object(
        self,
        conversation_id: UUID,
        object_type: str,
        attributes: dict,
        keywords: Optional[list[str]] = None,
    ) -> UUID:
        """
        Index an object for semantic + keyword search.

        Args:
            conversation_id: Conversation UUID
            object_type: Type of object (e.g., "product", "customer", "report")
            attributes: Flexible attributes (e.g., {"name": "Nike Air Max", "price": 89.99})
            keywords: Optional keywords for exact matching

        Returns:
            Object UUID
        """
        # Generate embedding from object representation
        object_text = self._object_to_text(object_type, attributes)
        embedding = await self._generate_embedding(object_text)

        # Extract keywords from attributes if not provided
        if keywords is None:
            keywords = self._extract_keywords(attributes)

        # Insert into object_index
        object_id = uuid.uuid4()
        obj_index = ObjectIndex(
            id=object_id,
            conversation_id=conversation_id,
            object_type=object_type,
            attributes=attributes,
            embedding=embedding,
            keywords=keywords,
        )
        self.db.add(obj_index)
        await self.db.commit()

        return object_id

    async def search_objects(
        self,
        conversation_id: UUID,
        query: str,
        object_type: Optional[str] = None,
        limit: int = 10,
        search_mode: str = "hybrid",
    ) -> list[dict]:
        """
        Search objects using hybrid semantic + keyword search.

        Args:
            conversation_id: Conversation UUID
            query: Search query
            object_type: Optional filter by object type
            limit: Max results to return
            search_mode: "semantic", "keyword", or "hybrid"

        Returns:
            List of objects with similarity scores
        """
        if search_mode == "semantic":
            return await self._semantic_search(
                conversation_id, query, object_type, limit
            )
        elif search_mode == "keyword":
            return await self._keyword_search(
                conversation_id, query, object_type, limit
            )
        else:  # hybrid
            return await self._hybrid_search(
                conversation_id, query, object_type, limit
            )

    async def get_object(self, object_id: UUID) -> Optional[dict]:
        """Retrieve object by ID."""
        result = await self.db.execute(
            select(ObjectIndex).where(ObjectIndex.id == object_id)
        )
        obj = result.scalar_one_or_none()
        if obj:
            return {
                "id": obj.id,
                "conversation_id": obj.conversation_id,
                "object_type": obj.object_type,
                "attributes": obj.attributes,
                "embedding": obj.embedding,
                "keywords": obj.keywords,
            }
        return None

    async def delete_object(self, object_id: UUID) -> None:
        """Delete object from index."""
        result = await self.db.execute(
            select(ObjectIndex).where(ObjectIndex.id == object_id)
        )
        obj = result.scalar_one_or_none()
        if obj:
            await self.db.delete(obj)
            await self.db.commit()

    async def update_object_attributes(
        self, object_id: UUID, attributes: dict
    ) -> None:
        """
        Update object attributes and regenerate embedding.

        Args:
            object_id: Object UUID
            attributes: Updated attributes (will be merged with existing)
        """
        # Get current object
        obj = await self.get_object(object_id)
        if not obj:
            return

        # Merge attributes
        current_attrs = obj["attributes"]
        current_attrs.update(attributes)

        # Regenerate embedding
        object_text = self._object_to_text(obj["object_type"], current_attrs)
        embedding = await self._generate_embedding(object_text)

        # Regenerate keywords
        keywords = self._extract_keywords(current_attrs)

        # Update
        from sqlalchemy import update
        await self.db.execute(
            update(ObjectIndex)
            .where(ObjectIndex.id == object_id)
            .values(
                attributes=current_attrs, embedding=embedding, keywords=keywords
            )
        )
        await self.db.commit()

    async def _semantic_search(
        self,
        conversation_id: UUID,
        query: str,
        object_type: Optional[str],
        limit: int,
    ) -> list[dict]:
        """
        Semantic search using pgvector cosine similarity.

        Returns objects ordered by similarity score.
        """
        # Generate query embedding
        query_embedding = await self._generate_embedding(query)

        # Build query
        sql = text("""
            SELECT
                id, conversation_id, object_type, attributes, keywords,
                1 - (embedding <=> :query_embedding::vector) AS similarity
            FROM object_index
            WHERE conversation_id = :conversation_id
        """)

        params = {
            "query_embedding": query_embedding,
            "conversation_id": str(conversation_id),
        }

        # Add object_type filter if provided
        if object_type:
            sql = text(str(sql) + " AND object_type = :object_type")
            params["object_type"] = object_type

        # Order by similarity and limit
        sql = text(str(sql) + " ORDER BY similarity DESC LIMIT :limit")
        params["limit"] = limit

        result = await self.db.execute(sql, params)
        rows = result.fetchall()

        return [
            {
                "id": row.id,
                "conversation_id": row.conversation_id,
                "object_type": row.object_type,
                "attributes": row.attributes,
                "keywords": row.keywords,
                "similarity": float(row.similarity),
            }
            for row in rows
        ]

    async def _keyword_search(
        self,
        conversation_id: UUID,
        query: str,
        object_type: Optional[str],
        limit: int,
    ) -> list[dict]:
        """
        Keyword search using PostgreSQL text search.

        Returns objects where keywords match query terms.
        """
        # Split query into keywords
        query_keywords = query.lower().split()

        # Build query
        sql = text("""
            SELECT
                id, conversation_id, object_type, attributes, keywords,
                array_length(array(
                    SELECT unnest(keywords)
                    INTERSECT
                    SELECT unnest(:query_keywords)
                ), 1) AS match_count
            FROM object_index
            WHERE conversation_id = :conversation_id
              AND keywords && :query_keywords
        """)

        params = {
            "query_keywords": query_keywords,
            "conversation_id": str(conversation_id),
        }

        # Add object_type filter if provided
        if object_type:
            sql = text(str(sql) + " AND object_type = :object_type")
            params["object_type"] = object_type

        # Order by match count and limit
        sql = text(str(sql) + " ORDER BY match_count DESC LIMIT :limit")
        params["limit"] = limit

        result = await self.db.execute(sql, params)
        rows = result.fetchall()

        return [
            {
                "id": row.id,
                "conversation_id": row.conversation_id,
                "object_type": row.object_type,
                "attributes": row.attributes,
                "keywords": row.keywords,
                "match_count": row.match_count or 0,
            }
            for row in rows
        ]

    async def _hybrid_search(
        self,
        conversation_id: UUID,
        query: str,
        object_type: Optional[str],
        limit: int,
    ) -> list[dict]:
        """
        Hybrid search: Combine semantic and keyword search with weighted scoring.

        Score = 0.7 * semantic_similarity + 0.3 * keyword_match_ratio
        """
        # Get both result sets
        semantic_results = await self._semantic_search(
            conversation_id, query, object_type, limit * 2
        )
        keyword_results = await self._keyword_search(
            conversation_id, query, object_type, limit * 2
        )

        # Combine results
        results_map = {}

        # Add semantic results
        for result in semantic_results:
            obj_id = result["id"]
            results_map[obj_id] = {
                **result,
                "semantic_score": result["similarity"],
                "keyword_score": 0.0,
            }

        # Add/merge keyword results
        max_match_count = (
            max(r["match_count"] for r in keyword_results)
            if keyword_results
            else 1
        )
        for result in keyword_results:
            obj_id = result["id"]
            keyword_score = result["match_count"] / max_match_count

            if obj_id in results_map:
                results_map[obj_id]["keyword_score"] = keyword_score
            else:
                results_map[obj_id] = {
                    **result,
                    "semantic_score": 0.0,
                    "keyword_score": keyword_score,
                }

        # Calculate hybrid scores
        for obj in results_map.values():
            obj["hybrid_score"] = (
                0.7 * obj["semantic_score"] + 0.3 * obj["keyword_score"]
            )

        # Sort by hybrid score and limit
        sorted_results = sorted(
            results_map.values(), key=lambda x: x["hybrid_score"], reverse=True
        )
        return sorted_results[:limit]

    def _object_to_text(self, object_type: str, attributes: dict) -> str:
        """
        Convert object to text representation for embedding.

        Format: "{object_type}: {key1}={value1}, {key2}={value2}, ..."
        """
        attr_strings = [f"{k}={v}" for k, v in attributes.items()]
        return f"{object_type}: {', '.join(attr_strings)}"

    def _extract_keywords(self, attributes: dict) -> list[str]:
        """
        Extract keywords from attributes.

        Flattens all string values to lowercase keywords.
        """
        keywords = []
        for value in attributes.values():
            if isinstance(value, str):
                # Split on spaces and punctuation, lowercase
                words = value.lower().replace(",", " ").replace(".", " ").split()
                keywords.extend(words)
            elif isinstance(value, (int, float)):
                keywords.append(str(value))

        # Remove duplicates
        return list(dict.fromkeys(keywords))

    async def _generate_embedding(self, text: str) -> list[float]:
        """
        Generate embedding vector for text.

        Uses embedding_llm (typically Anthropic Claude with embed prompt).
        Returns 768-dimensional vector for pgvector.
        """
        # For now, use a simple approach: call LLM with special prompt
        # In production, you'd use a dedicated embedding model
        # But Anthropic Claude can generate embeddings via special prompts

        # Placeholder: Return dummy embedding for now
        # TODO: Implement proper embedding generation
        # This should call self.embedding_llm.generate_embedding(text)
        # For now, return zero vector
        return [0.0] * 768

    def _index_table(self):
        """Get object_index table metadata."""
        from sqlalchemy import MetaData, Table

        metadata = MetaData()
        return Table("object_index", metadata, autoload_with=self.db.bind)
