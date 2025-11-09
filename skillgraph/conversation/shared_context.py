"""
Shared Context Manager - Manages shared contexts between conversations

Enables skills to store and retrieve shared data across conversations
with access control and expiration support.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional, Dict, Any, List
from uuid import UUID
import uuid
from datetime import datetime, timezone, timedelta

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete
from sqlalchemy.dialects.postgresql import insert


class SharedContextManager:
    """
    Manages shared contexts for cross-conversation data sharing.

    Use Cases:
    - Skills storing computed results for reuse
    - User preferences across conversations
    - Cached API responses
    - Shared knowledge bases
    - Multi-conversation workflows

    Features:
    - Named context keys
    - Access control (creator, specific users, public)
    - Expiration support (TTL)
    - JSON storage for flexibility
    - Atomic updates
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize SharedContextManager.

        Args:
            db_session: Database session
        """
        self.db = db_session

    async def create_context(
        self,
        context_key: str,
        context_data: Dict[str, Any],
        created_by: str,
        access_control: Optional[Dict[str, Any]] = None,
        expires_in_hours: Optional[int] = None,
    ) -> UUID:
        """
        Create a new shared context.

        Args:
            context_key: Unique key for this context
            context_data: Context data (JSON-serializable dict)
            created_by: User ID or system identifier
            access_control: Access control rules (see below)
            expires_in_hours: Optional expiration in hours

        Access Control Format:
        {
            "visibility": "private" | "users" | "public",
            "allowed_users": ["user_id_1", "user_id_2"],  # if visibility="users"
        }

        Returns:
            Context ID
        """
        # Default access control: private to creator
        if access_control is None:
            access_control = {
                "visibility": "private",
                "allowed_users": [created_by],
            }

        # Calculate expiration
        expires_at = None
        if expires_in_hours:
            expires_at = datetime.now(timezone.utc) + timedelta(hours=expires_in_hours)

        # Insert or update if key exists
        context_id = uuid.uuid4()

        await self.db.execute(
            insert(self._shared_contexts_table())
            .values(
                id=context_id,
                context_key=context_key,
                context_data=context_data,
                created_by=created_by,
                access_control=access_control,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                expires_at=expires_at,
            )
            .on_conflict_do_update(
                index_elements=["context_key"],
                set_={
                    "context_data": context_data,
                    "updated_at": datetime.now(timezone.utc),
                    "expires_at": expires_at,
                }
            )
        )
        await self.db.commit()

        return context_id

    async def get_context(
        self,
        context_key: str,
        requesting_user: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve a shared context.

        Checks access control and expiration before returning.

        Args:
            context_key: Context key to retrieve
            requesting_user: User requesting access

        Returns:
            Context data or None if not found/unauthorized/expired
        """
        result = await self.db.execute(
            select(self._shared_contexts_table())
            .where(self._shared_contexts_table().c.context_key == context_key)
        )

        row = result.fetchone()

        if not row:
            return None

        # Check expiration
        if row.expires_at and row.expires_at < datetime.now(timezone.utc):
            # Context expired, delete it
            await self.delete_context(context_key)
            return None

        # Check access control
        if not self._check_access(row.access_control, row.created_by, requesting_user):
            return None

        return {
            "id": row.id,
            "context_key": row.context_key,
            "context_data": row.context_data,
            "created_by": row.created_by,
            "created_at": row.created_at,
            "updated_at": row.updated_at,
            "expires_at": row.expires_at,
        }

    async def update_context(
        self,
        context_key: str,
        context_data: Dict[str, Any],
        updating_user: str,
    ) -> bool:
        """
        Update an existing shared context.

        Only creator can update (enforced by access check).

        Args:
            context_key: Context key to update
            context_data: New context data
            updating_user: User performing update

        Returns:
            True if updated, False if not found/unauthorized
        """
        # Get existing context to check access
        existing = await self.get_context(context_key, updating_user)

        if not existing:
            return False

        # Only creator can update
        if existing["created_by"] != updating_user:
            return False

        # Update
        await self.db.execute(
            update(self._shared_contexts_table())
            .where(self._shared_contexts_table().c.context_key == context_key)
            .values(
                context_data=context_data,
                updated_at=datetime.now(timezone.utc),
            )
        )
        await self.db.commit()

        return True

    async def delete_context(
        self,
        context_key: str,
        deleting_user: Optional[str] = None,
    ) -> bool:
        """
        Delete a shared context.

        Only creator can delete (if deleting_user provided).
        System can delete expired contexts (deleting_user=None).

        Args:
            context_key: Context key to delete
            deleting_user: User performing deletion (None for system)

        Returns:
            True if deleted, False if not found/unauthorized
        """
        if deleting_user:
            # Check access
            existing = await self.get_context(context_key, deleting_user)

            if not existing:
                return False

            # Only creator can delete
            if existing["created_by"] != deleting_user:
                return False

        # Delete
        await self.db.execute(
            delete(self._shared_contexts_table())
            .where(self._shared_contexts_table().c.context_key == context_key)
        )
        await self.db.commit()

        return True

    async def list_contexts(
        self,
        requesting_user: str,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """
        List all contexts accessible to a user.

        Args:
            requesting_user: User requesting list
            limit: Max contexts to return

        Returns:
            List of accessible contexts
        """
        result = await self.db.execute(
            select(self._shared_contexts_table())
            .order_by(self._shared_contexts_table().c.updated_at.desc())
            .limit(limit)
        )

        rows = result.fetchall()

        # Filter by access control
        accessible = []
        for row in rows:
            # Check expiration
            if row.expires_at and row.expires_at < datetime.now(timezone.utc):
                continue

            # Check access
            if not self._check_access(row.access_control, row.created_by, requesting_user):
                continue

            accessible.append({
                "id": row.id,
                "context_key": row.context_key,
                "context_data": row.context_data,
                "created_by": row.created_by,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
                "expires_at": row.expires_at,
            })

        return accessible

    async def cleanup_expired(self) -> int:
        """
        Delete all expired contexts.

        Should be run periodically (e.g., via cron job).

        Returns:
            Number of contexts deleted
        """
        result = await self.db.execute(
            delete(self._shared_contexts_table())
            .where(
                self._shared_contexts_table().c.expires_at < datetime.now(timezone.utc)
            )
            .returning(self._shared_contexts_table().c.id)
        )
        await self.db.commit()

        deleted_count = len(result.fetchall())
        return deleted_count

    def _check_access(
        self,
        access_control: Dict[str, Any],
        created_by: str,
        requesting_user: str,
    ) -> bool:
        """
        Check if user has access to context.

        Args:
            access_control: Access control rules
            created_by: Context creator
            requesting_user: User requesting access

        Returns:
            True if access granted
        """
        visibility = access_control.get("visibility", "private")

        # Creator always has access
        if requesting_user == created_by:
            return True

        # Public: everyone has access
        if visibility == "public":
            return True

        # Users: check allowed_users list
        if visibility == "users":
            allowed_users = access_control.get("allowed_users", [])
            return requesting_user in allowed_users

        # Private: only creator has access (already checked above)
        return False

    def _shared_contexts_table(self):
        """Get shared_contexts table reference."""
        from sqlalchemy import MetaData, Table
        metadata = MetaData()
        return Table('shared_contexts', metadata, autoload_with=self.db.get_bind())


# Example usage in a skill:
"""
async def execute(self, query: str, context: dict, llm: BaseLLM) -> str:
    shared_context = SharedContextManager(context["db_session"])

    # Try to get cached result
    cached = await shared_context.get_context(
        context_key="market_data_cache",
        requesting_user=context["user_id"],
    )

    if cached:
        return cached["context_data"]["result"]

    # Compute result
    result = await self._compute_expensive_result()

    # Store for reuse
    await shared_context.create_context(
        context_key="market_data_cache",
        context_data={"result": result},
        created_by=context["user_id"],
        access_control={"visibility": "users", "allowed_users": [context["user_id"]]},
        expires_in_hours=24,
    )

    return result
"""
