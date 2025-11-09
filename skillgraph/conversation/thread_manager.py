"""
Thread Manager - LangGraph-style message threading with bidirectional linking

Manages message creation, threading, and user-assistant pairing.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional
from uuid import UUID
import uuid
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, func
from sqlalchemy.dialects.postgresql import insert

from ..database.models import Message


class ThreadManager:
    """
    Manages message threading with:
    - LangGraph-style parent_message_id for conversation flow
    - Bidirectional user-assistant linking (request_message_id, response_message_id)
    - Thread indexing for message ordering
    - Subject-Object state snapshots
    """

    def __init__(self, db_session: AsyncSession):
        self.db = db_session

    async def create_message_thread(
        self,
        conversation_id: UUID,
        user_id: UUID,
        user_content: str,
        parent_message_id: Optional[UUID] = None,
    ) -> tuple[UUID, UUID]:
        """
        Create a user-assistant message thread with bidirectional linking.

        Flow:
        1. Create user message (status='completed')
        2. Create assistant message (status='processing', linked to user message)
        3. Update user message to link to assistant response
        4. Return (user_message_id, assistant_message_id)

        Args:
            conversation_id: Conversation UUID
            user_id: User UUID
            user_content: User's message content
            parent_message_id: Optional parent for threading (from previous assistant message)

        Returns:
            Tuple of (user_message_id, assistant_message_id)
        """
        # Get next thread index
        thread_index = await self._get_next_thread_index(conversation_id)

        # 1. Create user message
        user_message_id = uuid.uuid4()
        user_message = Message(
            id=user_message_id,
            conversation_id=conversation_id,
            user_id=user_id,
            parent_message_id=parent_message_id,
            thread_index=thread_index,
            request_message_id=None,  # User messages don't have requests
            response_message_id=None,  # Will be set in step 3
            role="user",
            content=user_content,
            status="completed",
            sender_type="user",
            subject_snapshot=None,  # Set by SubjectObjectManager
            object_snapshot=None,  # Set by SubjectObjectManager
            created_at=datetime.utcnow(),
            completed_at=datetime.utcnow(),
        )
        self.db.add(user_message)

        # 2. Create assistant message (status='processing')
        assistant_message_id = uuid.uuid4()
        assistant_message = Message(
            id=assistant_message_id,
            conversation_id=conversation_id,
            user_id=user_id,
            parent_message_id=user_message_id,  # Assistant's parent is user message
            thread_index=thread_index + 1,
            request_message_id=user_message_id,  # Bidirectional link to user message
            response_message_id=None,  # Assistants don't have responses
            role="assistant",
            content="",  # Will be filled during generation
            status="processing",
            sender_type="agent",
            subject_snapshot=None,  # Set by SubjectObjectManager
            object_snapshot=None,  # Set by SubjectObjectManager
            created_at=datetime.utcnow(),
            completed_at=None,
        )
        self.db.add(assistant_message)

        # 3. Update user message to link to assistant response
        from sqlalchemy import update
        await self.db.execute(
            update(Message)
            .where(Message.id == user_message_id)
            .values(response_message_id=assistant_message_id)
        )

        await self.db.commit()

        return user_message_id, assistant_message_id

    async def update_assistant_message(
        self,
        message_id: UUID,
        content: str,
        status: str = "completed",
        subject_snapshot: Optional[dict] = None,
        object_snapshot: Optional[dict] = None,
        extra_metadata: Optional[dict] = None,
    ) -> None:
        """
        Update assistant message with generated content and state snapshots.

        Args:
            message_id: Assistant message UUID
            content: Generated response
            status: 'completed' or 'failed'
            subject_snapshot: Subject state at completion
            object_snapshot: Object state at completion
            extra_metadata: Additional metadata (e.g., skill results for re-rendering)
        """
        values_dict = {
            "content": content,
            "status": status,
            "subject_snapshot": subject_snapshot,
            "object_snapshot": object_snapshot,
            "completed_at": datetime.utcnow(),
        }

        # Only update extra_metadata if provided
        if extra_metadata is not None:
            values_dict["extra_metadata"] = extra_metadata

        await self.db.execute(
            update(Message)
            .where(Message.id == message_id)
            .values(**values_dict)
        )
        await self.db.commit()

    async def update_message_snapshots(
        self,
        message_id: UUID,
        subject_snapshot: Optional[dict] = None,
        object_snapshot: Optional[dict] = None,
    ) -> None:
        """
        Update message with Subject-Object state snapshots.

        Called by SubjectObjectManager after semantic analysis.

        Args:
            message_id: Message UUID
            subject_snapshot: Current subject state
            object_snapshot: Current object state
        """
        values = {}
        if subject_snapshot is not None:
            values["subject_snapshot"] = subject_snapshot
        if object_snapshot is not None:
            values["object_snapshot"] = object_snapshot

        if values:
            await self.db.execute(
                update(Message)
                .where(Message.id == message_id)
                .values(**values)
            )
            await self.db.commit()

    async def get_message(self, message_id: UUID) -> Optional[dict]:
        """Retrieve a message by ID."""
        result = await self.db.execute(
            select(Message).where(Message.id == message_id)
        )
        message = result.scalar_one_or_none()
        if message:
            return {
                "id": message.id,
                "conversation_id": message.conversation_id,
                "user_id": message.user_id,
                "parent_message_id": message.parent_message_id,
                "thread_index": message.thread_index,
                "request_message_id": message.request_message_id,
                "response_message_id": message.response_message_id,
                "role": message.role,
                "content": message.content,
                "status": message.status,
                "subject_snapshot": message.subject_snapshot,
                "object_snapshot": message.object_snapshot,
                "created_at": message.created_at,
                "completed_at": message.completed_at,
            }
        return None

    async def get_conversation_thread(
        self, conversation_id: UUID, limit: int = 50
    ) -> list[dict]:
        """
        Get conversation messages in thread order.

        Returns messages ordered by thread_index (chronological).

        Args:
            conversation_id: Conversation UUID
            limit: Max messages to return (default 50)

        Returns:
            List of messages with bidirectional links
        """
        result = await self.db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.thread_index.asc())
            .limit(limit)
        )
        messages = result.scalars().all()
        return [
            {
                "id": msg.id,
                "conversation_id": msg.conversation_id,
                "user_id": msg.user_id,
                "parent_message_id": msg.parent_message_id,
                "thread_index": msg.thread_index,
                "request_message_id": msg.request_message_id,
                "response_message_id": msg.response_message_id,
                "role": msg.role,
                "content": msg.content,
                "status": msg.status,
                "subject_snapshot": msg.subject_snapshot,
                "object_snapshot": msg.object_snapshot,
                "created_at": msg.created_at,
                "completed_at": msg.completed_at,
            }
            for msg in messages
        ]

    async def get_user_assistant_pair(self, user_message_id: UUID) -> tuple[Optional[dict], Optional[dict]]:
        """
        Get user message and its linked assistant response.

        Args:
            user_message_id: User message UUID

        Returns:
            Tuple of (user_message, assistant_message)
        """
        # Get user message
        user_msg = await self.get_message(user_message_id)
        if not user_msg:
            return None, None

        # Get linked assistant response
        response_id = user_msg.get("response_message_id")
        assistant_msg = await self.get_message(response_id) if response_id else None

        return user_msg, assistant_msg

    async def get_assistant_request(self, assistant_message_id: UUID) -> Optional[dict]:
        """
        Get the user message that triggered this assistant response.

        Args:
            assistant_message_id: Assistant message UUID

        Returns:
            User message that requested this response
        """
        assistant_msg = await self.get_message(assistant_message_id)
        if not assistant_msg:
            return None

        request_id = assistant_msg.get("request_message_id")
        return await self.get_message(request_id) if request_id else None

    async def _get_next_thread_index(self, conversation_id: UUID) -> int:
        """Get next thread index for conversation."""
        result = await self.db.execute(
            select(func.max(Message.thread_index))
            .where(Message.conversation_id == conversation_id)
        )
        max_index = result.scalar()
        return (max_index + 1) if max_index is not None else 0
