"""
Conversation Summarizer - Summarizes long conversations for context compression

Triggers summarization after N messages and uses Utility LLM to generate
concise summaries for efficient context management.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional, List, Dict, Any
from uuid import UUID
import uuid
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from ..llm.base import BaseLLM


class ConversationSummarizer:
    """
    Summarizes conversations for context compression.

    Features:
    - Automatic summarization trigger (every N messages)
    - Incremental summarization (summary of summary)
    - Stores summaries in conversation_summaries table
    - Retrieves summaries for context building

    Summarization Strategy:
    - After first 10 messages: Create initial summary
    - Every 10 messages after: Update summary (summary of old summary + new messages)
    - Keep last 5 messages in full for recent context
    """

    # Default: Summarize after every 10 messages
    DEFAULT_SUMMARIZE_AFTER = 10

    def __init__(self, db_session: AsyncSession, beta_llm: BaseLLM):
        """
        Initialize ConversationSummarizer.

        Args:
            db_session: Database session
            beta_llm: Beta LLM for summarization (DeepSeek V3.1) - more capable than utility
        """
        self.db = db_session
        self.beta_llm = beta_llm

    async def should_summarize(
        self,
        conversation_id: UUID,
        current_message_count: int,
        summarize_after: int = DEFAULT_SUMMARIZE_AFTER,
    ) -> bool:
        """
        Check if conversation should be summarized.

        Triggers when:
        - Message count reaches threshold (e.g., 10, 20, 30...)
        - No summary exists yet and threshold reached

        Args:
            conversation_id: Conversation ID
            current_message_count: Current number of messages
            summarize_after: Trigger threshold

        Returns:
            True if should summarize
        """
        # Check if we've hit a summarization threshold
        if current_message_count < summarize_after:
            return False

        if current_message_count % summarize_after != 0:
            return False

        return True

    async def summarize_conversation(
        self,
        conversation_id: UUID,
        messages: List[Dict[str, Any]],
        previous_summary: Optional[str] = None,
    ) -> UUID:
        """
        Summarize conversation messages.

        Creates a concise summary of the conversation for context compression.

        Args:
            conversation_id: Conversation ID
            messages: Messages to summarize (typically the new batch)
            previous_summary: Previous summary (if doing incremental)

        Returns:
            Summary ID
        """
        # Generate summary via Utility LLM
        summary_text = await self._generate_summary(messages, previous_summary)

        # Store summary in database
        summary_id = uuid.uuid4()

        await self.db.execute(
            insert(self._conversation_summaries_table()).values(
                id=summary_id,
                conversation_id=conversation_id,
                summary=summary_text,
                message_count=len(messages),
                created_at=datetime.now(timezone.utc),
            )
        )
        await self.db.commit()

        return summary_id

    async def get_latest_summary(
        self,
        conversation_id: UUID,
    ) -> Optional[Dict[str, Any]]:
        """
        Get the most recent summary for a conversation.

        Args:
            conversation_id: Conversation ID

        Returns:
            Summary dict or None if no summary exists
        """
        result = await self.db.execute(
            select(self._conversation_summaries_table())
            .where(self._conversation_summaries_table().c.conversation_id == conversation_id)
            .order_by(self._conversation_summaries_table().c.created_at.desc())
            .limit(1)
        )

        row = result.fetchone()

        if not row:
            return None

        return {
            "id": row.id,
            "conversation_id": row.conversation_id,
            "summary": row.summary,
            "message_count": row.message_count,
            "created_at": row.created_at,
        }

    async def get_all_summaries(
        self,
        conversation_id: UUID,
    ) -> List[Dict[str, Any]]:
        """
        Get all summaries for a conversation (chronological order).

        Useful for understanding how conversation evolved.

        Args:
            conversation_id: Conversation ID

        Returns:
            List of summary dicts
        """
        result = await self.db.execute(
            select(self._conversation_summaries_table())
            .where(self._conversation_summaries_table().c.conversation_id == conversation_id)
            .order_by(self._conversation_summaries_table().c.created_at.asc())
        )

        rows = result.fetchall()

        return [
            {
                "id": row.id,
                "conversation_id": row.conversation_id,
                "summary": row.summary,
                "message_count": row.message_count,
                "created_at": row.created_at,
            }
            for row in rows
        ]

    async def _generate_summary(
        self,
        messages: List[Dict[str, Any]],
        previous_summary: Optional[str] = None,
    ) -> str:
        """
        Generate summary using Utility LLM.

        If previous_summary exists, creates an incremental summary
        (summary of old summary + new messages).

        Args:
            messages: Messages to summarize
            previous_summary: Previous summary (if incremental)

        Returns:
            Summary text
        """
        # Build conversation text
        conversation_text = self._format_messages(messages)

        if previous_summary:
            # Incremental summarization
            prompt = f"""You are summarizing a conversation. Here is the previous summary and new messages.

Previous Summary:
{previous_summary}

New Messages:
{conversation_text}

Create an updated summary that:
1. Preserves key information from previous summary
2. Incorporates important points from new messages
3. Removes redundant information
4. Maintains chronological flow
5. Stays concise (3-5 paragraphs max)

Focus on:
- User's goals and requests
- Key decisions made
- Important data points
- Action items
- Outcomes and results

Summary:"""
        else:
            # Initial summarization
            prompt = f"""Summarize this conversation concisely.

Conversation:
{conversation_text}

Create a summary that captures:
1. User's main goals and requests
2. Key topics discussed
3. Important decisions or conclusions
4. Action items or next steps
5. Any data points or results

Keep it concise (3-5 paragraphs max).

Summary:"""

        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"[SUMMARIZER] Generating summary using BETA model...")

        response = await self.beta_llm.generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=0.3,
        )

        summary_text = response.content.strip() if hasattr(response, 'content') else response.strip()

        logger.info(f"[SUMMARIZER]   ✓ Summary generated ({len(summary_text)} chars)")

        return summary_text

    def _format_messages(self, messages: List[Dict[str, Any]]) -> str:
        """
        Format messages for summarization prompt.

        Args:
            messages: List of message dicts

        Returns:
            Formatted conversation text
        """
        lines = []

        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")

            # Format with role prefix
            if role == "user":
                lines.append(f"User: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")
            else:
                lines.append(f"{role.title()}: {content}")

        return "\n\n".join(lines)

    def _conversation_summaries_table(self):
        """Get conversation_summaries table reference."""
        from sqlalchemy import MetaData, Table
        metadata = MetaData()
        return Table('conversation_summaries', metadata, autoload_with=self.db.get_bind())
