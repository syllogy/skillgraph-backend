"""
Message Batcher - Smart batching for natural conversation flow

Handles rapid-fire messages by batching them together with a debounce timer.
This creates a more natural conversation experience where the AI "listens"
to complete thoughts before responding.

Example:
    User: Hiii bestiee
    User: Guess what!?
    User: im going on a date
    User: can you tell me what restaurants are good nearby!?

    [Batcher waits 1.5s, then processes all together as one context]

    AI: OMG BESTIE! A date, that's so exciting!! Let me help you find
        the perfect restaurant nearby...

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
import asyncio
import logging
from typing import Optional, Dict, List, Callable, Any
from uuid import UUID
from datetime import datetime, timezone
from collections import defaultdict

logger = logging.getLogger(__name__)


class MessageBatch:
    """
    Represents a batch of rapid-fire messages from a user.
    """
    def __init__(self, conversation_id: UUID, user_id: str):
        self.conversation_id = conversation_id
        self.user_id = user_id
        self.messages: List[Dict[str, Any]] = []
        self.first_message_time: Optional[datetime] = None
        self.last_message_time: Optional[datetime] = None
        self.timer_task: Optional[asyncio.Task] = None
        self.is_processing = False

    def add_message(self, message: str, context: Optional[Dict[str, Any]] = None):
        """Add a message to the batch"""
        now = datetime.now(timezone.utc)

        if not self.first_message_time:
            self.first_message_time = now

        self.last_message_time = now
        self.messages.append({
            "content": message,
            "context": context or {},
            "timestamp": now
        })

        logger.info(f"[BATCHER] Added message to batch (total: {len(self.messages)})")

    def get_combined_message(self) -> str:
        """
        Combine all messages in batch into a single message.

        Joins with newlines to preserve the user's message structure.
        """
        return "\n".join([msg["content"] for msg in self.messages])

    def get_combined_context(self) -> Dict[str, Any]:
        """Merge context from all messages"""
        combined = {}
        for msg in self.messages:
            combined.update(msg["context"])
        return combined

    def should_process(self) -> bool:
        """Check if batch is ready to process"""
        return len(self.messages) > 0 and not self.is_processing


class MessageBatcher:
    """
    Smart message batcher that handles rapid-fire messages naturally.

    Strategy:
    1. When first message arrives, start debounce timer (default 1.5s)
    2. If more messages arrive, reset timer
    3. When timer expires, batch all messages and process together
    4. This allows users to complete their thought before AI responds

    Configuration:
    - debounce_seconds: How long to wait after last message (default 1.5s)
    - max_batch_size: Maximum messages in a batch (default 10)
    - max_batch_age: Maximum time to hold a batch (default 10s)
    """

    def __init__(
        self,
        debounce_seconds: float = 1.5,
        max_batch_size: int = 10,
        max_batch_age: float = 10.0
    ):
        self.debounce_seconds = debounce_seconds
        self.max_batch_size = max_batch_size
        self.max_batch_age = max_batch_age

        # Track batches per conversation
        self.batches: Dict[UUID, MessageBatch] = {}
        self.locks: Dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)

        logger.info(f"[BATCHER] Initialized (debounce={debounce_seconds}s, max_size={max_batch_size})")

    async def enqueue_message(
        self,
        conversation_id: UUID,
        user_id: str,
        message: str,
        context: Optional[Dict[str, Any]],
        handler: Callable,
    ) -> None:
        """
        Enqueue a message for batching.

        Args:
            conversation_id: Conversation UUID
            user_id: User ID
            message: User's message
            context: Optional context
            handler: Async function to call when batch is ready
                     Signature: async def handler(user_id, combined_message, conversation_id, context)
        """
        async with self.locks[conversation_id]:
            logger.info(f"[BATCHER] Enqueueing message for conversation {conversation_id}")
            logger.info(f"[BATCHER]   Message: {message[:100]}...")

            # Get or create batch
            if conversation_id not in self.batches:
                self.batches[conversation_id] = MessageBatch(conversation_id, user_id)
                logger.info(f"[BATCHER] Created new batch for conversation {conversation_id}")

            batch = self.batches[conversation_id]

            # Check if already processing
            if batch.is_processing:
                logger.warning(f"[BATCHER] Batch already processing, message will queue for next batch")
                # Create new batch for this message
                self.batches[conversation_id] = MessageBatch(conversation_id, user_id)
                batch = self.batches[conversation_id]

            # Add message to batch
            batch.add_message(message, context)

            # Cancel existing timer if any
            if batch.timer_task and not batch.timer_task.done():
                batch.timer_task.cancel()
                logger.info(f"[BATCHER] Reset debounce timer")

            # Check if batch is full or too old
            should_process_now = (
                len(batch.messages) >= self.max_batch_size or
                (batch.first_message_time and
                 (datetime.now(timezone.utc) - batch.first_message_time).total_seconds() >= self.max_batch_age)
            )

            if should_process_now:
                logger.info(f"[BATCHER] Batch threshold reached, processing immediately")
                await self._process_batch(conversation_id, handler)
            else:
                # Start debounce timer
                batch.timer_task = asyncio.create_task(
                    self._debounce_timer(conversation_id, handler)
                )
                logger.info(f"[BATCHER] Started debounce timer ({self.debounce_seconds}s)")

    async def _debounce_timer(self, conversation_id: UUID, handler: Callable):
        """
        Debounce timer that waits for messages to stop coming.

        After debounce_seconds with no new messages, process the batch.
        """
        try:
            await asyncio.sleep(self.debounce_seconds)

            # Timer expired, process batch
            logger.info(f"[BATCHER] Debounce timer expired, processing batch")
            async with self.locks[conversation_id]:
                await self._process_batch(conversation_id, handler)

        except asyncio.CancelledError:
            # Timer was cancelled (new message arrived)
            logger.info(f"[BATCHER] Debounce timer cancelled (new message arrived)")

    async def _process_batch(self, conversation_id: UUID, handler: Callable):
        """
        Process a batch of messages.

        Combines all messages and calls the handler with the combined context.
        """
        if conversation_id not in self.batches:
            return

        batch = self.batches[conversation_id]

        if not batch.should_process():
            logger.warning(f"[BATCHER] Batch not ready to process")
            return

        batch.is_processing = True

        logger.info(f"[BATCHER] ═══════════════════════════════")
        logger.info(f"[BATCHER] PROCESSING BATCH")
        logger.info(f"[BATCHER]   Conversation: {conversation_id}")
        logger.info(f"[BATCHER]   Messages in batch: {len(batch.messages)}")
        logger.info(f"[BATCHER]   Time span: {(batch.last_message_time - batch.first_message_time).total_seconds():.2f}s")

        # Combine messages
        combined_message = batch.get_combined_message()
        combined_context = batch.get_combined_context()

        logger.info(f"[BATCHER]   Combined message: {combined_message[:200]}...")

        try:
            # Call handler with combined message
            await handler(
                user_id=batch.user_id,
                message=combined_message,
                conversation_id=conversation_id,
                context=combined_context
            )

            logger.info(f"[BATCHER] ✓ Batch processed successfully")

        except Exception as e:
            logger.error(f"[BATCHER] ✗ Error processing batch: {e}", exc_info=True)
            raise

        finally:
            # Clean up batch
            if conversation_id in self.batches:
                del self.batches[conversation_id]
            logger.info(f"[BATCHER] Batch cleaned up")

    async def flush_conversation(self, conversation_id: UUID, handler: Callable):
        """
        Force process any pending batch for a conversation.

        Useful for cleanup or when user explicitly wants to process now.
        """
        async with self.locks[conversation_id]:
            if conversation_id in self.batches:
                batch = self.batches[conversation_id]
                if batch.timer_task and not batch.timer_task.done():
                    batch.timer_task.cancel()
                await self._process_batch(conversation_id, handler)

    def get_batch_info(self, conversation_id: UUID) -> Optional[Dict[str, Any]]:
        """Get information about a pending batch"""
        if conversation_id not in self.batches:
            return None

        batch = self.batches[conversation_id]
        return {
            "message_count": len(batch.messages),
            "is_processing": batch.is_processing,
            "first_message_time": batch.first_message_time,
            "last_message_time": batch.last_message_time,
            "age_seconds": (datetime.now(timezone.utc) - batch.first_message_time).total_seconds() if batch.first_message_time else 0
        }
