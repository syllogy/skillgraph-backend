"""
Conversation Manager - Main orchestrator for Phase 4

Ties together all Phase 4 components:
- ThreadManager: Message threading
- SubjectObjectManager: State management
- ObjectIndexManager: Universal object indexing
- CacheManager: Provider-aware caching
- PromptBuilder: Prompt construction with cache_control

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""
from typing import Optional
from uuid import UUID
import uuid
import logging
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.postgresql import insert

from ..llm.base import BaseLLM
from ..llm.router import LLMRouter
from ..skills.router import HybridSkillRouter
from ..database.models import Conversation, Message
from .thread_manager import ThreadManager
from .subject_object_manager import SubjectObjectManager
from .object_index_manager import ObjectIndexManager
from .cache_manager import CacheManager
from .prompt_builder import PromptBuilder

# Configure logger
logger = logging.getLogger(__name__)


class ConversationManager:
    """
    Main orchestrator for conversational AI with skillgraph.

    Handles:
    1. Message threading (bidirectional user-assistant linking)
    2. Subject-Object state management
    3. Skill routing and execution
    4. Provider-aware caching
    5. Cost tracking and analytics

    Usage:
        async with db.session() as session:
            conv_manager = ConversationManager(
                db_session=session,
                primary_llm=claude_sonnet,
                utility_llm=deepseek,
                skill_router=router
            )

            response = await conv_manager.process_message(
                conversation_id=conv_id,
                user_id=user_id,
                message="Find me running shoes under $100"
            )
    """

    def __init__(
        self,
        db_session: AsyncSession,
        primary_llm: BaseLLM,
        utility_llm: BaseLLM,
        skill_router: HybridSkillRouter,
        llm_router: Optional[LLMRouter] = None,
        timezone: str = "UTC",
        strategy_selector=None,  # NEW: Strategy selector
        conversation_summarizer=None,  # NEW: Conversation summarizer
        message_indexer=None,  # NEW: Message indexer for recall
        redis_cache=None,  # NEW: Redis cache for fast retrieval
    ):
        """
        Args:
            db_session: Database session
            primary_llm: Primary LLM for response generation (e.g., Anthropic Claude)
            utility_llm: Fast utility LLM for analysis (e.g., DeepSeek/Mistral)
            skill_router: Skill router for query routing
            llm_router: Optional LLM router for complexity-based routing
            timezone: Timezone for current datetime in prompts (default: "UTC")
            strategy_selector: Strategy selector for detailed/lightweight
            conversation_summarizer: Summarizer for context compression
            message_indexer: Message indexer for semantic recall
            redis_cache: Optional Redis cache for conversation/message caching
        """
        self.db = db_session
        self.primary_llm = primary_llm
        self.utility_llm = utility_llm
        self.skill_router = skill_router
        self.llm_router = llm_router

        # PRD components
        self.strategy_selector = strategy_selector
        self.conversation_summarizer = conversation_summarizer
        self.message_indexer = message_indexer
        self.redis_cache = redis_cache  # Redis cache for fast retrieval

        # Initialize managers
        self.thread_manager = ThreadManager(db_session)
        self.subject_object_manager = SubjectObjectManager(db_session, utility_llm)
        self.object_index_manager = ObjectIndexManager(db_session, primary_llm)
        self.cache_manager = CacheManager(db_session)

        # Get skill registry from skill router
        skill_registry = skill_router.registry if hasattr(skill_router, 'registry') else None
        self.prompt_builder = PromptBuilder(
            provider=primary_llm.provider,
            timezone=timezone,
            skill_registry=skill_registry  # Pass skill registry for available skills
        )

    async def create_conversation(
        self, user_id: str, title: Optional[str] = None
    ) -> UUID:
        """
        Create a new conversation.

        Args:
            user_id: User UUID
            title: Optional conversation title

        Returns:
            Conversation UUID
        """
        from sqlalchemy.exc import IntegrityError

        logger.info(f"[CONV_MGR] Creating new conversation")
        logger.info(f"[CONV_MGR]   user_id: {user_id}")
        logger.info(f"[CONV_MGR]   title: {title or 'New Conversation'}")

        # Retry loop with fresh UUID generation to handle race conditions
        max_retries = 3
        for attempt in range(max_retries):
            try:
                conversation_id = uuid.uuid4()
                logger.info(f"[CONV_MGR]   Generated conversation_id: {conversation_id} (attempt {attempt + 1}/{max_retries})")

                conversation = Conversation(
                    id=conversation_id,
                    user_id=user_id,
                    title=title or "New Conversation",
                    strategy="lightweight",
                    # Use timezone-naive datetime to match database TIMESTAMP WITHOUT TIME ZONE
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                )
                self.db.add(conversation)
                await self.db.commit()
                logger.info(f"[CONV_MGR] ✓ Conversation created and committed to database")
                return conversation_id

            except IntegrityError as e:
                await self.db.rollback()
                if attempt < max_retries - 1:
                    logger.warning(f"[CONV_MGR] ⚠️ Duplicate conversation ID detected, retrying with new UUID... (attempt {attempt + 1}/{max_retries})")
                    continue
                else:
                    logger.error(f"[CONV_MGR] ✗ Failed to create conversation after {max_retries} attempts: {e}")
                    raise
            except Exception as e:
                await self.db.rollback()
                logger.error(f"[CONV_MGR] ✗ Unexpected error creating conversation: {e}")
                raise

    async def process_message(
        self,
        conversation_id: UUID,
        user_id: str,
        message: str,
        parent_message_id: Optional[UUID] = None,
        skill_results: Optional[list[dict]] = None,
    ) -> dict:
        """
        Process a user message and generate response.

        Flow:
        1. Create message thread (user + assistant messages)
        2. Analyze message with SubjectObjectManager (sync, ~200ms)
        3. Update message snapshots
        4. Check cache state
        5. Route to skills
        6. Build prompt with cache_control (including skill results)
        7. Generate response with primary LLM
        8. Update assistant message
        9. Record cache analytics
        10. Return response

        Args:
            conversation_id: Conversation UUID
            user_id: User UUID
            message: User's message
            parent_message_id: Optional parent for threading
            skill_results: Optional list of skill execution results

        Returns:
            {
              "response": "...",
              "conversation_id": "...",
              "message_id": "...",
              "subject": {...},
              "object": {...},
              "cache_hit": bool,
              "tokens": {...}
            }
        """
        logger.info(f"[CONV_MGR] Processing message for conversation_id={conversation_id}")
        logger.info(f"[CONV_MGR]   user_id: {user_id}")
        logger.info(f"[CONV_MGR]   message: {message[:100]}{'...' if len(message) > 100 else ''}")
        logger.info(f"[CONV_MGR]   parent_message_id: {parent_message_id}")
        logger.info(f"[CONV_MGR]   skill_results: {len(skill_results) if skill_results else 0} results")

        # 1. Create message thread
        logger.info(f"[CONV_MGR] Step 1: Creating message thread")
        user_msg_id, assistant_msg_id = await self.thread_manager.create_message_thread(
            conversation_id, user_id, message, parent_message_id
        )
        logger.info(f"[CONV_MGR]   user_msg_id: {user_msg_id}")
        logger.info(f"[CONV_MGR]   assistant_msg_id: {assistant_msg_id}")

        # Invalidate message cache since new messages were added
        if self.redis_cache:
            try:
                await self.redis_cache.invalidate_conversation(conversation_id)
                logger.debug(f"[CONV_MGR] ✓ Invalidated Redis cache for conversation {conversation_id}")
            except Exception as e:
                logger.warning(f"[CONV_MGR] Redis cache invalidation failed: {e}")

        try:
            # 2. PRD: Handle conversation strategy selection (first 2 messages)
            logger.info(f"[CONV_MGR] Step 2: Strategy selection (PRD)")
            # Get message count
            from sqlalchemy import select, func
            message_count_result = await self.db.execute(
                select(func.count()).select_from(
                    select(1).where(
                        self.thread_manager.Message.conversation_id == conversation_id
                    ).subquery()
                )
            )
            message_count = message_count_result.scalar() or 0

            strategy = await self._handle_strategy_selection(
                conversation_id, message, message_count
            )
            if not strategy:
                # Get existing strategy from conversation
                from sqlalchemy import select
                conv_result = await self.db.execute(
                    select(Conversation.strategy).where(Conversation.id == conversation_id)
                )
                strategy = conv_result.scalar() or "lightweight"
            logger.info(f"[CONV_MGR]   Current strategy: {strategy}")

            # 2.5. PRD: Check if lightweight strategy should upgrade to detailed
            if strategy == "lightweight" and message_count >= 3:
                logger.info(f"[CONV_MGR] Step 2.5: Check strategy upgrade")
                upgraded_strategy = await self._handle_strategy_upgrade(
                    conversation_id, message, message_count, strategy
                )
                if upgraded_strategy:
                    strategy = upgraded_strategy
                    logger.info(f"[CONV_MGR]   ✓ Strategy upgraded to: {strategy}")

            # 3. Analyze message and update Subject-Object state (sync, ~200ms)
            logger.info(f"[CONV_MGR] Step 3: Analyzing Subject-Object state")
            subject, current_object = await self.subject_object_manager.analyze_and_update(
                conversation_id, message, context={}
            )
            logger.info(f"[CONV_MGR]   subject: {subject}")
            logger.info(f"[CONV_MGR]   current_object: {current_object}")

            # 4. Update message snapshots
            logger.info(f"[CONV_MGR] Step 4: Updating message snapshots")
            await self.thread_manager.update_message_snapshots(
                user_msg_id, subject, current_object
            )
            await self.thread_manager.update_message_snapshots(
                assistant_msg_id, subject, current_object
            )
            logger.info(f"[CONV_MGR]   ✓ Snapshots updated")

            # 5. Check cache state
            logger.info(f"[CONV_MGR] Step 5: Checking cache state")
            subject_hash, object_hash = self.subject_object_manager.compute_state_hash(
                subject, current_object
            )
            logger.info(f"[CONV_MGR]   subject_hash: {subject_hash}")
            logger.info(f"[CONV_MGR]   object_hash: {object_hash}")

            use_cache, cache_reason = await self.cache_manager.should_use_cache(
                conversation_id, self.primary_llm.provider, subject_hash, object_hash
            )
            logger.info(f"[CONV_MGR]   use_cache: {use_cache}, reason: {cache_reason}")

            # 6. Route to skills (optional - can be done inside LLM call with tools)
            # For now, we'll let the LLM handle skill routing via tool calls
            # skills = await self.skill_router.route(message, {"subject": subject, "object": current_object})

            # 7. Get conversation history (exclude current user message to avoid duplication)
            logger.info(f"[CONV_MGR] Step 7: Getting conversation history")
            conversation_history = await self._get_conversation_history(
                conversation_id, limit=20, exclude_message_id=user_msg_id
            )
            logger.info(f"[CONV_MGR]   Retrieved {len(conversation_history)} messages from history (excluding current message)")

            # 8. PRD: Handle summarization if needed (every 10 messages for detailed conversations)
            logger.info(f"[CONV_MGR] Step 8: Check summarization (PRD)")
            summary = await self._handle_summarization(conversation_id, message_count, strategy)

            # 9. PRD: Handle message recall (auto-detect out-of-context queries)
            logger.info(f"[CONV_MGR] Step 9: Message recall (PRD)")
            recalled_messages = await self._handle_message_recall(
                conversation_id, user_id, message, conversation_history
            )
            if recalled_messages:
                logger.info(f"[CONV_MGR]   Adding {len(recalled_messages)} recalled messages to context")
                # Prepend recalled messages to history
                conversation_history = recalled_messages + conversation_history

            # 10. Get latest summary for prompt (if exists)
            logger.info(f"[CONV_MGR] Step 10: Fetch latest summary for caching")
            conversation_summary = None
            if self.conversation_summarizer:
                summary_dict = await self.conversation_summarizer.get_latest_summary(conversation_id)
                if summary_dict:
                    conversation_summary = summary_dict["summary"]
                    logger.info(f"[CONV_MGR]   Found summary from message {summary_dict['message_count']}: {conversation_summary[:100]}...")
                else:
                    logger.info(f"[CONV_MGR]   No summary found for conversation")

            # 7. Build prompt with cache_control and skill results
            logger.info(f"[CONV_MGR] Step 7: Building prompt with cache_control")
            messages = self.prompt_builder.build_prompt(
                user_message=message,
                subject=subject,
                current_object=current_object,
                conversation_history=conversation_history,
                use_cache=use_cache,
                skill_results=skill_results,
                conversation_summary=conversation_summary,
            )
            logger.info(f"[CONV_MGR]   Built prompt with {len(messages)} messages")

            # 8. Generate response with LLM Router (or fallback to primary LLM)
            logger.info(f"[CONV_MGR] Step 8: Generating response")

            # Log the FULL prompt being sent
            logger.info(f"[CONV_MGR]   === PROMPT BEING SENT ===")
            for idx, msg in enumerate(messages):
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')
                if isinstance(content, list):
                    # Handle cache_control format
                    text_parts = [item.get('text', '') for item in content if isinstance(item, dict) and 'text' in item]
                    content_preview = ' '.join(text_parts)[:200]
                else:
                    content_preview = str(content)[:200]
                logger.info(f"[CONV_MGR]   Msg {idx} [{role}]: {content_preview}...")
            logger.info(f"[CONV_MGR]   === END PROMPT ===")

            # Use LLM Router if available, otherwise fallback to primary LLM
            complexity = "medium"  # Default
            if self.llm_router:
                logger.info(f"[CONV_MGR]   Using LLM Router for complexity-based routing")
                llm_response, complexity = await self.llm_router.route_and_generate(
                    messages=messages,
                    user_message=message,
                    temperature=0.7,
                    max_tokens=4096,
                    context={"subject": subject, "object": current_object}
                )
            else:
                logger.warning(f"[CONV_MGR]   ⚠️  LLM Router not available - using primary LLM directly")
                logger.info(f"[CONV_MGR]   LLM: {self.primary_llm.__class__.__name__}")
                logger.info(f"[CONV_MGR]   Provider: {self.primary_llm.provider}")
                llm_response = await self.primary_llm.generate(
                    messages, temperature=0.7, max_tokens=4096
                )

            logger.info(f"[CONV_MGR]   ✓ Response generated (complexity: {complexity})")

            response_content = llm_response.content
            logger.info(f"[CONV_MGR]   Response length: {len(response_content)}")

            # 9. Update assistant message
            logger.info(f"[CONV_MGR] Step 9: Updating assistant message")
            await self.thread_manager.update_assistant_message(
                assistant_msg_id,
                content=response_content,
                status="completed",
                subject_snapshot=subject,
                object_snapshot=current_object,
            )
            logger.info(f"[CONV_MGR]   ✓ Assistant message updated")

            # 10. Update cache state
            logger.info(f"[CONV_MGR] Step 10: Updating cache state")
            await self.cache_manager.update_cache_state(
                conversation_id, self.primary_llm.provider, subject_hash, object_hash
            )

            # 11. Record cache analytics
            logger.info(f"[CONV_MGR] Step 11: Recording cache analytics")
            cache_read_tokens = llm_response.usage.get("cache_read_input_tokens", 0) if llm_response.usage else 0
            base_input_tokens = llm_response.usage.get("input_tokens", 0) if llm_response.usage else 0
            await self.cache_manager.record_cache_analytics(
                conversation_id,
                assistant_msg_id,
                self.primary_llm.provider,
                cache_read_tokens,
                base_input_tokens,
                cache_hit=(cache_reason == "cache_hit"),
            )
            logger.info(f"[CONV_MGR]   input_tokens: {base_input_tokens}, cache_read_tokens: {cache_read_tokens}")

            # 12. Update conversation updated_at
            logger.info(f"[CONV_MGR] Step 12: Updating conversation timestamp")
            await self._update_conversation_timestamp(conversation_id)

            # 13. PRD: Index messages for future recall
            logger.info(f"[CONV_MGR] Step 13: Indexing messages (PRD)")
            await self._index_current_messages(
                conversation_id, user_id, user_msg_id, assistant_msg_id, message, response_content
            )

            logger.info(f"[CONV_MGR] ✓ Message processing complete")

            return {
                "response": response_content,
                "conversation_id": str(conversation_id),
                "message_id": str(assistant_msg_id),
                "subject": subject,
                "object": current_object,
                "complexity": complexity,
                "cache_hit": cache_reason == "cache_hit",
                "tokens": {
                    "input": llm_response.usage.get("input_tokens", 0) if llm_response.usage else 0,
                    "output": llm_response.usage.get("output_tokens", 0) if llm_response.usage else 0,
                    "cache_read": llm_response.usage.get("cache_read_input_tokens", 0) if llm_response.usage else 0,
                },
            }

        except Exception as e:
            # Mark assistant message as failed
            await self.thread_manager.update_assistant_message(
                assistant_msg_id,
                content=f"Error: {str(e)}",
                status="failed",
            )
            raise

    async def get_conversation_history(
        self, conversation_id: UUID, limit: int = 50
    ) -> list[dict]:
        """
        Get conversation history.

        Returns messages in chronological order with Subject-Object snapshots.
        """
        return await self.thread_manager.get_conversation_thread(
            conversation_id, limit
        )

    async def get_conversation_analytics(self, conversation_id: UUID) -> dict:
        """
        Get cache analytics for conversation.

        Returns cost savings, hit rate, and per-provider breakdown.
        """
        return await self.cache_manager.get_conversation_analytics(conversation_id)

    async def search_objects(
        self,
        conversation_id: UUID,
        query: str,
        object_type: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict]:
        """
        Search indexed objects in conversation.

        Uses hybrid semantic + keyword search.
        """
        return await self.object_index_manager.search_objects(
            conversation_id, query, object_type, limit
        )

    async def index_object(
        self,
        conversation_id: UUID,
        object_type: str,
        attributes: dict,
        keywords: Optional[list[str]] = None,
    ) -> UUID:
        """
        Index an object for future retrieval.

        Useful for storing products, customers, documents, etc.
        """
        return await self.object_index_manager.index_object(
            conversation_id, object_type, attributes, keywords
        )

    async def _get_conversation_history(
        self, conversation_id: UUID, limit: int, exclude_message_id: Optional[UUID] = None
    ) -> list[dict]:
        """
        Get conversation history formatted for LLM.

        Checks Redis cache first for recent messages, then falls back to database.

        Args:
            conversation_id: Conversation UUID
            limit: Max messages to retrieve
            exclude_message_id: Optional message ID to exclude (e.g., current user message)

        Returns list of {"role": "...", "content": "..."} messages.
        """
        # Try Redis cache first if available (only if no exclusion - cache doesn't support that)
        if self.redis_cache and not exclude_message_id:
            try:
                cached_messages = await self.redis_cache.get_messages(conversation_id)
                if cached_messages:
                    logger.debug(f"[CONV_MGR] ✓ Message history for {conversation_id} retrieved from Redis cache")
                    # Return up to the requested limit
                    return cached_messages[-limit:] if len(cached_messages) > limit else cached_messages
            except Exception as e:
                logger.warning(f"[CONV_MGR] Redis message cache read failed: {e}, falling back to database")

        # Cache miss or Redis unavailable - fetch from database
        messages = await self.thread_manager.get_conversation_thread(
            conversation_id, limit
        )

        # Convert to LLM format (exclude system fields and specified message)
        formatted_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in messages
            if msg["role"] in ["user", "assistant"]
            and msg["status"] == "completed"
            and (str(msg["id"]) != str(exclude_message_id) if exclude_message_id else True)
        ]

        # Cache the result in Redis for future requests (only if no exclusion)
        if self.redis_cache and not exclude_message_id and formatted_messages:
            try:
                await self.redis_cache.cache_messages(conversation_id, formatted_messages)
                logger.debug(f"[CONV_MGR] ✓ Message history for {conversation_id} cached in Redis")
            except Exception as e:
                logger.warning(f"[CONV_MGR] Redis message cache write failed: {e}")

        return formatted_messages

    async def _update_conversation_timestamp(self, conversation_id: UUID) -> None:
        """Update conversation updated_at timestamp."""
        from sqlalchemy import update

        await self.db.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(updated_at=datetime.utcnow())  # Use timezone-naive
        )
        await self.db.commit()

    async def _handle_strategy_selection(
        self, conversation_id: UUID, user_message: str, message_count: int
    ) -> Optional[str]:
        """
        Handle conversation strategy selection on first 2 messages.

        Args:
            conversation_id: Conversation UUID
            user_message: Current user message
            message_count: Number of messages in conversation (including current)

        Returns:
            Strategy selected ("detailed" or "lightweight"), or None if not applicable
        """
        if not self.strategy_selector or message_count > 2:
            return None

        logger.info(f"[CONV_MGR] Strategy selection (message {message_count}/2)")

        # Get previous message if this is message 2
        previous_message = None
        if message_count == 2:
            history = await self.thread_manager.get_conversation_thread(conversation_id, limit=2)
            if history:
                previous_message = history[0].get("content")

        # Select strategy
        strategy = await self.strategy_selector.select_strategy(
            user_message, message_count, previous_message
        )

        logger.info(f"[CONV_MGR]   Selected strategy: {strategy}")

        # Update conversation strategy in database
        from sqlalchemy import update
        await self.db.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(strategy=strategy)
        )
        await self.db.commit()

        return strategy

    async def _handle_strategy_upgrade(
        self, conversation_id: UUID, user_message: str, message_count: int, current_strategy: str
    ) -> Optional[str]:
        """
        Check if conversation strategy should upgrade from lightweight to detailed.

        Args:
            conversation_id: Conversation UUID
            user_message: Current user message
            message_count: Number of messages in conversation
            current_strategy: Current conversation strategy

        Returns:
            Upgraded strategy if upgrade should happen, None otherwise
        """
        if not self.strategy_selector:
            return None

        # Get recent conversation history
        recent_messages = await self.get_conversation_history(conversation_id, limit=5)

        # Check if should upgrade
        should_upgrade, reasoning = await self.strategy_selector.should_upgrade_strategy(
            current_strategy, user_message, recent_messages, message_count
        )

        if not should_upgrade:
            return None

        logger.info(f"[CONV_MGR] Upgrading strategy: {current_strategy} → detailed")
        logger.info(f"[CONV_MGR]   Reason: {reasoning}")

        # Update conversation strategy in database
        from sqlalchemy import update
        await self.db.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(strategy="detailed")
        )
        await self.db.commit()

        return "detailed"

    async def _handle_summarization(
        self, conversation_id: UUID, message_count: int, strategy: str
    ) -> Optional[str]:
        """
        Handle conversation summarization if needed.

        Args:
            conversation_id: Conversation UUID
            message_count: Number of messages in conversation
            strategy: Conversation strategy ("detailed" or "lightweight")

        Returns:
            Summary text if summarization happened, None otherwise
        """
        if not self.conversation_summarizer or strategy != "detailed":
            return None

        # Summarize every 10 messages for detailed conversations
        if message_count > 0 and message_count % 10 == 0:
            logger.info(f"[CONV_MGR] Triggering summarization (message count: {message_count})")

            # Get previous summary to know how many messages were already summarized
            previous_summary_dict = await self.conversation_summarizer.get_latest_summary(conversation_id)
            previous_summary = previous_summary_dict["summary"] if previous_summary_dict else None
            messages_already_summarized = previous_summary_dict["message_count"] if previous_summary_dict else 0

            # Calculate how many NEW messages to summarize (only the new batch)
            new_messages_count = message_count - messages_already_summarized

            logger.info(f"[CONV_MGR]   Messages already summarized: {messages_already_summarized}")
            logger.info(f"[CONV_MGR]   New messages to summarize: {new_messages_count}")

            # Fetch ONLY the NEW messages (not all messages)
            # This is the incremental batch since last summary
            messages = await self.get_conversation_history(
                conversation_id,
                limit=new_messages_count
            )

            # Generate and store summary (incremental: old summary + new batch)
            summary_id = await self.conversation_summarizer.summarize_conversation(
                conversation_id, messages, previous_summary
            )

            # Get the created summary text
            summary_dict = await self.conversation_summarizer.get_latest_summary(conversation_id)
            summary_text = summary_dict["summary"]

            # Get next thread index for the system message
            from sqlalchemy import select, func
            result = await self.db.execute(
                select(func.max(Message.thread_index)).where(Message.conversation_id == conversation_id)
            )
            max_thread_index = result.scalar() or 0
            next_thread_index = max_thread_index + 1

            # Store summary as a system message in conversation history
            summary_message_id = uuid.uuid4()
            summary_message = Message(
                id=summary_message_id,
                conversation_id=conversation_id,
                user_id="system",  # System-generated message
                parent_message_id=None,  # Summary is not threaded
                thread_index=next_thread_index,
                request_message_id=None,
                response_message_id=None,
                role="system",
                content=f"**[Conversation Summary - Message {message_count}]**\n\n{summary_text}",
                status="completed",
                subject_snapshot=None,
                object_snapshot=None,
                created_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
            )
            self.db.add(summary_message)
            await self.db.commit()

            logger.info(f"[CONV_MGR]   ✓ Summary created and stored as system message: {summary_text[:100]}...")
            return summary_text

        return None

    async def _handle_message_recall(
        self, conversation_id: UUID, user_id: str, user_message: str, current_history: list[dict]
    ) -> list[dict]:
        """
        Handle auto-detection of out-of-context queries and recall relevant messages.

        Args:
            conversation_id: Conversation UUID
            user_id: User UUID
            user_message: Current user message
            current_history: Current conversation history

        Returns:
            List of recalled messages to add to context (or empty list)
        """
        if not self.message_indexer:
            return []

        # Simple heuristic: If current history is short (<5 messages) or user asks about something
        # not in recent context, search for relevant past messages
        if len(current_history) < 3:
            return []

        # Extract keywords from current message using message indexer's metadata extraction
        # For now, use simple vector search
        try:
            logger.info(f"[CONV_MGR] Checking for out-of-context recall...")
            recalled_messages = await self.message_indexer.search_by_vector(
                session=self.db,
                query_text=user_message,
                user_id=user_id,
                limit=3,
                conversation_id=conversation_id,  # ONLY search within current conversation
            )

            if recalled_messages:
                logger.info(f"[CONV_MGR]   ✓ Recalled {len(recalled_messages)} relevant past messages")
                return [
                    {"role": msg.role, "content": msg.content}
                    for msg in recalled_messages
                ]

        except Exception as e:
            logger.error(f"[CONV_MGR]   ✗ Message recall failed: {e}")

        return []

    async def _index_current_messages(
        self, conversation_id: UUID, user_id: str, user_msg_id: UUID, assistant_msg_id: UUID, user_message: str, assistant_response: str
    ) -> None:
        """
        Index current user and assistant messages for future recall.

        Args:
            conversation_id: Conversation UUID
            user_id: User UUID
            user_msg_id: User message UUID
            assistant_msg_id: Assistant message UUID
            user_message: User message content
            assistant_response: Assistant response content
        """
        if not self.message_indexer:
            return

        try:
            logger.info(f"[CONV_MGR] Indexing messages for recall...")

            # Index user message
            await self.message_indexer.index_message(
                session=self.db,
                message_id=user_msg_id,
                conversation_id=conversation_id,
                user_id=user_id,
                role="user",
                content=user_message,
            )

            # Index assistant message
            await self.message_indexer.index_message(
                session=self.db,
                message_id=assistant_msg_id,
                conversation_id=conversation_id,
                user_id=user_id,
                role="assistant",
                content=assistant_response,
            )

            logger.info(f"[CONV_MGR]   ✓ Messages indexed successfully")

        except Exception as e:
            logger.error(f"[CONV_MGR]   ✗ Message indexing failed: {e}")

    async def get_conversation(self, conversation_id: UUID) -> Optional[dict]:
        """
        Get conversation with all fields.

        Checks Redis cache first, then falls back to database.
        Automatically caches database results for future retrieval.

        Args:
            conversation_id: Conversation UUID

        Returns:
            Conversation dict or None if not found
        """
        from sqlalchemy import select

        # Check Redis cache first if available
        if self.redis_cache:
            try:
                cached_conv = await self.redis_cache.get_conversation(conversation_id)
                if cached_conv:
                    logger.debug(f"[CONV_MGR] ✓ Conversation {conversation_id} retrieved from Redis cache")
                    return cached_conv
            except Exception as e:
                logger.warning(f"[CONV_MGR] Redis cache read failed: {e}, falling back to database")

        # Cache miss or Redis unavailable - fetch from database
        result = await self.db.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        conversation = result.scalars().first()

        if not conversation:
            return None

        conv_dict = {
            "id": conversation.id,
            "user_id": conversation.user_id,
            "title": conversation.title,
            "strategy": conversation.strategy,
            "skill_cache": conversation.skill_cache or {},
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "extra_metadata": conversation.extra_metadata or {},
            # Skill mode fields
            "mode": conversation.mode,
            "active_skill": conversation.active_skill,
            "skill_session_started": conversation.skill_session_started,
            "skill_turn_count": conversation.skill_turn_count,
        }

        # Cache the result in Redis for future requests
        if self.redis_cache:
            try:
                await self.redis_cache.cache_conversation(conversation_id, conv_dict)
                logger.debug(f"[CONV_MGR] ✓ Conversation {conversation_id} cached in Redis")
            except Exception as e:
                logger.warning(f"[CONV_MGR] Redis cache write failed: {e}")

        return conv_dict

    async def update_skill_cache(self, conversation_id: UUID, skill_cache: dict) -> None:
        """
        Update conversation's skill cache.

        Args:
            conversation_id: Conversation UUID
            skill_cache: Updated skill cache dict
        """
        from sqlalchemy import update

        await self.db.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(skill_cache=skill_cache, updated_at=datetime.utcnow())
        )
        await self.db.commit()

        # Invalidate Redis cache since conversation was updated
        if self.redis_cache:
            try:
                await self.redis_cache.invalidate_conversation(conversation_id)
                logger.debug(f"[CONV_MGR] ✓ Invalidated Redis cache for conversation {conversation_id}")
            except Exception as e:
                logger.warning(f"[CONV_MGR] Redis cache invalidation failed: {e}")

        logger.info(f"[CONV_MGR] Updated skill cache for conversation {conversation_id}")
